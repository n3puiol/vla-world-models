#!/usr/bin/env bash
# Run the A100 pipelines on one server without SLURM. Jobs are the same stage
# scripts the SLURM chains submit; this runner spreads them over the server's
# GPUs (one job per GPU by default) and starts each one when its inputs exist.
#
# Usage, from the repo root (run it inside tmux or under nohup: a full
# pipeline takes a day or more):
#   bash slurm/a100/run_local.sh setup                 # environment and tests, once
#   SMOKE=1 bash slurm/a100/run_local.sh pusht         # tiny end-to-end check
#   bash slurm/a100/run_local.sh pusht                 # the whole PushT pipeline (tuning round)
#   bash slurm/a100/run_local.sh libero                # the whole LIBERO pipeline (tuning round)
#   bash slurm/a100/run_local.sh closed                # another closed-loop round (see the README)
#
# Groups (their jobs overlap across the GPUs; the closed loop starts only if
# the upgrade gate passed):
#   pusht   gate, wm, harness, baseline, sweep, select, closed, analyze
#   libero  gate, libero_wm, libero_failures (REGEN_FAILURES=1), robometer_t0
#           (when IMAGE_FLIP is unset), libero_harness, libero_t1 (when IMAGE_FLIP
#           is set), libero_sweep, libero_select, libero_closed, libero_analyze
# Single stages: setup gate wm harness baseline sweep select closed analyze
#   libero_wm libero_failures libero_harness libero_t1 libero_sweep libero_select
#   libero_closed libero_analyze robometer_t0 teacher_labels
#
# Settings (environment variables; every common.sh and common_libero.sh variable works too):
#   GPUS="0 1 2 3"   GPU indices to use (default: every GPU nvidia-smi lists)
#   PER_GPU=1        jobs per GPU at once
#   FORCE=1          rerun jobs that already finished (by default they are skipped,
#                    so rerunning the same command resumes an interrupted pipeline)
#   SKIP_GATE=1      leave the upgrade gate out of a group
#   REGEN_FAILURES=1 regenerate the LIBERO failure dataset in the libero group;
#                    gate T0 and the teacher labels then read it
#   DRY_RUN=1        print the schedule and run nothing
# Logs: logs/local/<tag>/<job>.log, with <job>.rc holding each job's exit code.

set -uo pipefail
cd "$(git rev-parse --show-toplevel)"
# The LIBERO names follow the same overrides as common_libero.sh, so read them
# before common.sh fills in the PushT defaults.
U_TAG="${TAG:-}"; U_WM_EXP="${WM_EXP:-}"; U_WM_DIR="${WM_DIR:-}"; U_HARNESS="${HARNESS:-}"
source slurm/a100/common.sh >/dev/null   # PushT TAG, WM_DIR, HARNESS and the SMOKE defaults
set +e
LB_TAG="${U_TAG:-libero_v2}${SFX}"
LB_WM_DIR="${U_WM_DIR:-checkpoints/${U_WM_EXP:-predictor_libero_v2}${SFX}}"
LB_HARNESS="${U_HARNESS:-eval_output/branching/$LB_TAG}"

GPU_LIST=()
if [[ -n "${GPUS:-}" ]]; then
    read -r -a GPU_LIST <<< "$GPUS"
elif command -v nvidia-smi >/dev/null 2>&1; then
    read -r -a GPU_LIST <<< "$(nvidia-smi --query-gpu=index --format=csv,noheader | tr '\n' ' ')"
elif [[ -n "${DRY_RUN:-}" ]]; then
    GPU_LIST=(0 1 2 3)
fi
NGPU=${#GPU_LIST[@]}
if (( NGPU == 0 )); then echo "[local] no GPUs found: set GPUS, e.g. GPUS=\"0 1 2 3\""; exit 1; fi
NSLOTS=$(( NGPU * ${PER_GPU:-1} ))
POLL=${POLL:-$([[ -n "${DRY_RUN:-}" ]] && echo 0.2 || echo 10)}
PHASE="${PHASE:-tune}"
export PHASE

# Branching shards stay fixed whatever the GPU count, so an interrupted run
# resumes with the same anchor split.
PT_SHARDS="${NUM_SHARDS:-4}"
if [[ "${SMOKE:-0}" == 1 ]]; then
    SKIP_GATE=1; LB_SHARDS=1
    PT_SWEEP="4 13"; PT_CL="0 1 2"; LB_SWEEP="0 3"; LB_CL="0 1 2"
else
    LB_SHARDS="${LIBERO_SHARDS:-4}"
    PT_SWEEP="$(seq -s ' ' 0 13)"; PT_CL="$(seq -s ' ' 0 6)"
    LB_SWEEP="$(seq -s ' ' 0 5)"; LB_CL="$(seq -s ' ' 0 6)"
fi

PT_LOG="logs/local/$TAG"; LB_LOG="logs/local/$LB_TAG"; CM_LOG="logs/local/common${SFX}"
log_dir() {
    case "$1" in
        libero_*) echo "$LB_LOG" ;;
        setup|gate_*|robometer_t0|teacher_*) echo "$CM_LOG" ;;
        *) echo "$PT_LOG" ;;
    esac
}
rc_of() { local f; f="$(log_dir "$1")/$1.rc"; [[ -f "$f" ]] && cat "$f"; }

# job_state NAME: none, running, done, failed or killed. A running job's .rc
# holds "running <pid>", so a second runner on the same checkout waits for it
# instead of starting it twice or taking a half-trained model for a finished one.
job_state() {
    local v; v=$(rc_of "$1")
    case "$v" in
        "") echo none ;;
        0) echo "done" ;;
        running\ *) if kill -0 "${v#running }" 2>/dev/null; then echo running; else echo killed; fi ;;
        *) echo failed ;;
    esac
}

SLOT_PID=(); for (( i = 0; i < NSLOTS; i++ )); do SLOT_PID[i]=""; done

stamp() { date '+%Y-%m-%d %H:%M:%S'; }

acquire_slot() {   # sets FREE_SLOT, waiting until one is free
    local i p
    while :; do
        for (( i = 0; i < NSLOTS; i++ )); do
            p=${SLOT_PID[i]}
            if [[ -z "$p" ]] || ! kill -0 "$p" 2>/dev/null; then
                [[ -n "$p" ]] && wait "$p" 2>/dev/null
                SLOT_PID[i]=""; FREE_SLOT=$i; return
            fi
        done
        sleep "$POLL"
    done
}

# launch NAME SCRIPT [ARRAY_TASK_ID] [VAR=VALUE ...]: run slurm/a100/SCRIPT on
# the next free GPU, with the given variables set for that job only.
# Skipped if it already finished (exit code 0) unless FORCE=1 or ALWAYS=1, and
# never started twice: if another runner is running it, wait_for waits for that.
launch() {
    local name=$1 script=$2 task=${3:-}
    local dir; dir=$(log_dir "$name")
    local rc="$dir/$name.rc" log="$dir/$name.log" st; st=$(job_state "$name")
    if [[ "$st" == running ]]; then
        echo "[local] $(stamp) wait  $name (already running: $(rc_of "$name"))"
        return
    fi
    if [[ -z "${FORCE:-}" && -z "${ALWAYS:-}" && "$st" == "done" ]]; then
        echo "[local] $(stamp) skip  $name (finished before; FORCE=1 reruns it)"
        return
    fi
    acquire_slot
    mkdir -p "$dir"; echo "running $$" > "$rc"
    local gpu=${GPU_LIST[$(( FREE_SLOT % NGPU ))]}
    echo "[local] $(stamp) start $name on GPU $gpu -> $log"
    (
        echo "running $(exec sh -c 'echo "$PPID"')" > "$rc"
        export CUDA_VISIBLE_DEVICES=$gpu
        if [[ -n "$task" ]]; then export SLURM_ARRAY_TASK_ID=$task; fi
        for kv in "${@:4}"; do export "${kv?}"; done
        if [[ -n "${DRY_RUN:-}" ]]; then
            echo "dry run: slurm/a100/$script task=${task:-none} gpu=$gpu ${*:4}" > "$log"
            sleep "${DRY_SLEEP:-0.5}"
            code=0; [[ " ${DRY_FAIL:-} " == *" $name "* ]] && code=1
        else
            bash "slurm/a100/$script" > "$log" 2>&1; code=$?
        fi
        echo "$code" > "$rc"
    ) &
    SLOT_PID[FREE_SLOT]=$!
}

# wait_for NAME...: block until no named job is running; fail unless all finished.
wait_for() {
    local n st bad=""
    for n in "$@"; do
        while [[ "$(job_state "$n")" == running ]]; do sleep "$POLL"; done
    done
    for n in "$@"; do st=$(job_state "$n"); [[ "$st" == "done" ]] || bad="$bad $n($st)"; done
    if [[ -n "$bad" ]]; then
        echo "[local] $(stamp) FAILED:$bad (logs in logs/local/)"
        return 1
    fi
    echo "[local] $(stamp) done  $*"
}

names() { local p=$1 t out=""; shift; for t in "$@"; do out="$out ${p}_$t"; done; echo "$out"; }

# ---- shared stages ----------------------------------------------------------

launch_gate() { launch gate_pre 01a_upgrade_gate_pre.sh; launch gate_post 01b_upgrade_gate_post.sh; }
finish_gate() {
    wait_for gate_pre gate_post || return 1
    ALWAYS=1 launch gate_compare 01c_upgrade_gate_compare.sh
    wait_for gate_compare
}

# A regenerated failure dataset (21_libero_failure_dataset.sh) replaces the
# Hub one for gate T0 and the teacher labels once it exists or is requested.
failure_env() {
    if [[ "${REGEN_FAILURES:-0}" == 1 || "$(rc_of libero_failures)" == 0 ]]; then
        echo "FAILURE_REPO=${FAILURE_REPO:-local/libero_failures_v2}${SFX}"
    fi
}

# run_closed PREFIX CL_SCRIPT ANALYZE_SCRIPT TASKS...: every condition, then the
# paired analysis even if one condition failed
run_closed() {
    local p=$1 cl=$2 an=$3 t ok=0; shift 3
    for t in "$@"; do ALWAYS=1 launch "${p}closed_${PHASE}_$t" "$cl" "$t"; done
    # shellcheck disable=SC2046
    wait_for $(names "${p}closed_${PHASE}" "$@") || ok=1
    ALWAYS=1 launch "${p}analyze_$PHASE" "$an"
    wait_for "${p}analyze_$PHASE" || ok=1
    return $ok
}

# ---- PushT ------------------------------------------------------------------

launch_wm() {   # sets WM_JOB to the job to wait for, or empty
    WM_JOB=wm
    if [[ "${SKIP_WM:-0}" == 1 ]]; then WM_JOB=""; return; fi
    if [[ -n "${RETRAIN_WM:-}" ]]; then FORCE=1 launch wm 00b_train_world_model.sh; return; fi
    if [[ "$(job_state wm)" == none && -f "$WM_DIR/best.json" ]]; then
        echo "[local] $(stamp) skip  wm (trained outside this runner: $WM_DIR/best.json; RETRAIN_WM=1 trains again)"
        WM_JOB=""; return
    fi
    # finished: skipped; running in another runner: waited for; failed or stopped: resumed
    launch wm 00b_train_world_model.sh
}

# harness: rollouts, then the branch shards; the reward calibration runs alongside
launch_harness() {
    launch rollouts 02a_harness_rollouts.sh
    launch calib 02c_reward_calibration.sh
    wait_for rollouts || return 1
    local t shards; shards="$(seq -s ' ' 0 $(( PT_SHARDS - 1 )))"
    for t in $shards; do launch "branch_$t" 02b_harness_branch.sh "$t" "NUM_SHARDS=$PT_SHARDS"; done
    # shellcheck disable=SC2046,SC2086
    wait_for $(names branch $shards) || return 1
    if [[ -z "${DRY_RUN:-}" && ! -f "$HARNESS/candidates.parquet" ]]; then
        # two shards finished together and neither wrote the table: one more pass writes it
        FORCE=1 launch branch_0 02b_harness_branch.sh 0 "NUM_SHARDS=$PT_SHARDS"
        wait_for branch_0 || return 1
    fi
}

launch_sweep() { local t; for t in $PT_SWEEP; do launch "sweep_$t" 04_head_sweep.sh "$t"; done; }
# shellcheck disable=SC2046,SC2086
wait_sweep() { wait_for $(names sweep $PT_SWEEP); }
# shellcheck disable=SC2086
pusht_closed() { run_closed "" 06_closed_loop.sh 07_closed_loop_analyze.sh $PT_CL; }

run_pusht() {
    local gate=0
    launch_wm
    if [[ "${SKIP_GATE:-0}" != 1 ]]; then launch_gate; gate=1; fi
    if [[ -n "$WM_JOB" ]]; then wait_for wm || return 1; fi
    launch_harness || return 1
    wait_for calib || return 1
    launch baseline 03_harness_eval_baseline.sh
    launch_sweep
    wait_sweep || return 1
    launch select 05_head_select.sh
    wait_for select || return 1
    wait_for baseline || return 1
    if (( gate )); then
        finish_gate || { echo "[local] the upgrade gate did not pass: stopping before the closed loop"; return 1; }
    fi
    echo "[local] compare $HARNESS/reports/value_head_selected.md with $HARNESS/reports/global_latent.md"
    pusht_closed
}

# ---- LIBERO -----------------------------------------------------------------

launch_libero_wm() {   # sets LB_WM_JOB to the job to wait for, or empty
    LB_WM_JOB=libero_wm
    if [[ "${SKIP_WM:-0}" == 1 ]]; then LB_WM_JOB=""; return; fi
    if [[ -n "${RETRAIN_WM:-}" ]]; then FORCE=1 launch libero_wm 20_libero_train_world_model.sh; return; fi
    if [[ "$(job_state libero_wm)" == none && -f "$LB_WM_DIR/best.json" ]]; then
        echo "[local] $(stamp) skip  libero_wm (trained outside this runner: $LB_WM_DIR/best.json; RETRAIN_WM=1 trains again)"
        LB_WM_JOB=""; return
    fi
    # finished: skipped; running in another runner: waited for; failed or stopped: resumed
    launch libero_wm 20_libero_train_world_model.sh
}

launch_libero_harness() {
    launch libero_rollouts 22_libero_harness_rollouts.sh
    wait_for libero_rollouts || return 1
    local t shards; shards="$(seq -s ' ' 0 $(( LB_SHARDS - 1 )))"
    for t in $shards; do launch "libero_branch_$t" 23_libero_harness_branch.sh "$t" "NUM_SHARDS=$LB_SHARDS"; done
    # shellcheck disable=SC2046,SC2086
    wait_for $(names libero_branch $shards) || return 1
    if [[ -z "${DRY_RUN:-}" && ! -f "$LB_HARNESS/candidates.parquet" ]]; then
        FORCE=1 launch libero_branch_0 23_libero_harness_branch.sh 0 "NUM_SHARDS=$LB_SHARDS"
        wait_for libero_branch_0 || return 1
    fi
}

launch_libero_sweep() { local t; for t in $LB_SWEEP; do launch "libero_sweep_$t" 25_libero_head_sweep.sh "$t"; done; }
# shellcheck disable=SC2046,SC2086
wait_libero_sweep() { wait_for $(names libero_sweep $LB_SWEEP); }
# shellcheck disable=SC2086
libero_closed() { run_closed libero_ 27_libero_closed_loop.sh 28_libero_closed_loop_analyze.sh $LB_CL; }

need_flip() { [[ -n "${IMAGE_FLIP:-}" ]] || { echo "[local] set IMAGE_FLIP=none or 180 from gate T0 (outputs/robometer_gate/t0/)"; return 1; }; }

run_libero() {
    local gate=0 t0=0
    launch_libero_wm
    if [[ "${REGEN_FAILURES:-0}" == 1 ]]; then launch libero_failures 21_libero_failure_dataset.sh; fi
    if [[ "${SKIP_GATE:-0}" != 1 ]]; then launch_gate; gate=1; fi
    # Gate T0 picks IMAGE_FLIP; it needs no world model, so it runs while the model trains.
    if [[ -z "${IMAGE_FLIP:-}" && "${SMOKE:-0}" != 1 ]]; then
        if [[ "${REGEN_FAILURES:-0}" == 1 ]]; then wait_for libero_failures || return 1; fi
        # shellcheck disable=SC2046
        launch robometer_t0 10_robometer_t0.sh "" $(failure_env); t0=1
    fi
    if [[ -n "$LB_WM_JOB" ]]; then wait_for libero_wm || return 1; fi
    launch_libero_harness || return 1
    if [[ -n "${IMAGE_FLIP:-}" ]]; then launch libero_t1 24_libero_robometer_t1.sh; fi
    launch_libero_sweep
    wait_libero_sweep || return 1
    launch libero_select 26_libero_head_select.sh
    wait_for libero_select || return 1
    if (( gate )); then
        finish_gate || { echo "[local] the upgrade gate did not pass: stopping before the closed loop"; return 1; }
    fi
    echo "[local] check $LB_HARNESS/reports/value_head_selected.md before trusting the closed loop"
    local ok=0
    libero_closed || ok=1
    if [[ -n "${IMAGE_FLIP:-}" ]]; then wait_for libero_t1 || ok=1; fi
    if (( t0 )); then
        wait_for robometer_t0 || ok=1
        echo "[local] gate T0 done: pick IMAGE_FLIP from outputs/robometer_gate/t0/, then run libero_t1"
    fi
    if [[ "${REGEN_FAILURES:-0}" == 1 ]]; then wait_for libero_failures || ok=1; fi
    return $ok
}

# shellcheck disable=SC2046  # failure_env expands to zero or one VAR=VALUE word
run_stage() {
    case "$1" in
        setup)           launch setup 00_setup.sh; wait_for setup ;;
        gate)            launch_gate; finish_gate ;;
        wm)              launch_wm; [[ -z "$WM_JOB" ]] || wait_for wm ;;
        harness)         launch_harness && wait_for calib ;;
        baseline)        launch baseline 03_harness_eval_baseline.sh; wait_for baseline ;;
        sweep)           launch_sweep; wait_sweep ;;
        select)          launch select 05_head_select.sh; wait_for select ;;
        closed)          pusht_closed ;;
        analyze)         ALWAYS=1 launch "analyze_$PHASE" 07_closed_loop_analyze.sh; wait_for "analyze_$PHASE" ;;
        pusht)           run_pusht ;;
        libero_wm)       launch_libero_wm; [[ -z "$LB_WM_JOB" ]] || wait_for libero_wm ;;
        libero_failures) launch libero_failures 21_libero_failure_dataset.sh; wait_for libero_failures ;;
        libero_harness)  launch_libero_harness ;;
        libero_t1)       need_flip && { launch libero_t1 24_libero_robometer_t1.sh; wait_for libero_t1; } ;;
        libero_sweep)    launch_libero_sweep; wait_libero_sweep ;;
        libero_select)   launch libero_select 26_libero_head_select.sh; wait_for libero_select ;;
        libero_closed)   libero_closed ;;
        libero_analyze)  ALWAYS=1 launch "libero_analyze_$PHASE" 28_libero_closed_loop_analyze.sh
                         wait_for "libero_analyze_$PHASE" ;;
        libero)          run_libero ;;
        robometer_t0)    launch robometer_t0 10_robometer_t0.sh "" $(failure_env); wait_for robometer_t0 ;;
        teacher_labels)  need_flip || return 1
                         launch teacher_0 11_teacher_labels.sh 0 $(failure_env)
                         launch teacher_1 11_teacher_labels.sh 1 $(failure_env)
                         wait_for teacher_0 teacher_1 ;;
        *) echo "[local] unknown stage '$1'"; usage; return 2 ;;
    esac
}

usage() { awk 'NR > 1 && /^#/ { sub(/^# ?/, ""); print; next } NR > 1 { exit }' "$0"; }

if (( $# == 0 )); then usage; exit 2; fi
# Reset the trap first: kill 0 also signals this shell, which would rerun the trap forever
trap 'trap - INT TERM; echo "[local] stopping every job"; kill 0' INT TERM
echo "[local] $(stamp) GPUs: ${GPU_LIST[*]} (x${PER_GPU:-1}); logs in logs/local/"
for stage in "$@"; do
    run_stage "$stage" || { echo "[local] $(stamp) stage '$stage' failed"; exit 1; }
done
echo "[local] $(stamp) all stages finished: $*"
