#!/usr/bin/env bash
# Run the A100 pipeline on one server without SLURM. Jobs are the same stage
# scripts the SLURM chain submits; this runner spreads them over the server's
# GPUs (one job per GPU by default) and starts each one when its inputs exist.
#
# Usage, from the repo root (run it inside tmux or under nohup: the full
# pipeline takes a day or more):
#   bash slurm/a100/run_local.sh setup                 # environment and tests, once
#   SMOKE=1 bash slurm/a100/run_local.sh pusht         # tiny end-to-end check
#   bash slurm/a100/run_local.sh pusht                 # gate + world model + harness + sweep + closed loop (tune)
#   bash slurm/a100/run_local.sh closed analyze        # another closed-loop round (see the README)
#
# Stages: setup gate wm harness baseline sweep select closed analyze robometer_t0 teacher_labels
# Group:  pusht = gate, wm, harness, baseline, sweep, select, closed, analyze, overlapped
#         across the GPUs (the upgrade gate runs next to the world-model training,
#         and the closed loop starts only if the gate passed).
#
# Settings (environment variables; every common.sh variable works too):
#   GPUS="0 1 2 3"   GPU indices to use (default: every GPU nvidia-smi lists)
#   PER_GPU=1        jobs per GPU at once
#   FORCE=1          rerun jobs that already finished (by default they are skipped,
#                    so rerunning the same command resumes an interrupted pipeline)
#   SKIP_GATE=1      leave the upgrade gate out of the pusht group
#   DRY_RUN=1        print the schedule and run nothing
# Logs: logs/local/<TAG>/<job>.log, with <job>.rc holding each job's exit code.

set -uo pipefail
cd "$(git rev-parse --show-toplevel)"
source slurm/a100/common.sh >/dev/null   # TAG, WM_DIR, HARNESS, SMOKE defaults
set +e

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
# The branching shards stay at 4 whatever the GPU count, so an interrupted run
# resumes with the same anchor split.
export NUM_SHARDS="${NUM_SHARDS:-4}"
LOGDIR="logs/local/$TAG"
mkdir -p "$LOGDIR"

if [[ "${SMOKE:-0}" == 1 ]]; then
    SWEEP_TASKS="4 13"; CL_TASKS="0 1 2"; SKIP_GATE=1
else
    SWEEP_TASKS="$(seq -s ' ' 0 13)"; CL_TASKS="$(seq -s ' ' 0 6)"
fi
BRANCH_TASKS="$(seq -s ' ' 0 $(( NUM_SHARDS - 1 )))"

SLOT_PID=(); for (( i = 0; i < NSLOTS; i++ )); do SLOT_PID[i]=""; done
JOB_NAMES=(); JOB_PIDS=()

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

# launch NAME SCRIPT [ARRAY_TASK_ID]: run slurm/a100/SCRIPT on the next free GPU.
# Skipped if it already finished (exit code 0) unless FORCE=1 or ALWAYS=1.
launch() {
    local name=$1 script=$2 task=${3:-}
    local rc="$LOGDIR/$name.rc" log="$LOGDIR/$name.log"
    if [[ -z "${FORCE:-}" && -z "${ALWAYS:-}" && -f "$rc" && "$(cat "$rc")" == 0 ]]; then
        echo "[local] $(stamp) skip  $name (finished before; FORCE=1 reruns it)"
        return
    fi
    rm -f "$rc"
    acquire_slot
    local gpu=${GPU_LIST[$(( FREE_SLOT % NGPU ))]}
    echo "[local] $(stamp) start $name on GPU $gpu -> $log"
    (
        export CUDA_VISIBLE_DEVICES=$gpu
        if [[ -n "$task" ]]; then export SLURM_ARRAY_TASK_ID=$task; fi
        if [[ -n "${DRY_RUN:-}" ]]; then
            echo "dry run: slurm/a100/$script task=${task:-none} gpu=$gpu" > "$log"
            sleep "${DRY_SLEEP:-0.5}"
            code=0; [[ " ${DRY_FAIL:-} " == *" $name "* ]] && code=1
        else
            bash "slurm/a100/$script" > "$log" 2>&1; code=$?
        fi
        echo "$code" > "$rc"
    ) &
    SLOT_PID[FREE_SLOT]=$!
    JOB_NAMES+=("$name"); JOB_PIDS+=("$!")
}

job_alive() {   # job_alive NAME: true while the job's process runs
    local i
    for (( i = ${#JOB_NAMES[@]} - 1; i >= 0; i-- )); do
        if [[ "${JOB_NAMES[i]}" == "$1" ]]; then kill -0 "${JOB_PIDS[i]}" 2>/dev/null; return; fi
    done
    return 1
}

# wait_for NAME...: block until every named job has finished; fail if any failed.
wait_for() {
    local n bad=""
    for n in "$@"; do
        while [[ ! -f "$LOGDIR/$n.rc" ]]; do
            if ! job_alive "$n"; then
                sleep 1; [[ -f "$LOGDIR/$n.rc" ]] || echo "killed" > "$LOGDIR/$n.rc"
            else
                sleep "$POLL"
            fi
        done
    done
    for n in "$@"; do [[ "$(cat "$LOGDIR/$n.rc")" == 0 ]] || bad="$bad $n"; done
    if [[ -n "$bad" ]]; then
        echo "[local] $(stamp) FAILED:$bad (logs in $LOGDIR/)"
        return 1
    fi
    echo "[local] $(stamp) done  $*"
}

names() { local p=$1 t out=""; shift; for t in "$@"; do out="$out ${p}_$t"; done; echo "$out"; }

# ---- stages -----------------------------------------------------------------

launch_wm() {   # sets WM_JOB to the job to wait for, or empty if already trained
    WM_JOB=""
    if [[ "${SKIP_WM:-0}" == 1 || ( -f "$WM_DIR/best.json" && -z "${RETRAIN_WM:-}" ) ]]; then
        echo "[local] $(stamp) skip  wm ($WM_DIR/best.json exists; RETRAIN_WM=1 trains again)"
        return
    fi
    FORCE=1 launch wm 00b_train_world_model.sh; WM_JOB=wm
}

launch_gate() { launch gate_pre 01a_upgrade_gate_pre.sh; launch gate_post 01b_upgrade_gate_post.sh; }
finish_gate() {
    wait_for gate_pre gate_post || return 1
    ALWAYS=1 launch gate_compare 01c_upgrade_gate_compare.sh
    wait_for gate_compare
}

# harness: rollouts, then the branch shards; the reward calibration runs alongside
launch_harness() {
    launch rollouts 02a_harness_rollouts.sh
    launch calib 02c_reward_calibration.sh
    wait_for rollouts || return 1
    local t; for t in $BRANCH_TASKS; do launch "branch_$t" 02b_harness_branch.sh "$t"; done
    # shellcheck disable=SC2046
    wait_for $(names branch $BRANCH_TASKS) || return 1
    if [[ -z "${DRY_RUN:-}" && ! -f "$HARNESS/candidates.parquet" ]]; then
        # two shards finished together and neither wrote the table: one more pass writes it
        FORCE=1 launch branch_0 02b_harness_branch.sh 0
        wait_for branch_0 || return 1
    fi
}

launch_sweep() { local t; for t in $SWEEP_TASKS; do launch "sweep_$t" 04_head_sweep.sh "$t"; done; }
# shellcheck disable=SC2046
wait_sweep() { wait_for $(names sweep $SWEEP_TASKS); }

run_closed() {   # every condition, then the paired analysis even if one failed
    local t ok=0
    for t in $CL_TASKS; do ALWAYS=1 launch "closed_${PHASE}_$t" 06_closed_loop.sh "$t"; done
    # shellcheck disable=SC2046
    wait_for $(names "closed_${PHASE}" $CL_TASKS) || ok=1
    ALWAYS=1 launch "analyze_$PHASE" 07_closed_loop_analyze.sh
    wait_for "analyze_$PHASE" || ok=1
    return $ok
}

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
    run_closed
}

run_stage() {
    case "$1" in
        setup)          launch setup 00_setup.sh; wait_for setup ;;
        gate)           launch_gate; finish_gate ;;
        wm)             launch_wm; [[ -z "$WM_JOB" ]] || wait_for wm ;;
        harness)        launch_harness && wait_for calib ;;
        baseline)       launch baseline 03_harness_eval_baseline.sh; wait_for baseline ;;
        sweep)          launch_sweep; wait_sweep ;;
        select)         launch select 05_head_select.sh; wait_for select ;;
        closed)         run_closed ;;
        analyze)        ALWAYS=1 launch "analyze_$PHASE" 07_closed_loop_analyze.sh; wait_for "analyze_$PHASE" ;;
        robometer_t0)   launch robometer_t0 10_robometer_t0.sh; wait_for robometer_t0 ;;
        teacher_labels) launch teacher_0 11_teacher_labels.sh 0; launch teacher_1 11_teacher_labels.sh 1
                        wait_for teacher_0 teacher_1 ;;
        pusht)          run_pusht ;;
        *) echo "[local] unknown stage '$1'"; sed -n '2,30p' "$0"; return 2 ;;
    esac
}

if (( $# == 0 )); then sed -n '2,30p' "$0"; exit 2; fi
trap 'echo "[local] stopping every job"; kill 0' INT TERM
echo "[local] $(stamp) GPUs: ${GPU_LIST[*]} (x${PER_GPU:-1}); tag $TAG; logs in $LOGDIR/"
for stage in "$@"; do
    run_stage "$stage" || { echo "[local] $(stamp) stage '$stage' failed"; exit 1; }
done
echo "[local] $(stamp) all stages finished: $*"
