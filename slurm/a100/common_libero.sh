#!/bin/bash
# Shared setup for the LIBERO jobs (2*_libero_*.sh), sourced instead of
# common.sh: it sets the LIBERO world model and output names, then sources
# common.sh (same overrides, same SMOKE=1 switch). Every variable can be
# overridden from the environment, e.g. SUITE=libero_spatial sbatch ...

# World model: configs/libero_v2.yaml, trained by 20_libero_train_world_model.sh
WM_EXP="${WM_EXP:-predictor_libero_v2}"
TAG="${TAG:-libero_v2}"
source slurm/a100/common.sh

SUITE="${SUITE:-libero_10}"
POLICY_ID="${POLICY_ID:-lerobot/pi05_libero_finetuned}"
N_EXEC="${N_EXEC:-10}"            # pi0.5 actions executed per chunk (the harness's executed window)
CAMERA="${CAMERA:-256}"           # render size; pi05_libero_finetuned declares 256x256 inputs
# Init states per task: the harness (training and gate data) and the tuning
# phase use 25..49, the final closed-loop evaluation 0..24, which no training
# row comes from.
HARNESS_INIT_OFFSET="${HARNESS_INIT_OFFSET:-25}"
if [[ "${SMOKE:-0}" == 1 ]]; then
    export TASK_IDS="${TASK_IDS:-0 1}" LIBERO_MAX_STEPS="${LIBERO_MAX_STEPS:-120}"
    echo "[libero] SMOKE run: tasks $TASK_IDS, at most $LIBERO_MAX_STEPS steps per episode"
fi
LIBERO_ARGS=(--suite "$SUITE" --camera_size "$CAMERA" --n_action_steps "$N_EXEC")
# shellcheck disable=SC2206
if [[ -n "${TASK_IDS:-}" ]]; then LIBERO_ARGS+=(--task_ids $TASK_IDS); fi
if [[ -n "${LIBERO_MAX_STEPS:-}" ]]; then LIBERO_ARGS+=(--max_steps "$LIBERO_MAX_STEPS"); fi

# LIBERO asks for its asset paths on stdin at the first import unless
# ~/.libero/config.yaml (or $LIBERO_CONFIG_PATH/config.yaml) exists; write one
# pointing at the installed package so batch jobs never block on that prompt.
if [[ -z "${LIBERO_CONFIG_PATH:-}" && ! -f "$HOME/.libero/config.yaml" ]]; then
    export LIBERO_CONFIG_PATH="$PWD/.libero"
    if [[ ! -f "$LIBERO_CONFIG_PATH/config.yaml" ]]; then
        root=$($RUN python -c "import importlib.util, os; s = importlib.util.find_spec('libero'); \
print(os.path.join(list(s.submodule_search_locations)[0], 'libero'))")
        mkdir -p "$LIBERO_CONFIG_PATH"
        printf 'benchmark_root: %s\nbddl_files: %s/bddl_files\ninit_states: %s/init_files\ndatasets: %s/../datasets\nassets: %s/assets\n' \
            "$root" "$root" "$root" "$root" "$root" > "$LIBERO_CONFIG_PATH/config.yaml"
        echo "[libero] wrote $LIBERO_CONFIG_PATH/config.yaml (benchmark_root=$root)"
    fi
fi
echo "[libero] SUITE=$SUITE POLICY_ID=$POLICY_ID N_EXEC=$N_EXEC HARNESS=$HARNESS"
