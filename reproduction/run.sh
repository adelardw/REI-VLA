#!/usr/bin/env bash
# Run from any directory. Caches and output stay under reproduction/.
set -eu
cd "$(dirname "$0")"
export PYTHONPATH="$PWD:$PWD/..:${LIBERO_ROOT:-$PWD/local/LIBERO}${PYTHONPATH:+:$PYTHONPATH}"
export MODEL_HUB="${MODEL_HUB:-${HF_HOME:-$HOME/.cache/huggingface}/hub}"
export LIBERO_CONFIG_PATH="$PWD/local/config"
export MUJOCO_GL="${MUJOCO_GL:-egl}" PYOPENGL_PLATFORM="${PYOPENGL_PLATFORM:-egl}"
export OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=2
export PYTORCH_CUDA_ALLOC_CONF="${PYTORCH_CUDA_ALLOC_CONF:-expandable_segments:True}"
export PYTHONDONTWRITEBYTECODE=1
python="${PYTHON:-python3}"
if [ "$#" -eq 0 ]; then
    echo "Usage: bash reproduction/run.sh {list|fetch|prepare|inputs|backbone|train|evaluate|verify|stops|paired|euler|endpoint|followup|profile_policy|scene_pairs|scene_rollout|isolated|final_checks|publication|smoke} [args...]" >&2
    exit 2
fi
command=$1
shift
case "$command" in
    list) exec "$python" -c 'import json; print(*json.load(open("trials.json")), sep="\n")' ;;
    fetch) exec "$python" -u fetch_libero.py "$@" ;;
    prepare) exec "$python" -u prepare.py "$@" ;;
    backbone) exec "$python" -u backbone.py "$@" ;;
    verify) exec "$python" -u verify_results.py "$@" ;;
    paired) exec "$python" -u paired.py "$@" ;;
    followup) exec "$python" -u followup.py "$@" ;;
    euler) exec "$python" -u euler.py "$@" ;;
    endpoint) exec "$python" -u endpoint.py "$@" ;;
    stops) exec "$python" -u stops.py "$@" ;;
    smoke) exec "$python" -u smoke.py "$@" ;;
    final_checks) exec "$python" -u final_checks.py "$@" ;;
    publication)
        cd ..
        for script in compare selection_effects half figure archive; do
            "$python" -B "results/joint-libero/publication/$script.py"
        done ;;
    inputs|train|evaluate|profile_policy|scene_pairs|scene_rollout|isolated)
        export HF_HUB_OFFLINE=1
        "$python" sim_config.py
        exec "$python" -u "$command.py" "$@" ;;
    *) echo "Unknown command $command" >&2; exit 2 ;;
esac
