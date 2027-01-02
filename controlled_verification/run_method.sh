#!/usr/bin/env bash
# Generate the Method panels at fixed paths. Never touch training environments.
set -euo pipefail
cd "$(dirname "$0")/.."
umask 077
if [[ $# -gt 1 || ( $# -eq 1 && $1 != --clean-old-runs && $1 != --batch-study && $1 != --paper-group && $1 != --group-only && $1 != --grpo-only ) ]]; then
    echo "Usage: bash controlled_verification/run_method.sh [--paper-group | --group-only | --grpo-only | --clean-old-runs | --batch-study]" >&2
    exit 2
fi
root=${CV_PROJECT_ROOT:-$PWD}
plots="$root/logs/plots"
data="$plots/dtv_data"
cache="$root/logs/.dtv-cache"
mkdir -p "$data" "$cache"
echo "Figures: $plots"
prefix=""
if [[ ${1:-} == --group-only ]]; then
    prefix=group_
elif [[ ${1:-} == --paper-group ]]; then
    prefix=paper_group_
fi
trap 'echo "$?" > "$data/${prefix}exit_code"' EXIT
export MPLCONFIGDIR="$cache/mpl" MPLBACKEND=Agg PYTHONDONTWRITEBYTECODE=1 PYTHONUNBUFFERED=1
export OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 VECLIB_MAXIMUM_THREADS=1
export CV_METHOD_OUTPUT="$plots"
plot_python() {
    local candidate installer="" tag deps
    for candidate in "${CV_PYTHON:-}" python3 "$root/.venv_jax081/bin/python"; do
        [[ -n "$candidate" ]] && command -v "$candidate" >/dev/null || continue
        if "$candidate" -c 'import numpy, matplotlib, PIL.Image' >/dev/null 2>&1; then
            py=$candidate
            return 0
        fi
        tag=$("$candidate" -c 'import sys; print(sys.implementation.cache_tag)') || continue
        deps="$cache/$tag"
        if [[ -d "$deps" ]] && PYTHONPATH="$deps" "$candidate" -c 'import numpy, matplotlib, PIL.Image' >/dev/null 2>&1; then
            export PYTHONPATH="$deps${PYTHONPATH:+:$PYTHONPATH}"
            py=$candidate
            return 0
        fi
        if [[ -z "$installer" ]] && "$candidate" -m pip --version >/dev/null 2>&1; then
            installer=$candidate
        fi
    done
    if [[ -z "$installer" ]]; then
        echo "Set CV_PYTHON to a Python with NumPy, Matplotlib and Pillow, or one with pip." >&2
        return 1
    fi
    py=$installer
    tag=$("$py" -c 'import sys; print(sys.implementation.cache_tag)')
    "$py" -m pip install --disable-pip-version-check --only-binary=:all: --upgrade \
        --target "$cache/$tag" 'numpy>=1.24' 'matplotlib>=3.7' 'Pillow>=9'
    export PYTHONPATH="$cache/$tag${PYTHONPATH:+:$PYTHONPATH}"
}
run_method() {
    local py
    plot_python
    "$py" -c 'import sys,numpy,matplotlib,PIL; print(sys.executable,sys.version,numpy.__version__,matplotlib.__version__,PIL.__version__)'
    "$py" -m unittest -v controlled_verification.test_toy_grpo
    if [[ ${1:-} == --group-only || ${1:-} == --paper-group ]]; then
        "$py" -m unittest -v controlled_verification.test_group_rank
        if [[ $1 == --paper-group ]]; then
            "$py" -m controlled_verification.group_paper
        else
            "$py" -m controlled_verification.group_rank
        fi
        return
    fi
    if [[ ${1:-} == --grpo-only ]]; then
        "$py" -m controlled_verification.batch_rank --grpo-only
        return
    fi
    "$py" -m controlled_verification.method_run
    if [[ ${1:-} == --batch-study ]]; then
        "$py" -m controlled_verification.batch_rank
    fi
    if [[ ${1:-} == --clean-old-runs ]]; then
        "$py" -m controlled_verification.cleanup_runs "$root"
    fi
}
run_method "$@" 2>&1 | tee "$data/${prefix}run.log"
if [[ ${1:-} == --group-only ]]; then
    echo "Completed: $plots/DTV_Group_GRPO_PNG.zip"
elif [[ ${1:-} == --paper-group ]]; then
    echo "Completed: $plots/DTV_Group_Paper_PNG.zip"
elif [[ ${1:-} == --grpo-only ]]; then
    echo "Completed: $plots/DTV_GRPO_PNG.zip"
elif [[ ${1:-} == --batch-study ]]; then
    echo "Completed: $plots/DTV_Batch_PNG.zip"
else
    echo "Completed: $plots/DTV_Tradeoff_PNG.zip"
fi
