#!/usr/bin/env bash
# Execute the Method panels from a checkout or an unpacked git archive.
set -euo pipefail
cd "$(dirname "$0")/.."
umask 077
mkdir -p controlled_verification/runs
run=$(mktemp -d "$PWD/controlled_verification/runs/method_$(date -u +%Y%m%dT%H%M%SZ).XXXXXX")
echo "Run directory: $run"
trap 'echo "$?" > "$run/exit_code"' EXIT
export MPLCONFIGDIR="$run/.mpl" MPLBACKEND=Agg PYTHONDONTWRITEBYTECODE=1 PYTHONUNBUFFERED=1
export OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 VECLIB_MAXIMUM_THREADS=1
export CV_METHOD_OUTPUT="$run"
plot_python() {
    local candidate installer=""
    for candidate in "${CV_PYTHON:-}" python3 "$PWD/.venv_jax081/bin/python" "$HOME/Project_8k/tunix/.venv_jax081/bin/python"; do
        [[ -n "$candidate" ]] && command -v "$candidate" >/dev/null || continue
        if "$candidate" -c 'import numpy, matplotlib.pyplot, PIL.Image' >/dev/null 2>&1; then
            echo "$candidate"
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
    # --target keeps the worker Python unchanged and needs no venv/ensurepip.
    "$installer" -m pip install --disable-pip-version-check --only-binary=:all: \
        --target "$run/.deps" 'numpy>=1.24' 'matplotlib>=3.7' 'Pillow>=9' >&2 || return 1
    echo "$installer"
}
run_method() {
    local py
    py=$(plot_python) || return 1
    if [[ -d "$run/.deps" ]]; then
        export PYTHONPATH="$run/.deps${PYTHONPATH:+:$PYTHONPATH}"
    fi
    "$py" -c 'import sys,numpy,matplotlib,PIL; print(sys.executable,sys.version,numpy.__version__,matplotlib.__version__,PIL.__version__)'
    "$py" -m unittest -v controlled_verification.test_toy_grpo
    "$py" -m controlled_verification.method_run
}
run_method 2>&1 | tee "$run/run.log"
echo "Completed: $run/geometry_audit/tradeoff"
