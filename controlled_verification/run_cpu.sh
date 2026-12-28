#!/usr/bin/env bash
# Run locally, or stream just the controlled experiment into a fresh worker folder.
set -euo pipefail
cd "$(dirname "$0")/.."

if [[ ${1:-} == --ssh && $# == 2 ]]; then
    [[ $2 =~ ^[a-zA-Z0-9][a-zA-Z0-9._-]*$ ]] || exit 2
    files=(README.md gaussian_preview.py pack_png.py paper_style.py test_toy_grpo.py toy_grpo.py run_cpu.sh)
    paths=("${files[@]/#/controlled_verification/}")
    COPYFILE_DISABLE=1 tar -cf - "${paths[@]}" | ssh -T -o ConnectTimeout=15 "$2" '
        set -eu
        cd "$HOME/Project_8k/tunix"
        root=$PWD
        umask 077
        mkdir -p controlled_verification/runs
        run=$(mktemp -d "$root/controlled_verification/runs/$(date -u +%Y%m%dT%H%M%SZ).XXXXXX")
        echo "Host $(hostname) | Output $run"
        cd "$run"
        tar -xf -
        sha256sum controlled_verification/* > sources.sha256
        export CV_PYTHON="$root/.venv_jax081/bin/python"
        nohup bash controlled_verification/run_cpu.sh --isolated >run.log 2>&1 </dev/null &
        pid=$!
        echo "$pid" > run.pid
        echo "PID $pid | Log $run/run.log"
        wait "$pid" || { code=$?; tail -50 run.log; exit "$code"; }
        tail -25 run.log
    '
    exit 0
fi

if [[ $# == 1 && $1 == --isolated ]]; then
    trap 'echo "$?" > exit_code' EXIT
    export MPLCONFIGDIR="$PWD/.mpl"
elif [[ $# != 0 ]]; then
    echo "Usage: bash controlled_verification/run_cpu.sh [--ssh HOST]" >&2
    exit 2
fi
export MPLBACKEND=Agg PYTHONDONTWRITEBYTECODE=1 PYTHONUNBUFFERED=1
export OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 VECLIB_MAXIMUM_THREADS=1
py=""
for candidate in "${CV_PYTHON:-}" python3; do
    if [[ -n "$candidate" ]] && "$candidate" -c 'import numpy, matplotlib, PIL' 2>/dev/null; then
        py=$candidate
        break
    fi
done
if [[ -z "$py" && ${1:-} == --isolated ]]; then
    # Never install into the worker's training environment.
    python3 -m venv .plot-venv
    py="$PWD/.plot-venv/bin/python"
    "$py" -m pip install --disable-pip-version-check 'numpy>=1.24' 'matplotlib>=3.7' 'Pillow>=9'
fi
if [[ -z "$py" ]]; then
    echo 'Set CV_PYTHON to a Python with NumPy, Matplotlib and Pillow.' >&2
    exit 1
fi
"$py" -c 'import sys, numpy, matplotlib, PIL; print(sys.executable, sys.version, numpy.__version__, matplotlib.__version__, PIL.__version__)'
"$py" -m unittest -v controlled_verification.test_toy_grpo
"$py" -m controlled_verification.gaussian_preview
"$py" -m controlled_verification.toy_grpo --success 20 50 80
"$py" -m controlled_verification.pack_png
echo "Completed: $PWD/controlled_verification/results"
