#!/usr/bin/env bash
# One four-chip v5p worker. All jobs are independent, one process per chip.
set -euo pipefail
cd "$(dirname "$0")/.."
plan=${1:-all}
case "$plan" in
  all|priority|extra) ;;
  *) echo 'Usage: bash my_example/run_sage_policy_parallel.sh [all|priority|extra]' >&2; exit 2 ;;
esac
for required in .venv_jax081/bin/python my_example/run_grpo_gemma.sh data/train data/test; do
  [[ -x "$required" ]] || { echo "Cannot access $required" >&2; exit 2; }
done
mkdir -p logs
exec 9>logs/.sage_m20_f2.lock
flock -n 9 || { echo 'Another SAGE queue is active' >&2; exit 3; }
if pgrep -af '[p]ython[0-9.]*[[:space:]]+-m[[:space:]]+my_example\.'; then
  echo 'Worker busy, no jobs started' >&2
  exit 3
fi
# run_grpo_gemma.sh sources .env again. Reject overrides to the experiment.
if [[ -f my_example/.env ]] && grep -Eq '^[[:space:]]*(export[[:space:]]+)?(TUNIX_|TPU_|JAX_|CLOUD_TPU_TASK_ID=)' my_example/.env; then
  echo 'Check my_example/.env for TUNIX, JAX or TPU overrides before starting' >&2
  exit 2
fi
export PATH="$PWD/.venv_jax081/bin:$PATH"
unset JAX_PLATFORM_NAME TUNIX_SAGE_SMOKE_STEPS TUNIX_DTV_FLIP_MAX_FRACTION
unset TUNIX_DYNAMIC_SAMPLING TUNIX_PODS_KEEP_COUNT TUNIX_GRPO_BENCHMARK TUNIX_GRPO_FILTER_AUDIT
unset TUNIX_DBC_SELF_INF_POLICY TUNIX_DBC_SELF_INF_LOO_POLICY TUNIX_DBC_SELF_INF_LOO_POLICY_ONLY
unset TUNIX_ACTOR_GRAD_ACC_FACTOR TUNIX_ACTOR_PROMPT_GROUP_COALESCE
export JAX_PLATFORMS=tpu TPU_PROCESS_BOUNDS=1,1,1 TPU_CHIPS_PER_PROCESS_BOUNDS=1,1,1
export CLOUD_TPU_TASK_ID=0 PYTHONUNBUFFERED=1
export TUNIX_EXPERIMENT_SEED=5 TUNIX_REWARD_RANK_NOISE_SEED=5
export TUNIX_REWARD_MODE=accuracy TUNIX_REWARD_RANK_NOISE_FRACTION=0.2
export TUNIX_SAGE_SCORE_OBJECTIVE=policy TUNIX_SAGE_BUDGET=fraction TUNIX_SAGE_SAVE_MODEL=0
export TUNIX_DTV_FLIP_BATCH_FRACTION=0.2 TUNIX_DTV_FLIP_FREQUENCY=2
q="$PWD/logs/parallel_sage_policy_${plan}_1chip_seed5_mismatch20_$(TZ=Asia/Shanghai date +%Y%m%d_%H%M%S)"
mkdir "$q"
git rev-parse HEAD >"$q/git_commit"
nohup bash -s -- "$q" "$plan" >"$q/parallel.log" 2>&1 <<'QUEUE' &
set -euo pipefail
q=$1
plan=$2
trap 'echo "$?" >"$q/exit_code"' EXIT

run_one() (
  local chip=$1 mode=$2 beta=$3
  local id="${mode}_ema${beta//./p}"
  local stamp
  stamp=$(TZ=Asia/Shanghai date +%Y%m%d_%H%M%S)
  local run="$PWD/logs/grpo_gsm8k_sage_flip_scorepolicy_${id}_batchcap0p2_freq2_seed5_mismatch20_1chip${chip}_$stamp"
  mkdir "$run"
  trap 'rc=$?; echo "$rc" >"$run/exit_code"; echo "EXIT $id chip=$chip code=$rc $(date -Is)"' EXIT
  echo "$run" >"$q/$id.run"
  cp "$q/git_commit" "$run/git_commit"
  echo "$BASHPID" >"$run/pid"
  date +%s >"$run/start_epoch"
  export TPU_VISIBLE_CHIPS="$chip" TPU_PROCESS_PORT="$((18500 + chip))"
  export TPU_PROCESS_ADDRESSES="localhost:$TPU_PROCESS_PORT"
  export TUNIX_SAGE_EMA_TYPE="$mode" TUNIX_SAGE_EMA_BETA="$beta"
  export TUNIX_MY_RESULT_DIR="$run/results"
  echo "START $id chip=$chip $(date -Is) $run"
  bash my_example/run_sage.sh flip --mesh-counts 1,1 \
    --test-micro-batch-size 1 --num-test-batches 1319 \
    --metrics-log-dir "$run/tensorboard" --checkpoint-root "$run/checkpoints" \
    --output-dir "$run/model" >"$run/nohup.log" 2>&1
  grep -Fq 'Using mesh counts: (1, 1)' "$run/nohup.log"
  grep -Fq 'Reward rank reversal enabled: fraction=0.2 seed=5' "$run/nohup.log"
  python - "$run" "$mode" "$beta" <<'PY'
import json
from pathlib import Path
import sys

run, mode, beta = sys.argv[1:]
results = Path(run) / 'results'
dec, = results.glob('*__decisions.jsonl')
meta, = results.glob('*__eval_accuracy__meta.json')
rows = [json.loads(line) for line in dec.read_text().splitlines() if line.strip()]
if len(rows) != 691 or any(
    r['method'] != 'sage' or r['edit'] != 'flip' or r['score_objective'] != 'policy'
    or r['edit_application'] != 'full' or r['ema_type'] != mode or r['ema_beta'] != float(beta)
    or r['frequency'] != 2 or r['configured_fraction'] != .2 or r['num_generations'] != 4
    or r['sage_ema_step'] != i or r['sage_enabled'] != bool(i % 2)
    or r['sage_quota'] != (4 if i % 2 else 0) or sum(r['valid']) != 16
    for i, r in enumerate(rows, 1)):
    raise SystemExit('Incomplete run or unexpected SAGE settings: ' + run)
data = json.loads(meta.read_text())
pre, post = data['pre-train'], data['post-train']
if pre['total'] != 1319 or post['total'] != 1319:
    raise SystemExit('Incomplete GSM8K evaluation: ' + run)
print(f"RESULT {mode} beta={beta} pre={pre['accuracy']:.3f}% post={post['accuracy']:.3f}% "
      f"flip={rows[-1]['sage_cumulative_fraction']:.3%}")
PY
)

wave() {
  local spec chip mode beta pid rc=0
  local -a pids=()
  for spec in "$@"; do
    IFS=: read -r chip mode beta <<<"$spec"
    run_one "$chip" "$mode" "$beta" &
    pids+=("$!")
  done
  for pid in "${pids[@]}"; do
    wait "$pid" || rc=$?
  done
  return "$rc"
}
if [[ $plan != extra ]]; then
  wave 0:batch:0 1:group:0 2:batch:0.5 3:group:0.5
fi
if [[ $plan != priority ]]; then
  wave 2:batch:0.2 3:group:0.2
fi
QUEUE
echo "$!" >"$q/pid"
printf 'q=%q\ntail -f %q\n' "$q" "$q/parallel.log"
