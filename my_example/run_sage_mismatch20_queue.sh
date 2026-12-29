#!/usr/bin/env bash
# Single-worker v5p. Compare with the batch EMA queue on identical seeds.
set -euo pipefail
cd "$(dirname "$0")/.."
test -d data/train
test -d data/test
test -x my_example/run_grpo_gemma.sh
export TUNIX_SAGE_EMA_TYPE="${TUNIX_SAGE_EMA_TYPE-batch}"
case "$TUNIX_SAGE_EMA_TYPE" in
  batch|group) ;;
  *) echo 'Expected batch or group' >&2; exit 2 ;;
esac
export TUNIX_SAGE_SCORE_OBJECTIVE="${TUNIX_SAGE_SCORE_OBJECTIVE-policy}"
case "$TUNIX_SAGE_SCORE_OBJECTIVE" in
  policy|total) ;;
  *) echo 'Expected policy or total' >&2; exit 2 ;;
esac
test -x .venv_jax081/bin/python
test -f my_example/run_sage.sh
mkdir -p logs
tag=sage_flip_score${TUNIX_SAGE_SCORE_OBJECTIVE}_${TUNIX_SAGE_EMA_TYPE}_ema0p5_batchcap0p2_freq2
q="$PWD/logs/queue_${tag}_seed5_0_13_21_42_mismatch20_$(TZ=Asia/Shanghai date +%Y%m%d_%H%M%S)"
mkdir "$q"

nohup bash -s -- "$q" "$tag" >"$q/queue.log" 2>&1 <<'QUEUE' &
set -euo pipefail
q=$1
tag=$2
readonly expected_type=$TUNIX_SAGE_EMA_TYPE expected_score=$TUNIX_SAGE_SCORE_OBJECTIVE
trap 'rc=$?; echo "$rc" >"$q/exit_code"' EXIT
exec 9>logs/.sage_m20_f2.lock
flock -n 9 || { echo '已有同配置队列'; exit 3; }
export PATH="$PWD/.venv_jax081/bin:$PATH"
unset JAX_PLATFORM_NAME TUNIX_SAGE_SMOKE_STEPS TUNIX_DTV_FLIP_MAX_FRACTION
unset TUNIX_DYNAMIC_SAMPLING TUNIX_PODS_KEEP_COUNT TUNIX_GRPO_BENCHMARK TUNIX_GRPO_FILTER_AUDIT
unset TUNIX_DBC_SELF_INF_POLICY TUNIX_DBC_SELF_INF_LOO_POLICY TUNIX_DBC_SELF_INF_LOO_POLICY_ONLY
unset TUNIX_ACTOR_GRAD_ACC_FACTOR TUNIX_ACTOR_PROMPT_GROUP_COALESCE
export JAX_PLATFORMS=tpu TPU_PROCESS_BOUNDS=1,1,1 TPU_CHIPS_PER_PROCESS_BOUNDS=2,2,1
export TPU_VISIBLE_CHIPS=0,1,2,3 CLOUD_TPU_TASK_ID=0 PYTHONUNBUFFERED=1
export TUNIX_REWARD_MODE=accuracy TUNIX_REWARD_RANK_NOISE_FRACTION=0.2
export TUNIX_SAGE=1 TUNIX_SAGE_EMA_BETA=0.5 TUNIX_SAGE_BUDGET=fraction TUNIX_SAGE_SAVE_MODEL=0
export TUNIX_DTV_FLIP_BATCH_FRACTION=0.2 TUNIX_DTV_FLIP_FREQUENCY=2

for seed in 5 0 13 21 42; do
  while pgrep -f '[p]ython.* -m my_example\.' >/dev/null; do
    echo "等待 worker 空闲，下一项 seed=$seed"
    sleep 30
  done
  export TUNIX_EXPERIMENT_SEED="$seed" TUNIX_REWARD_RANK_NOISE_SEED="$seed"
  (
    set +u
    if [[ -f my_example/.env ]]; then source my_example/.env; fi
    [[ $TUNIX_REWARD_RANK_NOISE_FRACTION == 0.2 && $TUNIX_REWARD_MODE == accuracy &&
       $TUNIX_EXPERIMENT_SEED == "$seed" && $TUNIX_REWARD_RANK_NOISE_SEED == "$seed" &&
       $TUNIX_SAGE_SCORE_OBJECTIVE == "$expected_score" &&
       $TUNIX_SAGE_EMA_TYPE == "$expected_type" && $TUNIX_SAGE == 1 && $TUNIX_SAGE_EMA_BETA == 0.5 && $TUNIX_SAGE_BUDGET == fraction &&
       $TUNIX_DTV_FLIP_BATCH_FRACTION == 0.2 && $TUNIX_DTV_FLIP_FREQUENCY == 2 &&
       -z $TUNIX_SAGE_SMOKE_STEPS && $TUNIX_SAGE_SAVE_MODEL == 0 ]]
  ) || { echo '.env 覆盖了实验参数，停止'; exit 2; }
  run="$PWD/logs/grpo_gsm8k_${tag}_seed${seed}_mismatch20_$(TZ=Asia/Shanghai date +%Y%m%d_%H%M%S)"
  mkdir "$run"
  git rev-parse HEAD >"$run/git_commit"
  echo "$run" >"$q/current_run"
  export TUNIX_MY_RESULT_DIR="$run/results"
  echo "START $run"
  rc=0
  bash my_example/run_sage.sh flip \
    --metrics-log-dir "$run/tensorboard" \
    --checkpoint-root "$run/checkpoints" \
    --output-dir "$run/model" >"$run/nohup.log" 2>&1 || rc=$?
  echo "$rc" >"$run/exit_code"
  if ((rc)); then echo "FAILED $run/nohup.log"; exit "$rc"; fi
  grep -F "Reward rank reversal enabled: fraction=0.2 seed=$seed" "$run/nohup.log" ||
    { echo "未确认噪声配置，停止队列"; exit 4; }
  python - "$run" "$expected_type" "$expected_score" <<'PYTHON'
import json
from pathlib import Path
import sys

path, = (Path(sys.argv[1]) / 'results').glob('*__decisions.jsonl')
rows = [json.loads(line) for line in path.read_text().splitlines()]
if len(rows) != 691 or any(
    r['ema_type'] != sys.argv[2] or r['edit'] != 'flip' or r['ema_beta'] != .5
    or r['score_objective'] != sys.argv[3] or r['edit_application'] != 'full'
    or r['frequency'] != 2 or r['configured_fraction'] != .2 or r['num_generations'] != 4
    or r['sage_ema_step'] != i or r['sage_enabled'] != bool(i % 2)
    for i, r in enumerate(rows, 1)):
  raise SystemExit('Unexpected SAGE configuration or incomplete run')
print('Actual edit fraction', rows[-1]['sage_cumulative_fraction'])
PYTHON
  echo "DONE seed=$seed"
done
QUEUE
echo "$!" >"$q/pid"
echo "q=$q"
echo "tail -f $q/queue.log"
