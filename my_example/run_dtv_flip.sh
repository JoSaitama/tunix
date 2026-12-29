#!/usr/bin/env bash
set -euo pipefail

ROOT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"

# Usage: run_dtv_flip.sh [dtv|dtv-loo|random|filter] [batch|group] [existing GRPO flags...]
SCORE="${1:-dtv}"
if [ "$#" -gt 0 ]; then shift; fi
SCOPE="${1:-batch}"
if [ "$#" -gt 0 ]; then shift; fi
RANDOM_FLIP=0
FILTER=0
case "$SCORE" in
  dtv) LOO=0 ;;
  dtv-loo) LOO=1 ;;
  random) LOO=0; RANDOM_FLIP=1 ;;
  filter) LOO=0; FILTER=1 ;;
  *) echo "error: method must be dtv, dtv-loo, random or filter" >&2; exit 2 ;;
esac
case "$SCOPE" in
  batch|group) ;;
  *) echo "error: scope must be batch or group" >&2; exit 2 ;;
esac
# Keep this experiment's method unambiguous; other GRPO flags are forwarded.
for arg in "$@"; do
  case "$arg" in
    --use-dbc-*|--use-dynamic-batch-curation*)
      echo "error: dtv-flip already selects the curation method" >&2; exit 2 ;;
  esac
done

MAX_FLIP_FRACTION="${TUNIX_DTV_FLIP_MAX_FRACTION:-0.1}"
BATCH_FLIP_FRACTION="${TUNIX_DTV_FLIP_BATCH_FRACTION:-}"
if [ "$RANDOM_FLIP" = 1 ] || [ "$FILTER" = 1 ]; then
  if [ "$SCOPE" != batch ]; then
    echo "error: $SCORE requires batch scope" >&2
    exit 2
  fi
  BATCH_FLIP_FRACTION="${BATCH_FLIP_FRACTION:-0.1}"
fi
FREQUENCY="${TUNIX_DTV_FLIP_FREQUENCY-1}"
FRACTION_ENV=TUNIX_DTV_FLIP_MAX_FRACTION
QUOTA_SLUG=cap
if [ -n "$BATCH_FLIP_FRACTION" ]; then
  FRACTION_ENV=TUNIX_DTV_FLIP_BATCH_FRACTION
  QUOTA_SLUG=batchcap
fi
FRACTION="${BATCH_FLIP_FRACTION:-$MAX_FLIP_FRACTION}"
if ! [[ "$FRACTION" =~ ^(0([.][0-9]+)?|1([.]0+)?)$ ]]; then
  echo "error: $FRACTION_ENV must be a decimal in [0, 1]" >&2
  exit 2
fi
if ! [[ "$FREQUENCY" =~ ^[1-9][0-9]{0,9}$ ]] || [ "$FREQUENCY" -gt 2147483647 ]; then
  echo "error: TUNIX_DTV_FLIP_FREQUENCY must be an integer in [1, 2147483647]" >&2
  exit 2
fi
QUOTA_SLUG+="${FRACTION//./p}"
if [ "$FREQUENCY" != 1 ] || [ -n "$BATCH_FLIP_FRACTION" ]; then
  QUOTA_SLUG+="_freq${FREQUENCY}"
fi

RUN_TS="$(date +%Y%m%d_%H%M%S)_$$"
LABEL="dtv-flip_${SCORE}_${SCOPE}_${QUOTA_SLUG}_${RUN_TS}"
if [ "$FILTER" = 1 ]; then
  LABEL="dtv-filter_${SCOPE}_${QUOTA_SLUG}_${RUN_TS}"
fi
if [ "${TUNIX_SAGE:-0}" = 1 ]; then
  export TUNIX_SAGE_SCORE_OBJECTIVE="${TUNIX_SAGE_SCORE_OBJECTIVE-policy}"
  case "$TUNIX_SAGE_SCORE_OBJECTIVE" in
    policy|total) ;;
    *) echo 'TUNIX_SAGE_SCORE_OBJECTIVE must be policy or total' >&2; exit 2 ;;
  esac
  EMA_SUFFIX=""
  if [ "${TUNIX_SAGE_EMA_TYPE:-batch}" = group ]; then EMA_SUFFIX="_group"; fi
  LABEL="sage_$([ "$FILTER" = 1 ] && echo filter || echo flip)${EMA_SUFFIX}_ema${TUNIX_SAGE_EMA_BETA:-0.5}_${QUOTA_SLUG}_${TUNIX_SAGE_BUDGET:-fraction}_score${TUNIX_SAGE_SCORE_OBJECTIVE}_${RUN_TS}"
fi
METRICS_LOG_DIR="/tmp/content/tmp/tensorboard/${LABEL}"
CHECKPOINT_ROOT="/tmp/content/ckpts_${LABEL}"
RESULTS_DIR="${TUNIX_MY_RESULT_DIR:-${ROOT_DIR}/my_example/my result}"
RUN_LOG="${RESULTS_DIR}/${LABEL}__stdout.log"

# Respect any explicit overrides passed via "$@" so export reads the correct
# logdir/root (argparse uses the last occurrence).
ARGS=("$@")
i=0
while [ "${i}" -lt "${#ARGS[@]}" ]; do
  case "${ARGS[$i]}" in
    --metrics-log-dir)
      if [ "$((i + 1))" -ge "${#ARGS[@]}" ]; then
        echo "error: --metrics-log-dir requires a value" >&2
        exit 2
      fi
      METRICS_LOG_DIR="${ARGS[$((i + 1))]}"
      i="$((i + 2))"
      continue
      ;;
    --metrics-log-dir=*)
      METRICS_LOG_DIR="${ARGS[$i]#*=}"
      i="$((i + 1))"
      continue
      ;;
    --checkpoint-root)
      if [ "$((i + 1))" -ge "${#ARGS[@]}" ]; then
        echo "error: --checkpoint-root requires a value" >&2
        exit 2
      fi
      CHECKPOINT_ROOT="${ARGS[$((i + 1))]}"
      i="$((i + 2))"
      continue
      ;;
    --checkpoint-root=*)
      CHECKPOINT_ROOT="${ARGS[$i]#*=}"
      i="$((i + 1))"
      continue
      ;;
  esac
  i="$((i + 1))"
done

# Run from repo root so run_grpo_gemma.sh relative paths resolve.
cd "${ROOT_DIR}"

mkdir -p "${RESULTS_DIR}"

TUNIX_DTV_FLIP_MAX_FRACTION="$MAX_FLIP_FRACTION" \
TUNIX_DTV_FLIP_BATCH_FRACTION="$BATCH_FLIP_FRACTION" \
TUNIX_DTV_FLIP_FREQUENCY="$FREQUENCY" \
TUNIX_DTV_FLIP_RANDOM="$RANDOM_FLIP" \
TUNIX_DTV_FILTER="$FILTER" \
TUNIX_DBC_SELF_INF_FLIP="$((1 - FILTER))" \
TUNIX_DBC_SELF_INF_LOO="$LOO" \
TUNIX_DTV_FLIP_DECISIONS_PATH="${RESULTS_DIR}/${LABEL}__decisions.jsonl" \
./my_example/run_grpo_gemma.sh \
  "--use-dbc-self-inf-${SCOPE}" \
  --no-wandb \
  --metrics-log-dir "${METRICS_LOG_DIR}" \
  --checkpoint-root "${CHECKPOINT_ROOT}" \
  --train-micro-batch-size 4 \
  "$@" 2>&1 | tee "${RUN_LOG}"

python ./my_example/save_results_to_my_result.py \
  --tb-logdir "${METRICS_LOG_DIR}" \
  --label "${LABEL}" \
  --outdir "${RESULTS_DIR}" \
  --stdout-log "${RUN_LOG}" \
  || echo "[warn] failed to export results to my_example/my result"

python "./my_example/my result/plot_global_eval_rewards_sum.py" \
  --tag "global/eval/rewards/sum" \
  --outdir "${RESULTS_DIR}" \
  --min-points 1 \
  || echo "[warn] failed to update overlay plot in my_example/my result"
