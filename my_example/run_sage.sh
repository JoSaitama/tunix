#!/usr/bin/env bash
set -euo pipefail
ROOT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
EDIT="${1:-flip}"
if [ "$#" -gt 0 ]; then shift; fi
case "$EDIT" in
  flip) METHOD=dtv ;;
  filter) METHOD=filter ;;
  *) echo 'usage: run_sage.sh [flip|filter] [existing GRPO flags...]' >&2; exit 2 ;;
esac
export TUNIX_SAGE=1
export TUNIX_SAGE_EMA_TYPE="${TUNIX_SAGE_EMA_TYPE-batch}"
case "$TUNIX_SAGE_EMA_TYPE" in
  batch|group) ;;
  *) echo 'TUNIX_SAGE_EMA_TYPE must be batch or group' >&2; exit 2 ;;
esac
export TUNIX_SAGE_EMA_BETA="${TUNIX_SAGE_EMA_BETA:-0.5}"
export TUNIX_DTV_FLIP_BATCH_FRACTION="${TUNIX_DTV_FLIP_BATCH_FRACTION:-0.1}"
export TUNIX_DTV_FLIP_FREQUENCY="${TUNIX_DTV_FLIP_FREQUENCY:-1}"
exec bash "$ROOT_DIR/my_example/run_dtv_flip.sh" "$METHOD" batch "$@"
