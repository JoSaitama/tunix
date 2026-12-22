# SAGE EMA on the legacy Gemma/GSM8K pipeline

SAGE changes the full-gradient batch reference used by the existing editing
experiment. It uses the existing GRPO loss, reward/rank-reversal implementation,
LoRA initialization, model loading, rollout, AdamW and evaluator. The method
name in decisions is `sage`, with `edit=flip` or `edit=filter`.

For each logical optimizer update, using the original valid completion gradients:

```text
g_i = grad_LoRA(existing policy loss_i + lambda_KL * existing KL_i)
raw_mean = sum(valid g_i) / number_of_valid_completions
m = beta_EMA * m + (1 - beta_EMA) * raw_mean
u = u + 1
reference = stop_gradient(m / (1 - beta_EMA**u))
score_i = dot(g_i, reference)
```

The default EMA coefficient is 0.5. It is separate from the unchanged GSM8K
KL coefficient of 0.08 and AdamW beta1/beta2. The reference includes the current
batch and all past batches through their original gradients. All trainable LoRA
coordinates participate. No LOO, cosine normalization or JVP is used.

EMA state and accumulation use FP32. For the beta=0 control, reference leaves are
cast to the corresponding gradient dtype for the old DTV multiplication and
inner-product reduction. Streaming and parallel reductions can still differ in
floating-point rounding. The local tests compare scores, masks, updates and Adam
states with explicit tolerances, including BF16. They do not certify bitwise
trajectory equality on the real Gemma model.

Three streaming gradient passes obtain the mean, scores and edited direction.
They retain parameter-sized accumulators and per-completion scalar diagnostics,
without an N-by-P gradient array. When no completion is edited and all rows are
valid, the update uses the original full-batch loss differentiation. The old loss
is called with fixed rollout tokens, advantages, reference/old log-probs and masks.

The existing quota and editing semantics apply:

- `TUNIX_DTV_FLIP_BATCH_FRACTION=0.1` uses nearest-even batch quota. Sixteen
  valid completions give two slots, a maximum of 12.5% per active batch.
- `TUNIX_SAGE_BUDGET=all-negative` selects every finite negative score.
- The optional legacy cumulative budget is available at the trainer level and
  through the existing DTV launcher with `TUNIX_SAGE=1`; the SAGE wrapper defaults
  to fixed batch quota. Unused integer slots expire.
- Negative scores are sorted increasingly, with original index as stable tie
  break. Candidate shortages reduce the edit count.
- Flip uses -1 for selected completions and divides by the original valid count.
  Filter uses 0 for selected completions and divides by the retained count, clipped
  to at least one. Both act on the full policy-plus-KL gradient.
- `TUNIX_DTV_FLIP_FREQUENCY=2` edits updates 1, 3, 5, etc. EMA advances on every
  logical update, including the ordinary updates between editing steps.
- Padding completions (all-zero completion mask) have weight zero and contribute
  neither to EMA nor to the denominator.

The upstream learner may deliver one accumulation micro-batch per call. SAGE
buffers these inputs until the complete logical batch is available, then uses
one reference, one budget and one AdamW update. EMA is independent of the number
of internal gradient chunks. The original logical update size is preserved.

Score-only nonfinite values remain unedited (+1) and are logged as null with
explicit indices. Nonfinite raw loss, raw mean, update gradient or EMA triggers
an error without advancing model, Adam or EMA. This differs from the original
DTV flip path, which aborts on any nonfinite score.

## Checkpoints and output

SAGE disables checkpoint loading and saving at trainer construction. Each run
starts from freshly loaded model/LoRA parameters, EMA zero and counter zero.
The legacy main entry evaluates the in-memory trained model for SAGE, avoiding
restoration from stale checkpoint paths. Final merged model export is also off
by default; `TUNIX_SAGE_SAVE_MODEL=1` explicitly enables it. EMA is held in memory
only, so interrupted SAGE jobs start again from the beginning.

The decisions JSONL records scores, weights, selected indices, valid rows,
coefficient, frequency, budget, actual edit count, EMA update count, raw-mean
gradient norm, EMA norm and reference norm on every update. Scores for inactive
editing steps are null. Whole gradient-vector snapshots are not written.
The diagnostics use the `sage_*` prefix. KL remains an unsigned auxiliary metric
for flip and a retained-completion mean for filter.

## Local verification

With the existing training dependencies installed:

```bash
JAX_PLATFORMS=cpu XLA_FLAGS=--xla_force_host_platform_device_count=4 \
  python -m unittest discover -s tests/rl -p sage_trainer_test.py
```

When the workstation lacks the full Trainer dependency graph:

```bash
TUNIX_SAGE_TEST_ISOLATED=1 JAX_PLATFORMS=cpu \
XLA_FLAGS=--xla_force_host_platform_device_count=4 \
  python -m unittest discover -s tests/rl -p sage_trainer_test.py
```

The isolated mode replaces the imported Trainer base and uses real CPU JAX,
Flax, autodiff, JIT and Optax. It also executes the production GRPO loss and KL
formula with a tiny forward model. It does not exercise full Gemma loading,
TPU compilation or the complete production training loop.

The nested-forward regression also preserves the production
`compute_per_token_logps` and its NNX JIT decorators with a tiny frozen backbone
and trainable LoRA. A separate nested-JIT case checks TFLOPs lowering, donated
optimizer buffers and three scheduled updates. The functional gradient wrapper
passes array leaves and reconstructs both trainable and frozen NNX state within
the active JAX trace. Capturing frozen live `Param` objects from an outer trace
caused the first-step `TraceContextError` in the initial SAGE release.

## Server commands for later execution

Run in the repository root using the original Python environment. The environment
variables below retain the original mismatch-20% reward setting and seed 21.
Each invocation creates a separate run. Set `EDIT=filter` to test filter.

```bash
EDIT=flip
stamp="$(TZ=Asia/Shanghai date +%Y%m%d_%H%M%S)"
run="$PWD/logs/sage_${EDIT}_ema0p5_batchcap0p1_freq1_seed21_mismatch20_$stamp"
mkdir -p "$run/results"
TUNIX_EXPERIMENT_SEED=21 TUNIX_REWARD_MODE=accuracy \
TUNIX_REWARD_RANK_NOISE_FRACTION=0.2 TUNIX_REWARD_RANK_NOISE_SEED=21 \
TUNIX_SAGE_EMA_BETA=0.5 TUNIX_DTV_FLIP_BATCH_FRACTION=0.1 \
TUNIX_DTV_FLIP_FREQUENCY=1 TUNIX_MY_RESULT_DIR="$run/results" \
TUNIX_SAGE_SMOKE_STEPS=2 \
bash my_example/run_sage.sh "$EDIT" \
  --skip-eval-before --skip-eval-after \
  --metrics-log-dir "$run/tensorboard" \
  --checkpoint-root "$run/checkpoints" >"$run/nohup.log" 2>&1
```

`TUNIX_SAGE_SMOKE_STEPS` truncates training input batches after computing the
original 691-step schedule and original data split. Use 32 for diagnostics.
Remove it and the two skip-eval flags for a complete run with the original
pre/post evaluator. Compare `TUNIX_SAGE_EMA_BETA=0` on the same fixed rollout
before drawing conclusions about training benefits.

The `--checkpoint-root` argument is accepted for compatibility but SAGE does
not create or restore training checkpoints there. Run directories contain logs,
metrics and decisions. Actual server execution is deferred to the user.
