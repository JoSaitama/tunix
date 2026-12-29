# SAGE EMA on the legacy Gemma/GSM8K pipeline

SAGE changes the scoring reference used by the existing editing experiment. It uses the existing GRPO loss, reward/rank-reversal implementation,
LoRA initialization, model loading, rollout, AdamW and evaluator. The method
name in decisions is `sage`, with `edit=flip` or `edit=filter`.

The default `TUNIX_SAGE_SCORE_OBJECTIVE=policy` reuses the policy-only loss
hook of GSM8K DTV for both the EMA and the individual scores. The normal loss
still uses the configured KL coefficient (0.08 for GSM8K). A selected Flip
reverses the entire policy-plus-KL contribution. Filter removes that entire
contribution. Set `TUNIX_SAGE_SCORE_OBJECTIVE=total` to reproduce the previous
SAGE scoring method, which includes KL in both the EMA and individual scores.
Keep these methods separate when comparing results. Labels include
`scorepolicy` or `scoretotal`, and decisions report `score_objective` and
`edit_application=full`.

When all four final rewards for a prompt are equal, all four advantages are
zero. With policy scoring each gradient and score is zero even with a nonzero
history. These valid completions stay in the denominator, keep weight +1 and
contribute the original KL gradient. No resampling occurs. An entirely tied
batch still advances EMA once with a zero input.

For the default `TUNIX_SAGE_EMA_TYPE=batch`, at each logical optimizer update, using the original valid completion gradients:

```text
g_i = grad_LoRA(existing policy loss_i)  # total mode includes lambda_KL * KL_i
raw_mean = sum(valid g_i) / number_of_valid_completions
m = beta_EMA * m + (1 - beta_EMA) * raw_mean
u = u + 1
reference = stop_gradient(m / (1 - beta_EMA**u))
score_i = dot(g_i, reference)
```

## Group-conditioned reference

Set `TUNIX_SAGE_EMA_TYPE=group` to change only the scoring reference. For
prompt p, let h be the mean scoring gradient of its valid consecutive completions,
including the one being scored. At step t (starting at 1) use

```text
r[t,p] = stop_gradient((beta * m[t-1] + (1-beta) * h[t,p]) / (1-beta**t))
```

Every group reads the same previous uncorrected moment. The global moment still
advances once per step from the unedited mean over all valid completions.
At beta 0.5 the first reference is entirely local, the second has 2/3 current
group weight, and the current group weight approaches 1/2. No prompt slot
carries history across batches. The trainer checks prompt IDs within groups.
The budget and negative-score ranking remain global. With 16 valid rows, 0.2
and frequency 2 allow up to four flips on odd steps and zero on even steps.

`sage_group_reference_norms` holds one norm per prompt (null for empty groups).
`sage_reference_norm` always tracks the global bias-corrected EMA. The audit
omits the score-derived batch cosine in group mode because references differ.

On one v5p worker, from the repo root with the original .venv_jax081:

```bash
TUNIX_SAGE_EMA_TYPE=group bash my_example/run_sage_mismatch20_queue.sh
```

This starts the Mismatch-20% Flip queue for seeds 5, 0, 13, 21, 42. Omit the
variable for batch EMA. Both use beta 0.5, fraction 0.2 and frequency 2.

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
one global history, one budget and one AdamW update. EMA is independent of the number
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
coefficient, frequency, budget, actual edit count, EMA update count, raw scoring
gradient norm, EMA norm and reference norm on every update. Scores for inactive
editing steps are null. Whole gradient-vector snapshots are not written.
The diagnostics use the `sage_*` prefix. KL remains an unsigned auxiliary metric
for flip. The policy-scoring path reports the original GRPO batch KL when the
update uses vanilla batch differentiation. The signed path reports the mean
of per-completion KL over retained completions.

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

## Read-only investigation of completed runs

The standalone audit command reads existing artifacts without loading Gemma or
using TPU devices. It accepts multiple run directories and writes one report.
It uses the standard library for decisions and exported results; TensorBoard
events are read when the existing environment has the `tensorboard` package.

```bash
.venv_jax081/bin/python my_example/rebuttal/inspect_sage_run.py \
  --run logs/REPLACE_WITH_COMPLETED_SEED21_RUN \
  --run logs/REPLACE_WITH_COMPLETED_SEED42_RUN \
  --output /tmp/sage_completed_runs_audit.json
```

For each decisions file, inspect `observed_updates`, `configuration`,
`invariant_violation_count`, `actual_edit_fraction`, the raw/reference norm peaks
and `most_opposed_batches`. The checks cover EMA counter progression, editing
frequency, nearest-even quota, finite-negative ranking, weights and cumulative
counts. The mean-gradient/reference cosine is reconstructed from the sum of
valid sample scores and their logged norms. This requires finite scores and
nonzero norms. It does not reconstruct the individual gradient vectors.

Correlate those steps with the exact TensorBoard `actor/train/kl`,
`actor/train/loss`, `actor/train/sage_raw_loss`, completion lengths and validation
rewards. The progress display shows aggregated metrics and cannot identify an
isolated step's KL spike. Keep `nohup.log`, `git_commit`, `exit_code`, `results/`
JSONL/CSV/JSON and the TensorBoard event files. Model weights, checkpoints, the
virtual environment and `.env` credentials are unnecessary for this report.

The additional eight-update explicit-gradient oracle compares flip and filter
at frequencies 1 and 2, including a temporary KL-gradient spike. It checks raw
EMA, scores, selected weights, parameters and Adam state against independently
formed per-sample gradients. It passes on the local tiny CPU model. This does
not verify numerical equivalence on a real Gemma rollout.

Two implementation differences remain relevant when interpreting an EMA versus
legacy DTV comparison. Beta zero uses the legacy gradient dtype for score
multiplication/reduction, whereas positive beta uses FP32 scores. Streaming
singleton differentiation and FP32 accumulation also differ from the legacy
vectorized path. On a fixed Gemma rollout, compare the sample gradients, scores,
selected indices and optimizer update before claiming that EMA is the only
effective difference. No production training behavior was changed by this audit.

The EMA can disagree with the current mean. In total mode a large KL
gradient can enter the reference before clipping. With policy scoring, flipping
a negative score improves the policy component's projection onto the chosen
batch reference. The flipped KL component can change the total projection.
Neither score certifies improvement in held-out accuracy.

## Single-chip policy scoring sweep on one four-chip v5p worker

Run `bash my_example/run_sage_policy_parallel.sh all` from the repository
root on an idle worker. The launcher starts a background supervisor with
seed 5, Mismatch-20%, batch quota 0.2, frequency 2, policy scoring and full
Flip. Each job has its own chip, port, mesh (1,1) and timestamped logs.

| Wave | Chip 0 | Chip 1 | Chip 2 | Chip 3 |
| --- | --- | --- | --- | --- |
| priority | Batch β=0 | Group β=0 | Batch β=0.5 | Group β=0.5 |
| extra | idle | idle | Batch β=0.2 | Group β=0.2 |

Use `priority` or `extra` instead of `all` to run just that wave. The
second wave in `all` starts only if all four priority jobs pass the checks.
The printed directory contains parallel.log, exit_code and a .run path per
experiment. A successful RESULT line includes pre/post accuracy and the actual
flip fraction across the full training run. Inspect each run's nohup.log on
failure. A single seed is exploratory.
