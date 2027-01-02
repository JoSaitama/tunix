# DTV controlled verification

## Three Group GRPO panels for the Method section

Run `bash controlled_verification/run_method.sh --paper-group` from the repository root.
It writes three separate `Rank_group_paper_*.png` files and `DTV_Group_Paper_PNG.zip`
under `logs/plots/`. The run log, per-seed arrays and summary CSV are in
`logs/plots/dtv_data/` with the prefix `paper_group_`.

All three panels use within-prompt scoring, shaped rewards and initial success
probabilities of 20%, 40%, 60% and 80%. Geometry illustrates seed 647, chosen
by projected quadrant pattern among examples with one group selected for rank
reversal. Sweep and tradeoff use all 1,000 simulation seeds (30 through 1029),
including batches without filtering. Each seed uses 2,048 sampled batches with
binomial mixing over the number of groups selected. Gains are percentage points of
expected success probability. Sweep shows paired differences against Vanilla
and pointwise 95% Monte Carlo intervals. Tradeoff shows absolute one-step gains
at 20% reversal probability and error bars of ±1 SD across simulation seeds.
Use the caption to distinguish the selected illustration from these estimates.

## Group-scored Toy GRPO

Run `bash controlled_verification/run_method.sh --group-only` to generate nine standalone
PNGs in `logs/plots/DTV_Group_GRPO_PNG.zip`. See [GRPO_GROUP_GUIDE.md](GRPO_GROUP_GUIDE.md)
for the binary, shaped and heterogeneous controls, evaluation units and limitations.

## Batch-scored Toy GRPO for the Method section

Run `bash controlled_verification/run_method.sh --grpo-only` from the repo root.
The CPU runner writes `logs/plots/DTV_GRPO_PNG.zip` containing exactly three
standalone PNGs. The same files are available in `logs/plots/` for LaTeX.
Panel letters, titles and captions belong in the manuscript. Specify that
gains are measured in percentage points of expected success probability.

| File | Horizontal axis | Vertical axis |
| --- | --- | --- |
| `Rank_batch_p50_geometry.png` | Gradient-aligned component | Orthogonal component |
| `Rank_batch_p50_sweep.png` | Rank reversal probability (%) | Gain over Vanilla |
| `Rank_batch_p50_tradeoff.png` | Gradient variance | One-step gain |

Previous combined figures and other experiments are left in place. The CSV includes three
initial success probabilities. All plotted panels use 50% (p50).

**Suggested caption.** Toy GRPO with four groups of four rollouts sharing one
policy. We compute advantages within groups before scoring across the batch.
(a) One batch with one selected group, projected onto the true success gradient
and the orthogonal component of the Vanilla step. (b) Extra one-step success
gain over Vanilla as the probability of selecting each group for reward rank
reversal varies. Shading gives pointwise paired 95% confidence intervals.
(c) At 20% selection probability, success gain from the initial policy versus
gradient estimator variance. Dots represent 30 seed estimates and bars show
one standard deviation across seeds. Gains use percentage points (pp).

- In (a), arrows show signed logit steps along two unit vectors. The true
  gradient of expected binary success sets the horizontal direction and is
  used only for evaluation. The vertical coordinate is a signed projection.
  Scoring and evaluation use all four logits. Repeated arrows are marked
  with their multiplicity and zero vectors have no visible shaft.
- In (b), selecting a tied group may leave rewards unchanged. At each rate,
  subtract the Vanilla ordinate in (c) from a method's ordinate at that same
  rate to obtain its excess gain. Panel (c) displays only the 20% slice.
  Variance is the trace of the covariance across batch gradient estimates
  before scaling by the learning rate. Squared bias uses the true gradient.
- `logs/plots/dtv_data/grpo_utility.csv` compares success after the Vanilla step
  with success after zeroing one rollout's contribution. Other advantages
  and the denominator of 16 stay fixed. Negative differences identify rollouts
  whose inclusion lowers one-step success. Fractions condition on removed or
  kept status, pooling weighted counts across strata and seeds. The fixed-B
  column applies the full mask with denominator 16. These diagnostics describe
  one policy state and do not measure long-term rollout value.

## Earlier Gaussian and single-group Method figures

From the repository root run `bash controlled_verification/run_method.sh`.
This CPU command updates eight PNG files and DTV_Tradeoff_PNG.zip directly
in `logs/plots/`. The paths below are relative to `logs/plots/dtv_data/` unless
otherwise specified. Repeating the command replaces the same figure files.
Set CV_PROJECT_ROOT to the original project when using a temporary source export.
The optional `--clean-old-runs` flag checks old top-level controlled_verification_run.*
exports against commit f61077c after the new charts pass verification. It cleans
duplicate completed runs with matching summaries, preserves their logs, skips
modified source copies and leaves the tracked controlled_verification tree alone.
It tries CV_PYTHON, python3 and the project's .venv_jax081 first. If plotting
packages are missing it uses pip to install wheels into the reusable logs/.dtv-cache
directory. That fallback requires package access but does not need ensurepip.
To choose an existing environment set CV_PYTHON to its absolute Python path.

The command recalculates Gaussian (30 seeds) and exactly enumerates Toy GRPO
rank reversal at initial success probabilities 20%, 50% and 80%. These are
initial policies, not checkpoints. The full sweep has 21 rates from 0 to 50%.
The earlier reward-flip checks remain in unit tests only for this entry point.

- `summary.csv` lists all three methods at every rate. Gaussian gain is clean
  loss decrease. GRPO gain is the change in clean success in percentage points.
- `logs/plots/` contains Gaussian_method.png, Rank_p50_method.png,
  six standalone panels and DTV_Tradeoff_PNG.zip. The gap CSV stays in
  `dtv_data/geometry_audit/tradeoff/gaussian_gap.csv`. The middle
  panel compares gains with Vanilla. Gaussian shading is a paired pointwise 95%
  t interval. At 20%, the right panel shows seed means and +/- one seed SD.
  GRPO is exact. The left panels are single DTV examples (Gaussian seed 0 batch 0
  and the first filtered p50 group in enumeration order). Only p50 is plotted.
- `gaussian/seed_metrics.csv` and `toy_grpo/p*/exact.csv` contain raw measurements.
  The audit in `geometry_audit/audit.csv` includes fixed-denominator and matched-
  norm DTV controls. Per-sample contributions hold other samples and the original
  denominator fixed. The gap CSV evaluates the average update separately for
  each seed before subtracting the mean gain of its individual updates.
- `run.log` and `exit_code` record execution. Zero indicates success, including
  numeric cross-checks and archive verification.

## Legacy diagnostic figures

Run from the repository root with NumPy and Matplotlib. No model download or TPU is needed.

```sh
python3 -m controlled_verification.gaussian_preview
python3 -m controlled_verification.toy_grpo --success 20 50 80
python3 -m unittest controlled_verification.test_toy_grpo
```

The PNGs under `results/` use the diagnostic script's 5.9 by 5.2 inch panels at 300 dpi, axes height/width 0.90. Each experiment exports both individual panels and a tiled layout. The earlier wide Gaussian pilot stays separate.

Both pilots compare one update from a fixed state. Vanilla takes the full mean. DTV retains nonnegative inner products with the group mean. DTV-Loo excludes the sample itself from the reference. Random retains the same number as DTV within each group. All methods normalize by the retained count. Alignment averages cosine with the clean gradient over nonzero updates. Cancellation is one minus the norm of the sum divided by the sum of individual norms, conditional on nonzero total individual norm. Zero updates still count toward gain and estimator moments. Squared bias and variance refer to the clean gradient and the trace of the covariance, respectively.

## Gaussian

At zero initialization, the signed feature vector follows a 2D Gaussian with mean (2, 2) and standard deviation 2.5 per coordinate. Each of 30 seeds generates 10,000 samples in batches of 16. Symmetric noise flips their labels. The clean loss decrease uses 40-node Gauss-Hermite quadrature after one SGD step of size 0.1. Shading shows pointwise 95% t intervals over seeds. The geometry plot uses the first batch of seed 0 at 20% noise. Empty Loo sets yield zero updates. The seed table retains the earlier pilot's convention of conditioning cancellation on active updates (exact cancellation of nonzero continuous gradients has probability zero).

## Toy GRPO

Each draw consists of four ordered actions from a single context. Two actions are correct. The initial probability of success is split equally within each reward class. The top row enumerates independent binary reward flips and the bottom row mixes unchanged groups with stable within-group reward rank reversal. The latter uses the probability of selecting a group, so tied rewards can leave outcomes unchanged. Random subset selection is integrated exactly. No Monte Carlo confidence intervals apply.

Advantages use all four observed rewards, sample standard deviation plus 1e-4, and stay fixed after filtering. The score threshold includes zero. Loo falls back to the first maximal score if all cross terms are negative, matching 25% minimum retention for groups of four. The clean success change after one policy-gradient ascent step of size 0.1 is measured in percentage points. This toy omits KL, clipping and optimizer history. It does not estimate long-run training performance.

Each `exact.csv` also reports selection bias norm versus the noisy Vanilla mean, projection of the expected update onto the clean policy gradient, MSE, zero-update probability, fallback rate, and fraction of groups with effective feedback changes. Rate columns use fractions. Only the statistics plot scales squared bias by 1,000.

## Revise a figure without re-running the experiment

The default layout is `both`. Use `--layout single` for independent figures with
their own legend or `--layout combined` to regenerate just the multi-panel sheets.
The geometry panel uses the saved `geometry_data.npz` from the Gaussian run.
The other panels load their measurements from the CSV files. Initial success
percentages are encoded in the GRPO folder names and in exported filenames.

```sh
python3 -m controlled_verification.gaussian_preview --plot-only --layout single
python3 -m controlled_verification.toy_grpo --plot-only --layout single --success 20 50 80
python3 -m controlled_verification.pack_png
```

Packaging verifies PNG dimensions and DPI with Pillow and creates separate
single and combined ZIPs. Regenerate both layouts before packaging if you
change the data. Each single chart is rendered independently at 1770 by 1560.

## CPU runner

From the repo root, run `bash controlled_verification/run_cpu.sh` locally or
`bash controlled_verification/run_cpu.sh --ssh HOST` for a configured SSH
host with an existing `~/Project_8k/tunix` directory. The SSH form streams only
the named sources from the local working tree to a new timestamped
`controlled_verification/runs/` subdirectory. It leaves the checkout,
environment and active training jobs alone. The worker uses its existing
`.venv_jax081` or system Python if the plotting dependencies are available.
Otherwise it creates a run-local environment using python3-venv and pip.
That fallback requires package access. No TPU runtime or model is used.

The command prints the worker output directory and waits for completion.
Check `run.log`, `sources.sha256` and `exit_code` there if disconnected.
Exit code zero means tests, both experiments and PNG packaging succeeded.

## Optional batch reference comparison

Run `bash controlled_verification/run_method.sh --batch-study` to also create
`logs/plots/DTV_Batch_PNG.zip` with Gaussian and Rank_batch_p50 panels. The
original single-group plots and archive remain separate. Both use Vanilla
as the zero line for differences in one-step gain.

In batch_rank.py four independent four-rollout groups share a policy. Advantages
are computed separately within each group and held fixed. Compare batch-wide
scores over 16 rollouts with four within-group scores on the same samples.
Loo keeps at least 25% in each scoring population. Each of 30 seeds uses 2,048
batches per number of reversed groups, reusing actions across conditions.
Binomial weights mix these strata for each reversal probability. The sweep
shows paired pointwise 95% t intervals and the last panel shows one SD over
seed estimates. The projected example is seed 0, first batch conditional on
one selected group. The axes span the clean gradient and Vanilla update.
The two CSVs under dtv_data are batch_rank.csv (including group controls) and
single_rank_grid.csv (exact one-group baseline, initial success 1% through 99%).
