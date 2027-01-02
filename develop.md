# Development Log

This file tracks engineering changes made in this repository.

## Update Policy

- Every code/doc/script change must append or update an entry in this file.
- Each entry should include: date, scope, changed files, validation, and known risks.
- If a task has no code changes, note that explicitly.

---
## 2026-07-31 - Attach server AIME branches to Mac-published remote refs

### Scope

- Defined the server-side remote/upstream setup after the Mac successfully
  published both AIME branches.
- No Python or shell code was changed（无代码改动）.

### Plan

- Use public HTTPS for server fetch/pull and retain the JoSaitama SSH alias for
  push.
- Fetch remote refs, verify local and remote commit equality, attach both local
  branches to their matching upstreams, and continue only on
  `for_GRPO_vLLM`.

---
## 2026-07-31 - Confirm Mac AIME bundle import is ready to publish

### Scope

- Confirmed both imported local AIME branches point to archive commit
  `3a2396b4`, the Mac remote targets `JoSaitama/tunix`, and SSH authenticates as
  `JoSaitama`.
- No Python or shell code was changed（无代码改动）.

### Next action

- Push `for_GRPO_vLLM_0731` first, then `for_GRPO_vLLM`; verify both remote
  refs and continue development only on `for_GRPO_vLLM`.

---
## 2026-07-31 - Switch AIME branch publication to Git bundle via Mac

### Scope

- Confirmed the server-to-GitHub SSH upload also times out over port 443.
- No Python or shell code was changed（无代码改动）.

### Decision

- Stop retrying server-side pushes.
- Create one Git bundle containing `for_GRPO_vLLM_0731` and
  `for_GRPO_vLLM`, verify and checksum it, transfer it to the Mac, fetch both
  refs into the existing AIME clone, and push them from the Mac.
- After publication, the server repository can fetch the same remote refs and
  attach its existing local branches as upstreams because both sides point to
  archive commit `3a2396b`.

---
## 2026-07-31 - Escalate interrupted AIME branch push strategy

### Scope

- Confirmed from the supplied GitHub branch screenshot and `git ls-remote`
  output that neither AIME branch exists remotely.
- No Python or shell code was changed（无代码改动）.

### Finding

- The local branches and archive commit are intact; SSH disconnects after
  compression before the remote refs are created.
- Retry once using low Git pack concurrency and GitHub SSH over port 443 with
  keepalives.
- If that still fails, create a Git bundle containing both AIME branches,
  transfer it to the Mac, fetch the bundle into the existing AIME clone, and
  push from the Mac network.
- Existing remote `for_GRPO` remains the GSM8K branch and must not be
  overwritten.

---
## 2026-07-31 - Diagnose missing remote AIME development branch

### Scope

- Diagnosed the Mac `invalid reference: for_GRPO_vLLM` error and the preceding
  server-side interrupted SSH push.
- No Python or shell code was changed（无代码改动）.

### Finding

- The Mac clone succeeded, but the development branch was not available from
  GitHub because the server push disconnected before the remote ref was
  updated.
- Verify remote refs with `git ls-remote`, push the immutable baseline branch
  first, then push the development branch. Afterward fetch and create the
  tracking branch in the AIME clone.
- Keep the existing sibling project layout (`DTV_GRPO/tunix` for GSM8K and
  `DTV_GRPO_AIME/tunix` for AIME); renaming an active Codex/IDE workspace is
  unnecessary and can invalidate saved paths.

---
## 2026-07-31 - Create AIME Agentic development handoff

### Scope

- Added `AIME_GRPO_VLLM_HANDOFF.md` to transfer the finalized repository,
  method, execution, naming, storage, and validation decisions into a new Codex
  project rooted at the Agentic AIME clone.
- No Python or shell code was changed（无代码改动）.

### Validation

- Documentation-only handoff; no training or tests were run.

---
## 2026-07-31 - Diagnose GitHub HTTPS authentication and recommend SSH

### Scope

- Diagnosed the personal branch push failure against
  `https://github.com/JoSaitama/tunix.git`.
- No Python or shell code was changed（无代码改动）.

### Finding

- GitHub no longer accepts account passwords for HTTPS Git operations.
- Configure a dedicated ED25519 SSH authentication key for the user's Linux
  account, add only its public key to the JoSaitama GitHub account, use a
  host alias in `~/.ssh/config`, switch `origin` to the SSH URL, test the
  identity, and retry the existing push.
- The failed push did not alter the local commit or branch.

---
## 2026-07-31 - Diagnose AIME snapshot commit failure

### Scope

- Reviewed the supplied terminal transcript for the personal
  `for_GRPO_vLLM_0731` snapshot workflow.
- No Python or shell code was changed（无代码改动）.

### Finding

- The source copy and staging succeeded: 29 files are staged with 2973
  insertions and 88 deletions.
- Missing `rg` affected only an optional path-safety check and did not alter the
  index.
- The commit failed solely because the personal repository has no configured
  Git author name/email. Configure repository-local identity, rerun the safety
  check with `grep -E`, then commit; no restaging is necessary.

---
## 2026-07-31 - Plan personal AIME Agentic baseline branch and shared data access

### Scope

- Defined a non-destructive copy workflow from the LHF-owned Ziao AIME
  worktree into the user's existing personal Tunix repository.
- No Python or shell code was changed（无代码改动）.

### Branch plan

- Create `for_GRPO_vLLM_0731` in the user's existing repository as an immutable
  snapshot branch based on Google Tunix commit
  `0fac961beb0db9e60e87707d50e26a9c0d52a046` plus Ziao's tracked and untracked
  source changes.
- Keep existing GSM8K branches separate; do not merge their histories into the
  snapshot branch.
- Create a later development branch from `for_GRPO_vLLM_0731` for Agentic AIME
  Policy-DTV/LOO and fixed-filter integration.

### Data/model access

- Reuse LHF-owned model and dataset files read-only only when every parent
  directory grants traverse access and the files grant read access to the
  user's account.
- The same absolute paths and permissions must exist on every TPU worker.
- Use a separate user-owned virtual environment and user-owned run,
  checkpoint, TensorBoard, cache, and temporary directories; do not write into
  LHF experiment roots.
- Prefer group or ACL-based read-only sharing over world-writable permissions
  or duplicating large model/data files.

### Risks

- Copying only a Git commit would omit Ziao's working-tree changes. Copy the
  reviewed source tree or preserve both the tracked patch and explicit
  untracked source files.
- Exclude `.git`, `.venv`, credentials, models, data, checkpoints, caches, and
  logs from the source copy and Git commit.

---
## 2026-07-31 - Recommend preserving Ziao AIME worktree as a separate lineage

### Scope

- Assessed how to preserve and transfer the detached Ziao/LHF AIME working tree
  based on public `google/tunix` commit
  `0fac961beb0db9e60e87707d50e26a9c0d52a046`.
- No Python or shell code was changed（无代码改动）.

### Recommendation

- Do not push the experimental snapshot to the Google `origin` and do not force
  merge it into the existing GSM8K repository.
- After obtaining permission from the owner of the LHF account/worktree,
  create a local archival branch from the detached HEAD, explicitly stage the
  relevant tracked and untracked source files while excluding `.venv`, secrets,
  data, logs, and checkpoints, and commit the exact experiment snapshot.
- Prefer transferring the committed branch with `git bundle` to the user's own
  account, then push it to a private fork or personal repository under a
  separate AIME lineage.
- Port selected Policy-DTV/LOO/fixed-filter commits or semantics into that AIME
  lineage; do not merge two heavily diverged experiment stacks wholesale.

### Risks

- The commit hash alone does not include the experiment modifications.
- Staging all untracked files can accidentally include `.venv`, credentials,
  model artifacts, data, or logs; stage explicit paths and review the staged
  diff and file sizes before committing or publishing.
- Old AIME results remain tied to the archived Agentic/distributed-vLLM
  snapshot and should retain that provenance in run metadata.

---
## 2026-07-31 - Compare Ziao Agentic AIME snapshot with local training path

### Scope

- Compared the supplied remote snapshots of `agentic_grpo_learner.py`,
  `grpo_learner.py`, `rl_cluster.py`, `self_inf_trainer.py`, and
  `run_deepscaler_disagg_v5p16_1epoch.sh` against the current local repository.
- No Python or shell code was changed（无代码改动）.

### Findings

- Ziao's experiment is an Agentic GRPO, distributed-vLLM, dual-worker training
  regime, not the same execution path as local `my_example_qwen_aime`.
- The remote base launcher uses batch size 128, eight generations per prompt,
  response/generation length 8192, prompt length 2048 before wrapper overrides,
  token-mean aggregation, beta 0 by default, and a 4x1 actor plus 4x1 rollout
  disaggregated mesh. The officialish self-inf wrapper overrides prompt length
  to 1024, beta to 0.001, and aggregation to
  sequence-mean-token-mean.
- The remote self-influence trainer scores and updates with the same full loss;
  it has no separate policy-score loss and no LOO implementation.
- The remote Agentic learner defaults `degenerate_group_masking=True`, skipping
  complete all-zero-advantage groups before the actor trainer. This materially
  differs from local ordinary GRPO behavior and must be held constant across
  baseline and all AIME methods if old results are reused.
- The remote `rl_cluster.py` and unprovided `vllm_rollout.py` contain substantial
  multi-host/disaggregated-vLLM work. Local `my_example_qwen_aime` cannot
  reproduce that regime through a small method-only change.
- Recommended direction: preserve Ziao's exact working-tree snapshot as the
  AIME execution base, then port the already established Policy-DTV,
  Policy-DTV-LOO, Random, and Reward trainer semantics into the Agentic wiring.
  Do not port the entire AIME experiment onto the lightweight local example
  path if comparability with old results is required.

### Version-control risk

- The remote run was made from detached commit
  `0fac961beb0db9e60e87707d50e26a9c0d52a046` plus 1196 inserted/88 deleted
  tracked changes and multiple untracked production files.
- The commit hash alone cannot reproduce the experiment. The remote origin,
  full tracked diff, untracked files, dependency lock/environment, and effective
  run config must be archived before further runs or cleanup.

### Decision required

- Reuse old AIME baseline only if the final suite keeps Agentic GRPO,
  degenerate-group masking, vLLM/disaggregated mesh, generations, length,
  batching, beta, and loss aggregation identical.
- If the paper requires ordinary-GRPO semantics without degenerate-group
  skipping, disable it for every method and rerun the baseline; old baseline
  results then become historical rather than matched controls.

---
## 2026-07-31 - Compare Ziao Agentic AIME snapshot with local implementations

### Scope

- Read-only comparison of the supplied remote snapshot files:
  `agentic_grpo_learner.py`, `grpo_learner.py`, `rl_cluster.py`,
  `self_inf_trainer.py`, and `run_deepscaler_disagg_v5p16_1epoch.sh`.
- Compared them with local `tunix/rl` and `my_example_qwen_aime` paths.
- No Python or shell code was changed（无代码改动）.

### Major semantic differences

- Ziao's run uses distributed Agentic GRPO with vLLM, asynchronous grouped
  trajectories, batch size 128, 8 completions per prompt, prompt length 1024
  after the officialish wrapper override, response length 8192, and disjoint
  actor and rollout meshes across the v5p-16 workers.
- The remote Agentic learner returns one combined `TrainExample` for the whole
  completion group and applies `degenerate_group_masking=True` by default:
  all-zero-advantage groups have their completion mask cleared for baseline and
  self-influence alike.
- Local `my_example_qwen_aime` uses ordinary synchronous GRPO, vanilla rollout,
  much smaller batches and generation groups, and does not reproduce the
  Agentic degenerate-group behavior.
- The supplied remote SelfInf trainer scores the same full loss used for the
  update. It has neither the local optional policy-only score loss nor LOO/fixed
  filter support.
- The local shared stack contains Policy-DTV, Policy-DTV-LOO, and fixed
  random/reward trainers, but its current experimental Agentic learner and
  cluster differ substantially from the remote multihost snapshot; direct file
  replacement in either direction is unsafe.

### Recommendation

- Use Ziao's Agentic DeepScaleR/AIME pipeline as the behavioral baseline for
  reproducing prior AIME runs, then forward-port only the established
  Policy-DTV, Policy-DTV-LOO, and fixed-filter capabilities with explicit
  compatibility work.
- Do not use `my_example_qwen_aime` as the primary formal AIME experiment path;
  it can remain a lightweight diagnostic/smoke path.
- Preserve Agentic baseline semantics, including degenerate-group masking,
  identically across baseline and all curation methods. This is a base learner
  behavior, not an AIME-specific DTV rule.

### Validation

- Static diffs and targeted source inspection only; no import, compilation,
  distributed startup, or training validation.

### Known risks / TODO

- The remote base `agentic_rl_learner.py`, CLI entrypoints/config schema,
  data recipe, distributed vLLM implementation, and exact git revision are
  still needed before implementation.
- Group integrity must be verified after any batching/gradient-accumulation
  changes; Policy-DTV/LOO must receive complete contiguous 8-completion groups.

---
## 2026-07-31 - Define remote AIME equivalence and storage audit

### Scope

- Defined the minimum remote files and runtime evidence required to compare
  `examples/deepscaler` experiments with local `my_example_qwen_aime`.
- Estimated checkpoint/log storage bounds for planning the finalized AIME
  method suite.
- No Python or shell code was changed（无代码改动）.

### Decision boundary

- Do not assume the two AIME entrypoints are equivalent merely because both
  eventually use shared `tunix/rl` modules.
- Confirm the remote entrypoint/config chain, reward and advantage code,
  prompt-group layout, trainer dispatch, Policy-DTV/LOO score-loss wiring,
  fixed-filter implementation, seed behavior, and checkpoint item structure.
- If these resolve to the established shared implementations with identical
  semantics, reuse the finalized design. Otherwise discuss and reconcile the
  remote branch before launching expensive AIME runs.

### Run naming

- Use normalized names of the form
  `grpo_<dataset>_<method>_seed<seed>_mismatch<ratio>_<timestamp>`.
- For clean AIME runs, use a clean marker/directory rather than implying
  mismatch, for example
  `runs/saved_clean/grpo_aime_dtv_selfinf_group_policy_seed5_clean_<timestamp>`.

### Storage assessment

- Exact storage cannot be inferred until checking the remote checkpoint item
  tree. A 1.5B BF16 actor is roughly 3 GB for weights alone; a full Adam
  checkpoint can plausibly be roughly 12--25 GB after optimizer state,
  padding/sharding, and checkpoint overhead. LoRA-only checkpoints can be much
  smaller.
- TensorBoard and ordinary stdout logs are normally small relative to
  checkpoints when trajectory logging is disabled.
- Obtain `du` totals for one completed run, checkpoint subitems, TensorBoard,
  stdout, and all saved runs before choosing a retention/deletion policy.

### Known risk / TODO

- `max_to_keep=1` limits managed steps but may not remove final exports,
  interrupted temporary checkpoints, merged model exports, or duplicate run
  roots.
- Never delete runs until method, seed, effective config, final metrics, and
  checkpoint recoverability have been inventoried with Ziao.

---
## 2026-07-31 - Reassess officialish AIME self-inf wrapper and final method plan

### Scope

- Reviewed the newly supplied
  `run_deepscaler_disagg_v5p16_selfinf_group_officialish_8k.sh` wrapper.
- Reconciled its threshold and beta behavior with the finalized AIME plan:
  baseline, Group Policy-DTV, Group Policy-DTV-LOO, Random 5%/10%, and Reward
  5%/10%, with clean data first and mismatch only where a meaningful reward
  corruption experiment exists.
- No Python or shell code was changed（无代码改动）.

### Findings

- The wrapper delegates to `run_deepscaler_disagg_v5p16_1epoch.sh`; it injects
  local model-cache paths, prompt length 1024, beta 0.001, sequence/token loss
  aggregation, and `dynamic_batch_curation_variant=self_inf_group`.
- Its internal self-influence threshold default is `0.0`, but queue-level
  overrides appended after the wrapper can replace it with `-0.05` or `0.05`.
- `officialish_8k` is a historical label; this wrapper explicitly sets prompt
  length 1024 and does not itself set response length to 8192.
- Existing threshold-sweep results remain valid as early Group Self-Influence
  results, but are not direct results for the finalized Group Policy-DTV or
  Group Policy-DTV-LOO methods.
- The finalized AIME plan can reuse shared trainer mathematics; the main work
  is AIME-side launch/config dispatch and experiment logging. Core DTV/LOO,
  fixed-filter, and GRPO loss code need not be reimplemented.
- `beta=0.001` is the KL strength in both baseline and self-influence runs.
  Earlier summaries omitted it for DTV because the DTV score uses the
  policy-only (`beta=0`) auxiliary loss, while the actual retained-sample
  optimizer update still uses the configured full Policy+KL loss.

### Known risk / TODO

- Verify effective Hydra override precedence in logs when queue commands append
  a threshold after this wrapper's default.
- Do not mix old total/self-influence threshold results with the finalized
  policy-score DTV/LOO results in one method label.

---
## 2026-07-31 - Analyze DeepScaleR/AIME short sweep queue

### Scope

- Read-only analysis of `short_sweep_queue_20260707.md` and the supplied
  `run_official_like_dual_worker.sh` attachment.
- No Python or shell code was changed（无代码改动）.

### Findings

- Round 1 runs Group Self-Influence/DTV with thresholds `-0.05`, `0.0`, and
  `0.05`, each for `num_batches=64`, using v5p-16, vLLM, and disaggregated
  actor/reference/rollout workers.
- The matched control is a non-self-influence DeepScaleR run with
  `max_prompt_length=1024`, `beta=0.001`, and
  `sequence-mean-token-mean` aggregation.
- Round 2 holds the selected Round-1 threshold and sweeps KL strength
  `beta=0.0003/0.001/0.003`.
- Round 3 optionally holds the selected method/configuration and sweeps maximum
  response length `4096/8192`.
- The supplied runner discovers two TPU worker IPs, launches the same command
  on local and remote workers, enables JAX distributed initialization, and
  defaults to DeepScaleR train plus AIME eval paths. The referenced remote
  training scripts were not present locally, so their un-overridden defaults
  (batch size, generations, optimizer, exact max steps, and seed) remain
  unconfirmed.

### Known risk / TODO

- `RUN_NAME` paths are constructed by the runner under `/tmp/${RUN_NAME}`, while
  the queue also passes explicit TensorBoard/checkpoint paths. Effective
  precedence depends on the downstream Hydra/config parser; verify from logs.
- `num_batches=64` is explicit, but whether it maps exactly to 64 optimizer
  steps depends on the remote training script.

---

## 2026-07-31 - Store suite control files in a dedicated directory

### Scope

- Updated future suite runs to create:
  `logs/grpo_<dataset>_seed_<seeds>_<mode>_<timestamp>/`.
- Moved the suite's logical output paths inside that directory:
  - `nohup.log`
  - `status.tsv`
  - `pid`
  - `exit_code`
- Per-training structured log directories and model directories are unchanged.
- This local change does not affect the suite already running on the server.

### Modified files

- `my_example/run_reward_rank_noise_suite.sh`
- `develop.md`

---

## 2026-07-31 - Plan suite-control log directory cleanup

### Scope

- Agreed to place suite-level `nohup.log`, `status.tsv`, `pid`, and
  `exit_code` inside a dedicated
  `logs/grpo_<dataset>_seed_<seeds>_<mode>_<timestamp>/` directory.
- Deferred script modification until the currently running suite finishes to
  avoid changing a shell script while it is executing.
- No training code or active experiment output was changed（无代码改动）.

---

## 2026-07-31 - Clarify Bash syntax-check command

### Scope

- Clarified that `bash -n` parses shell scripts for syntax errors without
  executing training commands.
- No repository code, script, configuration, or experiment artifact was
  changed（无代码改动）.

---

## 2026-07-31 - Remove duplicate flat per-training logs

### Scope

- Removed the suite-created `logs/<stem>.log` duplicate for individual
  training runs.
- Each run now keeps console output only at `logs/<stem>/nohup.log`.
- The single top-level suite/nohup log remains:
  `logs/grpo_<dataset>_seed_<seeds>_<mode>_<timestamp>.log`.
- Suite status rows now point to each structured run directory's `nohup.log`.
- No training, filtering, or model-output logic changed.

### Modified files

- `my_example/run_reward_rank_noise_suite.sh`
- `develop.md`

### Expected layout

- `runs/<stem>/`
- `logs/<stem>/`
- `logs/grpo_<dataset>_seed_<seeds>_<mode>_<timestamp>.log`

---

## 2026-07-31 - Clarify structured versus flat per-run logs

### Scope

- Clarified that `logs/<stem>/` is a structured run directory containing
  TensorBoard, exported results, PID/exit status, and its own `nohup.log`,
  whereas `logs/<stem>.log` is a suite-created flat copy of console output.
- Identified the flat per-run `.log` as redundant because
  `logs/<stem>/nohup.log` already records the same training stream.
- No repository code, script, configuration, or experiment artifact was
  changed（无代码改动）.

---

## 2026-07-31 - Restore full DTV method slugs in future output names

### Scope

- Updated future model directories, structured log directories, and suite
  per-training logs to use full method slugs.
- Naming rules:
  - Baseline: `baseline`
  - Random/Reward: unchanged (`random_group`, `reward_batch`, etc.)
  - DTV family: `dtv_selfinf_<method>`
  - L2 outlier: `dtv_outlier_l2`
- Historical outputs remain untouched.

### Modified files

- `my_example/run_seeded_full.sh`
- `my_example/run_reward_rank_noise_suite.sh`
- `develop.md`

### Validation

- `bash -n` on both modified launch scripts: passed.
- `git diff --check`: passed.
- Static inspection confirmed that `RUN_NAME` and suite `METHOD_STEM` use the
  same method-slug mapping.

### Known risks / follow-up

- Historical renaming should be run in dry-run mode and backed up before
  applying.

---

## 2026-07-31 - Unify future model and log directory naming

### Scope

- Updated future seeded runs so model directories under `runs/` and structured
  run directories under `logs/` use the same naming convention as the suite's
  per-training top-level log.
- Historical output directories are intentionally untouched.
- The suite now passes its dataset label and per-run timestamp into
  `run_seeded_full.sh`, giving all three artifacts the same stem:
  - `runs/<stem>/`
  - `logs/<stem>/`
  - `logs/<stem>.log`

### Naming

- Clean:
  `grpo_<dataset>_<method>[_filter0pXX]_seed<seed>_clean_<timestamp>`
- Mismatch:
  `grpo_<dataset>_<method>[_filter0pXX]_seed<seed>_mismatch0pX_<timestamp>`
- Filter suffixes remain exclusive to Random/Reward methods.

### Modified files

- `my_example/run_seeded_full.sh`
- `my_example/run_reward_rank_noise_suite.sh`
- `develop.md`

### Validation

- `bash -n` on both modified scripts: passed.
- `git diff --check`: passed.
- Static inspection confirmed suite propagation of `TUNIX_DATASET_NAME` and
  `TUNIX_RUN_TIMESTAMP`.

### Known risks / follow-up

- Existing historical directories retain their old names until explicitly
  migrated after backup.
- `--dataset` remains a naming label until a different dataset loader is wired
  into the training pipeline.

---

## 2026-07-31 - Plan migration to unified run/log directory names

### Scope

- Confirmed that the new suite-level and per-run top-level `.log` names follow
  the `grpo_<dataset>_...` convention, while `runs/` model directories and
  structured `logs/<run>/` directories still use the legacy
  `gsm8k_<method>_..._full_<timestamp>` convention from `run_seeded_full.sh`.
- Defined a dry-run-first migration mapping for completed historical
  directories, including clean/mismatch, implicit Seed 0, and Random/Reward
  ratio suffixes.
- No repository code, script, configuration, or experiment artifact was
  changed（无代码改动）.

---

## 2026-07-31 - Add multi-seed/multi-method GRPO suite launcher

### Scope

- Extended `my_example/run_reward_rank_noise_suite.sh` with:
  - `--seeds SEED [SEED ...]`
  - `--methods METHOD [METHOD ...]`
  - `--mismatch FRACTION`
  - `--filter RATIO`
  - `--dataset NAME`
- Preserved the legacy positional `SEED [NOISE_FRACTION] [FILTER_RATIO]`
  interface.
- Added sequential seed-by-method execution and an explicit total-run summary.
- Added one top-level suite/nohup log and one top-level log per training run.
- Existing run directories and their internal `nohup.log` files remain
  unchanged.

### Naming

- Suite log:
  `logs/grpo_<dataset>_seed_<seeds>_<clean|mismatchX>_<timestamp>.log`
- Per-run log:
  `logs/grpo_<dataset>_<method>[_filter0pXX]_seed<seed>_<mode>_<timestamp>.log`
- Filter suffixes and status filter ratios apply only to Random/Reward methods;
  other methods record `n/a`.

### Modified files

- `my_example/run_reward_rank_noise_suite.sh`
- `develop.md`

### Validation

- `bash -n my_example/run_reward_rank_noise_suite.sh`: passed.
- `--help`: passed.
- Invalid ratio `0.095`: rejected with exit code 2.
- Unknown method: rejected with exit code 2 and valid-method list.
- `git diff --check`: passed.

### Known risks / follow-up

- `--dataset` currently controls experiment naming only; the present training
  pipeline still runs GSM8K until another dataset is wired into the GRPO data
  configuration.
- TPU execution remains sequential; runtime smoke testing is required on the
  server environment.

---

## 2026-07-31 - Plan multi-seed/method suite CLI

### Scope

- Confirmed the current reward-rank-noise suite accepts one seed per invocation
  and uses a shell-edited method list.
- Proposed a backward-compatible CLI supporting explicit seed and method lists,
  mismatch fraction, and Random/Reward filter ratio.
- Confirmed `TUNIX_FILTER_RATIO` is consumed only by Random/Reward launch paths;
  Baseline, DTV/LOO, and L2 behavior is unchanged.
- No repository code, script, configuration, or experiment artifact was
  changed（无代码改动）.

---
## 2026-07-29 - Preserve one DTV definition across reward regimes

### Scope

- Clarified the paper-level method boundary for binary AIME rewards versus the
  existing GRPO/PPO experiments.
- No Python, shell, configuration, or experiment code was changed（无代码改动）.

### Decision

- Do not add AIME-specific zero-variance-group skipping or KL removal to the
  main Policy-DTV/Policy-DTV-LOO methods.
- Keep the established definition across all datasets: use KL-free policy
  gradients for DTV attribution, keep score-zero samples, and apply the
  resulting mask to the full Policy+KL update.
- Treat frequent `[0, 0]`/`[1, 1]` groups as a property and limitation of the
  sparse binary AIME reward regime, not as grounds to redefine DTV for one
  experiment.
- If zero-variance gating is ever tested, label it as a separate exploratory
  ablation; do not merge it into the primary cross-dataset method comparison.

### Validation

- Conceptual consistency review only; no training or runtime validation.

### Known risk / TODO

- Report the zero-variance and mixed-reward group rates for AIME so readers can
  interpret how often Policy-DTV has nonzero attribution signal without
  changing the method.

---
## 2026-07-29 - Clarify binary rewards versus Policy-DTV gradients

### Scope

- Clarified that DTV operates in gradient space, while GRPO rewards affect the
  gradients indirectly through group-relative advantages and the policy loss.
- No Python, shell, configuration, or experiment code was changed（无代码改动）.

### Finding

- For an all-equal reward group such as `[0, 0]` or `[1, 1]`, current GRPO
  normalization produces zero advantages for every completion.
- Policy-DTV and Policy-DTV-LOO explicitly score with `beta=0`, so their
  KL-free policy gradients are zero for that group. The issue is therefore
  degenerate/no policy-attribution signal, not that DTV directly reads rewards.
- The full update loss may still contain a KL gradient when configured
  `beta != 0`, but that KL gradient is excluded from Policy-DTV scoring.
- Mixed groups such as `[0, 1]` produce nonzero opposite-signed advantages and
  usable policy-gradient geometry.

### Validation

- Read-only inspection of `tunix/rl/grpo/grpo_learner.py`,
  `tunix/rl/self_inf_policy_trainer.py`,
  `tunix/rl/self_inf_loo_policy_trainer.py`, and
  `tunix/rl/self_inf_trainer.py`.
- No runtime validation was performed.

### Known risk / TODO

- Before applying Policy-DTV methods to binary AIME rewards, measure the
  fraction of prompt groups with zero reward variance; this is the relevant
  signal-availability diagnostic.

---
## 2026-07-29 - Assess AIME method reuse, seeds, mismatch, and TPU runtime

### Scope

- Performed a read-only comparison of the DeepScaleR/Qwen + DeepScaleR train
  + AIME 2024 evaluation path against the established GSM8K experiment path.
- Assessed whether Policy-DTV, Policy-DTV-LOO, Random Filter, and Reward Filter
  can reuse the shared Tunix trainer implementations.
- Reviewed experiment seed behavior and likely v5p-8 versus v5p-16 runtime
  bottlenecks.
- No Python or shell code was changed（无代码改动）.

### Files reviewed

- `my_example_qwen_aime/{config.py,data.py,main.py,train.py,model.py,generate.py,run_grpo_qwen_aime.sh}`
- `my_example/{config.py,data.py,seeding.py,main.py,train.py,sharding.py}`
- `tunix/rl/{rl_cluster.py,fixed_filter_trainer.py}`
- `tunix/utils/math_rewards.py`

### Findings

- Do not include reward-label mismatch in the AIME main experiment by default.
  AIME uses sparse binary correctness rewards, so rank reversal mostly turns
  correct/incorrect labels into artificial corruption rather than modeling
  plausible mathematical ambiguity. If retained, treat it as a separately
  labeled robustness appendix with corruption fraction and seed reported.
- The six target families can reuse the shared trainer implementations:
  Batch/Group Policy-DTV, Batch/Group Policy-DTV-LOO, Random Filter, and Reward
  Filter. AIME still needs dataset-side launch/config wiring, correct
  `num_generations`, scope, decision logging, and matched-seed handling before
  those methods are operationally comparable.
- Both legacy paths shuffle with seed 42. GSM8K additionally supports
  `TUNIX_EXPERIMENT_SEED`, deriving dataset shuffle as `42 + seed` and setting
  the training rollout PRNG. AIME currently keeps shuffle fixed at 42 and does
  not expose the corresponding training-rollout experiment seed.
- The dominant expected cost is autoregressive rollout: up to 1024 generated
  tokens, long 2048-token prompts/KV cache, repeated generations, and vanilla
  JAX sampling. Per-sample-gradient DTV methods add substantial backward-pass
  cost, but do not explain a slow baseline.
- v5p-16 supplies twice the chips/cores of v5p-8, but this 1.5B workload is too
  small to assume linear strong scaling. The second host and added
  communication, tensor-parallel sharding, small effective rollout batches,
  and sequential decoding can materially reduce the gain.

### Validation

- Commands: targeted `rg` and `sed` reads only; no training, tests, compilation,
  checkpoint restore, or profiler run.
- Result: static conclusions above; actual v5p scaling still requires one short,
  matched throughput measurement using identical examples and token settings.

### Known risks / TODO

- Binary Reward Filter has many tied zero-reward samples; specify deterministic
  or seeded tie-breaking and log realized class/filter rates.
- Before a full run, compare a short fixed-step v5p-8/v5p-16 smoke benchmark
  using generated tokens/second and step time rather than end-to-end wall time.
- Prioritize shorter generation limits, early EOS verification, fewer
  completions/evaluation passes, and rollout batching before purchasing more
  TPU cores.

---

## 2026-07-29 - Clarify fallback actor trainer routing

### Scope

- Explained that the `RobustTrainer if use_dynamic_batch_curation else
  Trainer` expression is the fallback branch after fixed-filter and
  self-influence variants have already been routed.
- No repository code, script, configuration, or experiment artifact was
  changed（无代码改动）.

---

## 2026-07-29 - Map GRPO and filtering implementation locations

### Scope

- Documented the call chain and source locations for baseline GRPO, group
  advantage computation, DTV/LOO, Random/Reward, trainer routing, and launch
  scripts.
- No repository code, script, configuration, or experiment artifact was
  changed（无代码改动）.

---

## 2026-07-29 - Confirm fixed-filter output directory naming

### Scope

- Confirmed that seeded and suite Random/Reward runs include the configured
  ratio in both `runs/` and `logs/` directory names.
- No repository code, script, configuration, or experiment artifact was
  changed（无代码改动）.

---

## 2026-07-29 - Add parameterized Random and Reward GRPO filters

### Scope

- Added independent `random_batch`, `random_group`, `reward_batch`, and
  `reward_group` methods without changing existing method launch paths.
- Random Filter selects samples reproducibly; Reward Filter ranks the complete
  prompt-group advantages already computed by standard GRPO.
- Both methods use stochastic rounding so configured ratios are achieved in
  expectation, including Group scope with four generations.
- Both methods reuse fixed-shape Full masking and retained-count normalization.
- Added a 5-percentage-point ratio guard and ratio suffixes such as `0p20` to
  run/result labels.
- Extended the seeded launcher and reward-rank-noise suite; noise fraction zero
  or omission selects clean data.

### Modified files

- `tunix/rl/fixed_filter_trainer.py`
- `tunix/rl/grpo/grpo_learner.py`
- `tunix/rl/rl_cluster.py`
- `my_example/run_fixed_filter.sh`
- `my_example/run_random_filter_batch.sh`
- `my_example/run_random_filter_group.sh`
- `my_example/run_reward_filter_batch.sh`
- `my_example/run_reward_filter_group.sh`
- `my_example/run_seeded_full.sh`
- `my_example/run_reward_rank_noise_suite.sh`
- `tests/rl/fixed_filter_trainer_test.py`
- `develop.md`

### Validation

- `python3 -m py_compile ...`: passed.
- `bash -n` on all added/modified launch scripts: passed.
- `git diff --check`: passed.
- Invalid ratio `0.095`: rejected with exit code 2 by both the method launcher
  and suite launcher.
- `python3 tests/rl/fixed_filter_trainer_test.py`: not runnable on the local
  host because `absl`/project JAX dependencies are absent; run it in the server
  `.venv_jax081`.

### Known risks / follow-up

- A one-step TPU smoke test remains required for Batch and Group paths.
- Exact per-step filter counts vary by stochastic rounding; cumulative actual
  fractions and per-step selections are written to TensorBoard/selection
  JSONL for audit.

---

## 2026-07-29 - Define DPO-to-GRPO Reward Filter correspondence

### Scope

- Clarified that DPO reward margin is pair-relative, while the closest GRPO
  analogue is signed group-relative reward/advantage.
- Recommended using the already-computed observed GRPO advantage as the common
  Reward Filter quality score for both Batch and Group selection scopes.
- No repository code, script, configuration, or experiment artifact was
  changed（无代码改动）.

### Important distinction

- Within one prompt group, raw reward, centered reward, reward relative to the
  group maximum, and standardized advantage preserve the same ordering.
- Across prompt groups, raw rewards and group-normalized advantages can produce
  different Batch selections.
- Filtering should use the most negative signed relative quality, not the
  largest absolute reward deviation, because absolute deviation may remove the
  best completion.

---

## 2026-07-29 - Clarify Reward Filter score and tie semantics

### Scope

- Clarified the standard GRPO interpretation of scalar per-completion rewards,
  Bottom-K filtering, Batch/Group selection domains, and tied rewards.
- No repository code, script, configuration, or experiment artifact was
  changed（无代码改动）.

---

## 2026-07-29 - Estimate Codex usage for Random/Reward implementation

### Scope

- Provided a relative usage estimate only; account quota and dynamic model
  billing are not visible in this workspace.
- No repository code, script, configuration, or experiment artifact was
  changed（无代码改动）.

---

## 2026-07-29 - Estimate Random/Reward filter implementation complexity

### Scope

- Assessed implementation difficulty without inspecting or changing training
  code.
- No repository code, script, configuration, or experiment artifact was
  changed（无代码改动）.

### Estimate

- Random Filter: low complexity.
- Reward Filter: low-to-medium complexity.
- Both should reuse the existing fixed-shape Full-mask update path and differ
  only in mask construction.
- The main edge case is reproducible stochastic rounding for 10%/20% Group
  filtering when each prompt has four completions.

---

## 2026-07-29 - Plan confirmatory seed for Batch collapse

### Scope

- Defined a resource-aware replication plan for the mismatch40 Seed 0 collapse
  observed in Batch DTV-Policy and Batch Policy-LOO.
- No repository code, script, configuration, or experiment artifact was
  changed（无代码改动）.

### Decision rule

- Run both Batch methods with matched Seed 5 and unchanged hyperparameters.
- Compare against a matched mismatch40 Baseline Seed 5; use Group Seed 5 only
  when making a direct Batch-versus-Group scope decision.
- If both Batch methods collapse again, treat the Batch/mismatch40 interaction
  as reproducible enough to deprioritize Batch and spend remaining resources on
  Group confirmation.
- If neither collapses, run Seed 21 because Seed 0 may be an outlier.
- If only one collapses, run Seed 21 for both methods and diagnose the
  method-specific filtering statistics before selecting a scope.

---

## 2026-07-29 - Clarify natural GRPO group unit versus DTV scope

### Scope

- Distinguished GRPO's intrinsic prompt-group advantage normalization unit
  from the independently chosen gradient-consensus/filtering scope.
- No repository code, script, configuration, or experiment artifact was
  changed（无代码改动）.

### Conclusion

- GRPO is intrinsically group-based for relative reward normalization and
  advantage construction.
- DTV Group is the structurally aligned local variant: it asks whether a
  completion agrees with the update direction of alternative completions for
  the same prompt.
- DTV Batch remains a valid method: it asks whether a completion agrees with
  the aggregate update direction across prompts in the optimizer step.
- Therefore Group is a natural GRPO inductive bias, not a logically mandatory
  filtering scope. Batch versus Group should be stated as local versus global
  gradient consensus rather than as correct versus incorrect GRPO.

---

## 2026-07-29 - Design Random/Reward filtering controls for GRPO

### Scope

- Defined an additive design for parameterized Random Filter and Reward Filter
  controls with Batch and Group scopes.
- Clarified that these controls should share GRPO reward/advantage computation,
  fixed-shape masking, retained-count normalization, seeds, logging, and update
  objectives with the selected DTV method.
- No repository code, script, configuration, or experiment artifact was
  changed（无代码改动）.

### Design constraints

- Filtering is applied after full prompt-group advantages are computed; neither
  control recomputes rewards or advantages after selection.
- Random filtering is independent of rewards and gradients.
- Reward filtering uses the observed training reward after any configured
  mismatch transformation, never the hidden clean reward.
- Filter ratio and scope are independent runtime parameters; Batch and Group
  variants should reuse one implementation rather than separate algorithms.
- Existing baseline, DTV, DTV-LOO, and other launch paths remain unchanged.

### Known decisions still required

- Define whether a nominal Group ratio means exact per-group cardinality,
  stochastic expected cardinality, or a ratio enforced over the full actor
  batch, because four generations per prompt cannot represent exact 10% or 20%
  deterministic filtering within each group.
- Freeze the primary Batch or Group scope using development evidence before
  final confirmatory evaluation.

---

## 2026-03-07: DeepScaler live eval progress inspection

### Scope

- 无代码改动。
- 检查用户当前正在运行的 `examples/deepscaler/run_eval_pass1_avg16.sh` 日志，读取已完成轮次的准确率与当前进度。

### Changed files

1. `develop.md`

### Validation

- `ps -ef | rg 'run_eval_pass1_avg16.sh|examples/deepscaler/math_eval_nb.py'`
- `find /tmp -maxdepth 1 -type d -name 'deepscaler_pass1_avg16_*' -printf '%T@ %p\n' | sort -n | tail -1`
- `rg -n 'Progress:|Correct:|Accuracy:|===== END run=' /tmp/deepscaler_pass1_avg16_20260307_151314/run_*.log`
- 确认：
  - 用户当前活跃目录为 `/tmp/deepscaler_pass1_avg16_20260307_151314`
  - `run_1.log` 结果为 `Correct: 8/30`, `Accuracy: 26.67%`
  - `run_2.log` 结果为 `Correct: 8/30`, `Accuracy: 26.67%`
  - `run_3.log` 已创建，但尚未写出最终 `Correct/Accuracy`
  - 当前 Python 评测进程参数显示 `--seed 2`，与第 3 轮一致

### Known risks / TODO

- 在 `run_3.log` 尚未写出最终 summary 之前，只能确认前两轮结果与当前进程状态，不能把后续均值当成已定结果。

---

## 2026-03-07: DeepScaler sglang-jax fp32 interpretation clarification

### Scope

- 无代码改动。
- 澄清在当前 `eval + sglang-jax` 路径下，“模型权重 fp32 + engine dtype float32”与 `auto` 的关系，以及为什么这里不应混用 `rollout` 概念。

### Changed files

1. `develop.md`

### Validation

- `nl -ba examples/deepscaler/math_eval_nb.py | sed -n '314,335p'`
- `nl -ba tunix/generate/sglang_jax_sampler.py | sed -n '68,123p'`
- `nl -ba tunix/generate/sglang_jax_sampler.py | sed -n '140,143p'`
- `nl -ba tunix/generate/sglang_jax_sampler.py | sed -n '91,113p'`
- 确认：
  - 当前讨论对象是 eval 路径，不是 training rollout 路径。
  - 当前 eval 的 `sglang-jax` 生成实际由 `Engine(**self.args)` 驱动，`args["model_path"] = config.model_version`。
  - Python 侧加载的 `self.model` 只用于构造 mapping；当前 eval 代码没有调用 `update_params()` / `load_checkpoint()` 把这份权重同步到 engine。
  - 因此，若保留 `sglang-jax`，真正决定生成精度的是 engine 侧 `dtype` / `kv_cache_dtype`；`auto` 表示交给 backend 自行选择，并不等于 fp32。

### Known risks / TODO

- 我此前把“模型权重 fp32 + engine dtype float32”说得过于简化；在当前 eval 实现里，更关键的是 engine 侧 dtype，因为 Python 侧权重默认并不直接参与 `sglang-jax` 生成。
- 若不改当前 eval 代码去同步权重到 engine，单独把 Python 侧 `self.model` cast 到 fp32，不足以保证实际生成路径变成 fp32。

---

## 2026-03-07: DeepScaler eval fp32 path feasibility clarification

### Scope

- 无代码改动。
- 说明当前评测链路若要“保证 fp32”，是否可以只通过修改 `examples/deepscaler/run_eval_pass1_avg16.sh` 实现。

### Changed files

1. `develop.md`

### Validation

- `nl -ba examples/deepscaler/math_eval_nb.py | sed -n '292,340p'`
- `nl -ba examples/deepscaler/math_eval_nb.py | sed -n '735,810p'`
- `nl -ba tunix/models/safetensors_loader.py | sed -n '216,223p'`
- `nl -ba tunix/generate/sglang_jax_sampler.py | sed -n '37,55p'`
- `nl -ba tunix/generate/sglang_jax_sampler.py | sed -n '120,143p'`
- `nl -ba examples/deepscaler/train_deepscaler_nb.py | sed -n '269,292p'`
- `nl -ba examples/deepscaler/train_deepscaler_nb.py | sed -n '638,656p'`
- 确认：
  - 当前 eval CLI 没有 `--model-dtype`、`--sglang-jax-dtype` 或 `--sglang-jax-kv-cache-dtype` 参数。
  - `run_eval_pass1_avg16.sh` 只能传递下游已支持的参数；单独在该脚本写“相关参数”如果下游不识别，不会生效。
  - 若要把模型权重强制转成 fp32，需要在 `create_model_from_safe_tensors(..., dtype=...)` 这层显式传入 `jnp.float32`。
  - 若要把 `sglang-jax` engine dtype 显式设为 fp32，需要在 eval 侧增加类似训练侧的 dtype 参数，并传给 `SglangJaxConfig(dtype=\"float32\")`。
  - 训练侧已有规范表明：`sglang-jax` model dtype 可设为 `float32` / `fp32`，但 `kv_cache_dtype` 选项不包含 fp32，仅有 `auto` / `bf16` / `fp8_*`。

### Known risks / TODO

- 因为 `sglang-jax` 的 `kv_cache_dtype` 当前不支持 fp32，且 backend 仍可能有内部混合精度实现，所以在 `sglang-jax` 路径下很难宣称“严格全链路 fp32”。
- 若目标是尽量严格的 fp32 评测，优先级更高的方案通常是：模型权重显式 cast 到 fp32，并使用 `vanilla` sampler，而不是 `sglang-jax`。

---

## 2026-03-07: DeepScaler eval dtype clarification

### Scope

- 无代码改动。
- 核对当前 `examples/deepscaler/run_eval_pass1_avg16.sh` 通过 `sglang-jax` 路径运行时，模型权重和 sampler backend 的 dtype 实际来源。

### Changed files

1. `develop.md`

### Validation

- `nl -ba examples/deepscaler/math_eval_nb.py | sed -n '293,336p'`
- `nl -ba tunix/models/qwen2/params.py | sed -n '84,99p'`
- `nl -ba tunix/models/safetensors_loader.py | sed -n '216,223p'`
- `nl -ba tunix/generate/sglang_jax_sampler.py | sed -n '37,54p'`
- `nl -ba tunix/generate/sglang_jax_sampler.py | sed -n '120,143p'`
- 解析本地 safetensors header，确认模型快照 `/home/lhf_hongfu_gmail_com/.cache/huggingface/hub/models--deepseek-ai--DeepSeek-R1-Distill-Qwen-1.5B/.../model.safetensors` 中 `339` 个张量全部标记为 `BF16`。
- 确认：
  - `math_eval_nb.py` 调用 `create_model_from_safe_tensors(..., dtype=None)`。
  - `safetensors_loader.py` 仅在 `dtype is not None` 时才会强制 cast。
  - `sglang-jax` 配置里的 `dtype` 和 `kv_cache_dtype` 当前都是默认 `"auto"`。

### Known risks / TODO

- 从当前代码能明确确认“权重没有被改成 fp32，且本地 safetensors 原始 dtype 是 BF16”；`sglang-jax` 的 `"auto"` 在具体底层 kernel 上仍可能对少量内部计算采用更高精度。
- 因此结论应表述为“当前这条命令以 BF16 权重 / BF16 导向配置运行，不是纯 fp32 路径；但某些内部算子可能局部用 float32 计算以保证数值稳定性”。

---

## 2026-03-07: User-run command handoff for DeepScaler eval

### Scope

- 无代码改动。
- 记录交接给用户自行运行 `examples/deepscaler/run_eval_pass1_avg16.sh` 的命令，包括当前 `sglang-jax` eval 路径所需的临时运行时 shim。

### Changed files

1. `develop.md`

### Validation

- 复核当前可运行命令依赖：
  - `.venv_sglang312`
  - `/tmp/tunix_eval_shim/sitecustomize.py`
- 确认当前仓库源码下，若不注入该 shim，`sglang-jax` eval 路径会因缺失 `tunix.google.stubs.sglang_jax_sampler_stub` 模块别名而失败。

### Known risks / TODO

- `/tmp/tunix_eval_shim/sitecustomize.py` 是本地临时运行时文件，不属于仓库内容；若被删除，需要重新创建后才能直接复现当前命令。
- 完整 `NUM_RUNS=16` 会耗时较长。

---

## 2026-03-07: DeepScaler pass1_avg16 runtime check and result analysis

### Scope

- 无仓库代码改动。
- 实际运行 `examples/deepscaler/run_eval_pass1_avg16.sh` 的当前评测链路，记录当前非 smoke 全量 AIME 结果，并与官方公开分数口径做对比分析。

### Changed files

1. `develop.md`

### Validation

- 运行环境检查：
  - `source .venv_sglang312/bin/activate && python -c "import sgl_jax, jax; print('sgl_jax_ok'); print(jax.devices())"`
- 发现当前仓库源码的 `sglang-jax` eval 路径缺少 `tunix.google.stubs.sglang_jax_sampler_stub` 模块别名，直接运行失败：
  - `ModuleNotFoundError: No module named 'tunix.google'`
- 为避免改动仓库代码，使用 `/tmp/tunix_eval_shim/sitecustomize.py` 注入临时运行时 alias，仅用于本次执行。
- smoke 验证：
  - `export PYTHONPATH=/tmp/tunix_eval_shim${PYTHONPATH:+:$PYTHONPATH}; source .venv_sglang312/bin/activate && NUM_RUNS=1 SMOKE_TEST=1 ./examples/deepscaler/run_eval_pass1_avg16.sh`
- 全量非 smoke 单轮执行：
  - `export PYTHONPATH=/tmp/tunix_eval_shim${PYTHONPATH:+:$PYTHONPATH}; source .venv_sglang312/bin/activate && LOG_DIR=/tmp/deepscaler_pass1_avg16_current_full NUM_RUNS=1 ./examples/deepscaler/run_eval_pass1_avg16.sh`
- 本次实际结果：
  - `Correct: 8/30`
  - `Accuracy: 26.67%`
  - `Sampler: sglang-jax`
  - `Seeds: 0..0`
  - 日志目录：`/tmp/deepscaler_pass1_avg16_current_full`

### Known risks / TODO

- 本次拿到的是当前脚本口径下的单轮全量结果；没有完整跑完默认 `NUM_RUNS=16`，因此不能把 `26.67%` 直接当成严格的 16-run average。
- 运行依赖 `/tmp` 下的临时 import shim；它不修改仓库代码，但说明当前仓库的 `sglang-jax` eval 路径仍存在运行时模块别名问题。
- 官方公开分数是多次 sample 平均口径；单轮结果本身会有显著方差。

---

## 2026-03-07: DeepScaler eval seed plumbing for pass1_avg16

### Scope

- 为 DeepScaler 评测入口增加显式 seed 参数。
- 让 `examples/deepscaler/run_eval_pass1_avg16.sh` 在 16 轮运行中明确使用不同 seed，而不是重复使用同一个默认 seed。

### Changed files

1. `examples/deepscaler/math_eval_nb.py`
2. `examples/deepscaler/run_eval.sh`
3. `examples/deepscaler/run_eval_pass1_avg16.sh`
4. `develop.md`

### Validation

- `python -m py_compile examples/deepscaler/math_eval_nb.py`
- `bash -n examples/deepscaler/run_eval.sh`
- `bash -n examples/deepscaler/run_eval_pass1_avg16.sh`
- `sed -n '456,520p' examples/deepscaler/math_eval_nb.py`
- `sed -n '731,805p' examples/deepscaler/math_eval_nb.py`
- `sed -n '1,80p' examples/deepscaler/run_eval.sh`

---

## 2026-03-10: DeepScaler first-step progress analysis

### Scope

- 无代码改动。
- 分析用户正在运行的 `examples/deepscaler/run_train.sh` 日志，估算第一个训练 step 在当前配置下的组成与大致进度。

### Changed files

1. `develop.md`

### Validation

- `sed -n '1,220p' examples/deepscaler/run_train.sh`
- `sed -n '1,260p' examples/deepscaler/README.md`
- `sed -n '900,980p' examples/deepscaler/train_deepscaler_nb.py`
- `sed -n '500,580p' tunix/rl/rl_cluster.py`

---

## 2026-03-17: Full-default UltraFeedback SFT -> DPO workflow

### Scope

- 为 `qwen2.5-1.5b` 的 `UltraFeedback` 两阶段 workflow 增加默认 `full`、可选 `lora` 的 stage-wise 分支。
- 打通 `full SFT -> exported safetensors -> full/lora DPO` 的模型交接。
- 保留现有 LoRA-only 导出兼容分支，不改数据切分语义。
- 新增一份端到端 README，明确 `sft` / `dpo` prompt-disjoint 切分和 DPO+DBC 对照命令。

### Changed files

1. `tunix/models/safetensors_saver.py`
2. `tunix/models/qwen2/params.py`
3. `tunix/cli/utils/model.py`
4. `tunix/cli/peft_main.py`
5. `tunix/cli/dpo_main.py`
6. `tests/cli/utils/model_test.py`
7. `tests/cli/peft_main_test.py`
8. `tests/cli/dpo_main_test.py`
9. `tests/models/qwen2/qwen_params_test.py`
10. `examples/sft/ultrafeedback/qwen2p5_1p5b_ultrafeedback.yaml`
11. `examples/sft/ultrafeedback/qwen2p5_1p5b_ultrafeedback_lora.yaml`
12. `examples/sft/ultrafeedback/run_qwen2p5_1p5b_ultrafeedback.sh`
13. `examples/sft/ultrafeedback/README.md`
14. `examples/dpo/qwen2p5_1p5b_ultrafeedback_from_sft.yaml`
15. `examples/dpo/qwen2p5_1p5b_ultrafeedback_from_sft_lora.yaml`
16. `examples/dpo/run_qwen2p5_1p5b_ultrafeedback_from_sft.sh`
17. `examples/dpo/README.md`
18. `examples/ultrafeedback/README.md`
19. `tunix/cli/README.md`
20. `develop.md`

### Validation

- `python -m py_compile tunix/cli/peft_main.py tunix/cli/dpo_main.py tunix/cli/utils/model.py tunix/models/qwen2/params.py tunix/models/safetensors_saver.py tests/cli/peft_main_test.py tests/cli/dpo_main_test.py tests/cli/utils/model_test.py tests/models/qwen2/qwen_params_test.py`
  - 结果：通过。
- `bash -n examples/sft/ultrafeedback/run_qwen2p5_1p5b_ultrafeedback.sh`
  - 结果：通过。
- `bash -n examples/dpo/run_qwen2p5_1p5b_ultrafeedback_from_sft.sh`
  - 结果：通过。
- 解析 4 份 YAML：
  - `examples/sft/ultrafeedback/qwen2p5_1p5b_ultrafeedback.yaml`
  - `examples/sft/ultrafeedback/qwen2p5_1p5b_ultrafeedback_lora.yaml`
  - `examples/dpo/qwen2p5_1p5b_ultrafeedback_from_sft.yaml`
  - `examples/dpo/qwen2p5_1p5b_ultrafeedback_from_sft_lora.yaml`
  - 结果：`yaml.safe_load` 全部通过。
- `source /home/lhf_hongfu_gmail_com/.venvs/DPO/bin/activate && python tests/cli/utils/model_test.py`
  - 结果：`11` 个测试通过。
- `source /home/lhf_hongfu_gmail_com/.venvs/DPO/bin/activate && python tests/cli/peft_main_test.py`
  - 结果：退出码 `0`。
- `source /home/lhf_hongfu_gmail_com/.venvs/DPO/bin/activate && python tests/cli/dpo_main_test.py`
  - 结果：`7` 个测试通过。
- `source /home/lhf_hongfu_gmail_com/.venvs/DPO/bin/activate && JAX_PLATFORMS=cpu python tests/models/qwen2/qwen_params_test.py`
  - 结果：`4` 个测试通过，包含新增 `full model round-trip`。
- 说明：
  - 当前环境没有 `pytest`，因此本轮针对这些 `absltest` 文件直接用 `python <test_file>.py` 执行。

### Known risks / TODO

- 还没有跑依赖 Hugging Face 下载的端到端 SFT/DPO smoke 训练；当前验证覆盖的是脚本入口、配置解析、导出逻辑和单元测试。
- `full model safetensors exporter` 当前只补到了 `Qwen2`，没有顺手扩展到全仓所有模型家族。
- `full DPO` 会独立加载 actor/reference 两份 base model，这保证了语义正确，但实际训练时的 HBM 峰值仍需要在真实 TPU worker 上进一步确认。

---

## 2026-03-17: UltraFeedback ratio and internal validation split

### Scope

- 将 qwen2.5 UltraFeedback recipe 的默认比例从 `0.5/0.5` 调整为 `0.25/0.75`。
- 在 `train_prefs` 内新增 deterministic prompt-level `train/eval` holdout，避免训练期直接使用 `test_prefs` 做 early-stop 或挑 checkpoint。
- 保持 `SFT` 与 `DPO` 的 prompt-disjoint 主切分不变，只增加第二层 `subset=train|eval|all` 过滤。

### Changed files

1. `tunix/examples/data/ultrafeedback_dpo.py`
2. `tunix/examples/data/ultrafeedback_sft.py`
3. `tests/examples/data/ultrafeedback_dpo_test.py`
4. `tests/examples/data/ultrafeedback_sft_test.py`
5. `examples/sft/ultrafeedback/qwen2p5_1p5b_ultrafeedback.yaml`
6. `examples/sft/ultrafeedback/qwen2p5_1p5b_ultrafeedback_lora.yaml`
7. `examples/sft/ultrafeedback/run_qwen2p5_1p5b_ultrafeedback.sh`
8. `examples/sft/ultrafeedback/README.md`
9. `examples/dpo/qwen2p5_1p5b_ultrafeedback_from_sft.yaml`
10. `examples/dpo/qwen2p5_1p5b_ultrafeedback_from_sft_lora.yaml`
11. `examples/dpo/run_qwen2p5_1p5b_ultrafeedback_from_sft.sh`
12. `examples/dpo/README.md`
13. `examples/ultrafeedback/README.md`
14. `develop.md`

### Validation

- `python -m py_compile tunix/examples/data/ultrafeedback_dpo.py tunix/examples/data/ultrafeedback_sft.py tests/examples/data/ultrafeedback_dpo_test.py tests/examples/data/ultrafeedback_sft_test.py`
  - 结果：通过。
- `bash -n examples/sft/ultrafeedback/run_qwen2p5_1p5b_ultrafeedback.sh`
  - 结果：通过。
- `bash -n examples/dpo/run_qwen2p5_1p5b_ultrafeedback_from_sft.sh`
  - 结果：通过。
- 解析 4 份 YAML：
  - `examples/sft/ultrafeedback/qwen2p5_1p5b_ultrafeedback.yaml`
  - `examples/sft/ultrafeedback/qwen2p5_1p5b_ultrafeedback_lora.yaml`
  - `examples/dpo/qwen2p5_1p5b_ultrafeedback_from_sft.yaml`
  - `examples/dpo/qwen2p5_1p5b_ultrafeedback_from_sft_lora.yaml`
  - 结果：`yaml.safe_load` 全部通过。
- `source /home/lhf_hongfu_gmail_com/.venvs/DPO/bin/activate && python tests/examples/data/ultrafeedback_dpo_test.py`
  - 结果：`6` 个测试通过，覆盖 `partition` 与 `subset` 的互斥性。
- `source /home/lhf_hongfu_gmail_com/.venvs/DPO/bin/activate && python tests/examples/data/ultrafeedback_sft_test.py`
  - 结果：退出码 `0`。

### Known risks / TODO

- 目前只是把 training-time eval 改成 `train_prefs` 内部 holdout；还没有新增一个专门的“最终 test-only 评测脚本”去自动在 `test_prefs` 上汇报最佳 checkpoint。
- `subset=train|eval` 同样是基于原始 prompt 字符串 hash 的严格切分；它能避免同 prompt 泄露，但不会做语义去重。

---

## 2026-03-12: DPO example environment validation

### Scope

- 无代码改动。
- 检查 `examples/dpo/README.md` 的运行前提是否已满足。
- 创建并验证小写虚拟环境 `/home/lhf_hongfu_gmail_com/.venvs/dpo`。
- 直接调用 `tunix.cli.dpo_main` 进行 DPO smoke 运行验证，绕过脚本中硬编码的大写环境路径。

### Changed files

1. `develop.md`

### Validation

- `python3 --version`
- `python3 -c "import jax; print(jax.__version__); print(jax.default_backend(), jax.device_count())"`
  - 结果：系统默认 Python 为 `3.10.12`，且未安装 `jax`，不能直接运行 DPO 示例。
- `python3.11 --version`
- `ls /dev/accel* /dev/vfio/* 2>/dev/null | head`
  - 结果：`python3.11` 可用；机器可见 `/dev/accel0..3`。
- `python3.11 -m venv /home/lhf_hongfu_gmail_com/.venvs/dpo`
- `source /home/lhf_hongfu_gmail_com/.venvs/dpo/bin/activate && python -m pip install -U pip && python -m pip install -e '.[dev]' && python -m pip install 'jax[tpu]==0.8.1'`
  - 结果：安装完成，最终环境包含 `jax 0.8.1`、`jaxlib 0.8.1`、`libtpu 0.0.30`。
- `source /home/lhf_hongfu_gmail_com/.venvs/dpo/bin/activate && python -c "import jax, flax; print('jax', jax.__version__); print('backend', jax.default_backend(), jax.device_count()); print('flax', flax.__version__)"`
  - 结果：`jax 0.8.1`，`backend tpu 4`，`flax 0.12.5`。
- `source /home/lhf_hongfu_gmail_com/.venvs/dpo/bin/activate && set -a && source /home/lhf_hongfu_gmail_com/tunix/my_example/.env && set +a && python -m tunix.cli.dpo_main /home/lhf_hongfu_gmail_com/tunix/examples/dpo/qwen3_4b_ultrafeedback.yaml "train_data_module=examples/data/ultrafeedback_dpo.py:create_dataset(split='train_prefs', limit=512, seed=42)" "eval_data_module=examples/data/ultrafeedback_dpo.py:create_dataset(split='test_prefs', limit=64, seed=42)" training_config.max_steps=20 training_config.eval_every_n_steps=10 training_config.gradient_accumulation_steps=8 training_config.checkpoint_root_directory=/home/lhf_hongfu_gmail_com/tunix/runs/dpo_qwen3_4b_ultrafeedback_smoke/checkpoints training_config.checkpointing_options.save_interval_steps=250 training_config.checkpointing_options.max_to_keep=4 training_config.metrics_logging_options.project_name=tunix training_config.metrics_logging_options.run_name=qwen3-4b-ultrafeedback-dpo-smoke training_config.metrics_logging_options.log_dir=/home/lhf_hongfu_gmail_com/tunix/runs/dpo_qwen3_4b_ultrafeedback_smoke/tensorboard training_config.metrics_logging_options.flush_every_n_steps=20 "training_config.data_sharding_axis=['fsdp']" training_config.max_inflight_computations=2 training_config.metrics_prefix=dpo training_config.pbar_description=DPO optimizer_config.opt_type=adamw optimizer_config.schedule_type=warmup_cosine_decay_schedule optimizer_config.init_value=0.0 optimizer_config.peak_value=5e-6 optimizer_config.end_value=0.0 optimizer_config.warmup_steps=2 optimizer_config.decay_steps=20 optimizer_config.b1=0.9 optimizer_config.b2=0.99 optimizer_config.weight_decay=0.1 optimizer_config.max_grad_norm=0.1 dpo_config.beta=0.01 dpo_config.label_smoothing=0.0 dpo_config.max_prompt_length=256 dpo_config.max_response_length=256 merged_model_output_dir=/home/lhf_hongfu_gmail_com/tunix/runs/dpo_qwen3_4b_ultrafeedback_smoke/merged_lora`
  - 结果：成功读取配置、下载 `Qwen/Qwen3-4B-Instruct-2507` 权重与 tokenizer，并进入 LoRA/训练初始化阶段。

### Known risks / TODO

- `examples/dpo/run_qwen3_4b_ultrafeedback.sh` 当前硬编码 `VENV_PATH="/home/lhf_hongfu_gmail_com/.venvs/DPO"`；如果该大写路径存在但环境不完整，会覆盖已激活的小写 `dpo` 环境，导致 `ModuleNotFoundError`。
- 本次未修改仓库代码；若后续坚持直接使用脚本且环境名必须为小写 `dpo`，需要单独处理这个路径兼容问题。
- 本次 smoke 已确认进入模型初始化，但完整 20 step 训练仍需继续等待运行完成。
- `sed -n '180,320p' tunix/rl/grpo/grpo_learner.py`
- `rg -n "actor_generation_chunk_size|actor_grad_acc_factor|Actor Training|max_steps|num_generations|use-dbc-self-inf-group" examples/deepscaler tunix my_example -S`
- 确认：
  - 本次命令不是 `--smoke-test`，目标训练步数为 `315`。
  - 当前配置为 `batch_size=128`、`num_generations=8`、`actor_generation_chunk_size=2`，因此单个训练 step 需要先完成 `128 * 8 = 1024` 条 completion 的 rollout / reward / advantage 处理。
  - `actor_generation_chunk_size=2` 会把 actor 侧更新拆成 `8 / 2 = 4` 个累积块；进度条只有在整个 step 完成后才会从 `0/315` 跳到 `1/315`。

### Known risks / TODO

- 仅凭用户贴出的 stdout 片段，无法精确给出“第一个 step 已完成百分之多少”；若要精确计数，需要基于完整日志统计当前已打印的 completion 结果条数，或直接观察进程后续 stdout。

---

## 2026-03-10: DeepScaler first-step runtime state check

### Scope

- 无代码改动。
- 检查用户当前运行中的 DeepScaler 训练进程和 TensorBoard event 文件，判断第一个训练 step 是否仍停留在判分阶段。

### Changed files

1. `develop.md`

### Validation

- `ps -eo pid,lstart,etime,cmd | rg 'examples/deepscaler/train_deepscaler_nb.py|run_train.sh' -S`
- `find /tmp/deepscaler_tb_20260310_022623 -maxdepth 3 -type f`
- `find /tmp/deepscaler_ckpt_20260310_022623 -maxdepth 4 -type f`
- `source .venv_sglang312/bin/activate && python - <<'PY' ... event_accumulator ... PY`
- 确认：
  - 训练进程自 `2026-03-10 02:26:22 UTC` 起仍在运行。
  - checkpoint 目录尚无保存产物。
  - metrics event 文件中已存在 `actor/train/tflops_per_step`，其 `count=1` 且 `last_step=0`。
  - 这表明当前运行已经进入第一个训练 step 的 actor-train 阶段；因此第一个 batch 的 rollout / reward / advantage 前置阶段大概率已经完成。

### Known risks / TODO

- 由于当前 stdout 没有重定向到文件，无法事后精确统计“已经打印了多少条 `IS CORRECT/IS NOT CORRECT`”；对“1024 个判分样本已完成多少”的判断只能结合 event 文件阶段信号来推断。

---

## 2026-03-10: DeepScaler first-step liveness recheck

### Scope

- 无代码改动。
- 复测用户当前训练 run 的进程活跃度与 event 文件增长情况，判断距离 `1/315` 是否还很近。

### Changed files

1. `develop.md`

### Validation

- `stat -c '%y %s %n' /tmp/deepscaler_tb_20260310_022623/events.out.tfevents.1773109614.t1v-n-d0f559df-w-0`
- `ps -p 2971628 -o pid,etime,time,%cpu,%mem,stat,cmd`
- 间隔约 12 秒再次执行同样检查
- 确认：
  - 训练进程仍存活，且 `TIME` 在增长，说明仍在消耗 CPU 进行计算或编译。
  - TensorBoard event 文件大小与 mtime 在两次检查间都未变化，仍停留在 `2026-03-10 02:46:55 UTC`。
  - 这说明当前并没有新的 trainer step 指标落盘；距离 `1/315` 至少不是“几秒内就会跳”的状态。

### Known risks / TODO

- 仅靠 host 侧进程状态和 event 文件，无法精确区分“长时间 JAX 编译”与“数值上极慢的 actor 更新”；两者都会表现为 CPU 活跃但 step 指标不前进。

---

## 2026-03-10: DeepScaler step-1 completion confirmation

### Scope

- 无代码改动。
- 再次检查当前运行中的 DeepScaler 训练日志落盘状态，确认是否已经到达第 1 个 step。

### Changed files

1. `develop.md`

### Validation

- `source .venv_sglang312/bin/activate && python - <<'PY' ... event_accumulator ... PY`
- `find /tmp/deepscaler_ckpt_20260310_022623 -maxdepth 4 -type f`
- `ps -p 2971628 -o pid,etime,time,%cpu,%mem,stat`
- 确认：
  - TensorBoard event 文件里已有首批 `global/train/...` 指标，均为 `last_step=0`，表示第一轮训练样本的统计已经落盘。
  - checkpoint 目录已出现 `/tmp/deepscaler_ckpt_20260310_022623/actor/1/...`。
  - 按当前 RL cluster 的 checkpoint 目录约定，这说明第一个 actor step 已经完成并写出 step `1` 的 checkpoint。

### Known risks / TODO

- event 文件中的很多训练指标仍以 `step=0` 记账，而 checkpoint 目录用 `actor/1` 命名；两者是不同的计步口径，不应混为一谈。

---

## 2026-03-10: DeepScaler step-1 elapsed time measurement

### Scope

- 无代码改动。
- 基于当前运行进程启动时间与 `actor/1` checkpoint 文件时间，估算到达 step 1 的实际耗时。

### Changed files

1. `develop.md`

### Validation

- `ps -p 2971628 -o lstart=,etime=,cmd=`
- `stat -c '%y %n' /tmp/deepscaler_ckpt_20260310_022623/actor/1/_CHECKPOINT_METADATA /tmp/deepscaler_ckpt_20260310_022623/actor/1/model_params/manifest.ocdbt`
- 确认：
  - 训练进程启动时间：`2026-03-10 02:26:22 UTC`
  - `actor/1` checkpoint 文件时间：`2026-03-10 04:10:15 UTC`
  - 两者相差约 `1 小时 43 分 53 秒`

### Known risks / TODO

- 这个耗时是按 `actor/1` checkpoint 落盘时间估算的；真正“step 1 训练计算完成”的时刻可能会比写盘时间略早，但通常差距不会很大。

---

## 2026-03-10: DeepScaler checkpoint cadence and disk usage check

### Scope

- 无代码改动。
- 检查当前 DeepScaler 训练 run 的 checkpoint 保存间隔、当前 checkpoint 占用，以及磁盘剩余空间。

### Changed files

1. `develop.md`

### Validation

- `sed -n '1,140p' examples/deepscaler/run_train.sh`
- `du -sh /tmp/deepscaler_ckpt_20260310_022623`
- `du -sb /tmp/deepscaler_ckpt_20260310_022623`
- `find /tmp/deepscaler_ckpt_20260310_022623/actor -maxdepth 1 -mindepth 1 -type d -printf '%f\n' | sort -n`
- `find /tmp/deepscaler_ckpt_20260310_022623/actor/1/model_params -type f -printf '%s\n' | awk '{s+=$1} END {print s}'`
- `df -h /tmp /home /`
- 确认：
  - 当前脚本默认 `SAVE_INTERVAL_STEPS=158`，`MAX_TO_KEEP=2`。
  - 当前 run 的 checkpoint 根目录 `/tmp/deepscaler_ckpt_20260310_022623` 总占用约 `2.6G`（`2769934936` bytes）。
  - 当前 actor 目录下只有 step `1`。
  - `actor/1/model_params` 文件总和约 `2769901876` bytes，约等于 `2.58 GiB`。
  - 当前根分区剩余空间约 `21G`。

### Known risks / TODO

- `du -sh` 对 Orbax/OCDBT 目录的展示可能不如字节级统计直观；本次以 `du -sb` 和文件字节和作为更可靠口径。
- 实际单次 checkpoint 总大小会随着是否包含额外 metadata/optimizer state 略有波动，但当前 run 的 actor checkpoint 量级可按约 `2.6G` 估算。

---

## 2026-03-10: DeepScaler default checkpoint interval adjustment

### Scope

- 将 `examples/deepscaler/run_train.sh` 的默认 checkpoint 保存间隔从 `158` 调整为 `79`。
- 目标是在默认 `MAX_STEPS=315` 的配置下，训练过程中大约产生 4 次保存点。

### Changed files

1. `examples/deepscaler/run_train.sh`
2. `examples/deepscaler/run_train_dbc.sh`
3. `develop.md`

### Validation

- `sed -n '1,80p' examples/deepscaler/run_train.sh`
- `sed -n '1,80p' examples/deepscaler/run_train_dbc.sh`
- 确认：
  - `examples/deepscaler/run_train.sh` 与 `examples/deepscaler/run_train_dbc.sh` 的默认 `SAVE_INTERVAL_STEPS` 都已从 `158` 改为 `79`
  - 在 `315` step 的默认 run 下，预期保存点大致为 step `79`、`158`、`237`、`315` 附近

### Known risks / TODO

- 当前修改只影响后续新启动的 run；已经在运行中的训练进程不会动态读取这个新默认值。
- 更频繁保存会增加 I/O 和磁盘占用；按当前 actor checkpoint 约 `2.6G` 估算，需要继续关注 `/tmp` 剩余空间。
- `sed -n '1,120p' examples/deepscaler/run_eval_pass1_avg16.sh`
- 确认：
  - `math_eval_nb.py` 新增 `--seed` 参数，默认值为 `0`。
  - 每次采样使用 `sample_seed = seed + pass_idx`，因此默认行为与原来保持一致，而调用方也可以显式构造不同 seed。
  - `run_eval.sh` 新增 `EVAL_SEED` 环境变量透传到 `--seed`。
  - `run_eval_pass1_avg16.sh` 现在为第 `N` 轮设置 `EVAL_SEED=N-1`，即默认使用 seed `0..15`。

### Known risks / TODO

- `sglang-jax` 当前仍配置为 `enable_deterministic_sampling=False`，不同 seed 会提升“独立样本”语义，但不保证跨运行严格可复现。
- 这次只修正了 eval seed 语义，没有去对齐官方完整评测协议中的所有其他细节（例如长度预算、模型版本、backend 差异）。

---

## 2026-03-09: DeepScaler cross-batch reward feasibility review

### Scope

- 无代码改动。
- 审阅 `examples/deepscaler/` 当前训练链路，确认 `num_generations=2` 时 reward/advantage 的计算位置与形态，并评估是否适合增加 cross-batch reward / advantage 分支。

### Changed files

1. `develop.md`

### Validation

- `nl -ba examples/deepscaler/train_deepscaler_nb.py | sed -n '980,1085p'`
- `nl -ba examples/deepscaler/train_deepscaler_nb.py | sed -n '60,140p'`
- `nl -ba examples/deepscaler/train_deepscaler_nb.py | sed -n '540,770p'`
- `nl -ba examples/deepscaler/run_train.sh | sed -n '1,220p'`
- `nl -ba tunix/rl/experimental/agentic_grpo_learner.py | sed -n '1,620p'`
- `nl -ba tunix/rl/experimental/agentic_rl_learner.py | sed -n '1,1100p'`
- `nl -ba tunix/utils/math_rewards.py | sed -n '1,260p'`
- `nl -ba tunix/rl/algorithm_config.py | sed -n '1,180p'`
- `nl -ba tunix/rl/function_registry.py | sed -n '1,260p'`
- 确认：
  - DeepScaler 训练入口当前使用的是 `tunix/rl/experimental/agentic_grpo_learner.py`，不是主线 `tunix/rl/grpo/grpo_learner.py`。
  - `math_reward` 是按 completion 独立计算的 0/1 标量奖励。
  - 当前 `agentic_grpo` advantage 仍是严格按单个 prompt 的 `num_generations` 分组做均值/标准差归一化，没有跨 prompt 统计。
  - `examples/deepscaler/run_train.sh` 默认开启 `--enable-rollout-fast-path`，因此在 fast-path 下天然存在一个 `rollout_prompt_batch_size` 级别的跨 prompt 窗口，可作为未来 cross-batch 分支的最小接入点。

### Known risks / TODO

- 若直接把不同 prompt 的 reward 混到同一个 baseline/std 中，算法语义会从“group-relative”偏移到“batch-relative”；对难度分布不均的数据会引入偏差。
- 更稳妥的做法是优先考虑“per-prompt center + cross-batch scale”这类分支，而不是直接用全局 batch mean 替代 group mean。
- 当前未做实现与跑数，结论仅覆盖代码可接入性与训练信号形态，不代表该方案一定优于调 `beta`、长度约束或 reward 设计。

---

## 2026-03-09: DeepScaler cross-batch advantage explanation

### Scope

- 无代码改动。
- 进一步解释 DeepScaler 在 `num_generations=2`、二值数学 reward 下，保守版与激进版 cross-batch advantage 的区别、收益与风险。

### Changed files

1. `develop.md`

### Validation

- 复用上一条审阅结论，无新增代码执行。
- 关键依据：
  - `tunix/rl/experimental/agentic_grpo_learner.py`
  - `tunix/rl/experimental/agentic_rl_learner.py`
  - `tunix/utils/math_rewards.py`
- 确认：
  - 当前 raw reward 仍是逐 completion 的 `0/1`。
  - 讨论对象是 advantage 的 baseline / scale 设计，而不是修改 reward 定义本身。

### Known risks / TODO

- 保守版主要解决的是 `G=2` 下标准差估计太跳，不解决 `[1,1]` / `[0,0]` 两类组 advantage 为零的问题。
- 激进版能让更多样本带梯度，但更容易把 prompt 难度差异折叠进 advantage，偏离原始 GRPO 的相对比较语义。

---

## 2026-03-09: DeepScaler cross-batch memory impact clarification

### Scope

- 无代码改动。
- 结合当前 DeepScaler fast-path 训练实现，说明为什么把 `num_generations` 从 `2` 提到 `4` 容易 OOM，而 cross-batch advantage 方案在正确实现下通常不会触发同级别显存增长。

### Changed files

1. `develop.md`

### Validation

- `nl -ba tunix/rl/experimental/agentic_rl_learner.py | sed -n '224,324p'`
- `nl -ba tunix/rl/experimental/agentic_grpo_learner.py | sed -n '282,430p'`
- `nl -ba tunix/rl/experimental/agentic_rl_learner.py | sed -n '820,910p'`
- 确认：
  - fast-path rollout 一次会生成 `rollout_prompt_batch_size * num_generations` 条 completion，`num_generations` 直接放大 rollout 侧工作集。
  - 训练消费阶段会按 `train_micro_batch_size * num_generations` 收集样本，再拼成一个 `merged_train_micro_batch` 送入 actor update，`num_generations` 直接放大训练侧 token batch。
  - 若 cross-batch 只额外缓存 reward / completion-level 统计量，而不把更多 prompt 的 token 序列并进单次 actor/ref 前向，则显存主路径不变。

### Known risks / TODO

- 如果实现时为了做 cross-batch 统计而把多个 prompt group 的 `prompt_ids` / `completion_ids` / `logps` 合并后再统一前向，仍然可能 OOM。
- 因此实现上应优先使用“小窗口标量统计 + 原始 group 粒度发射 train example”的方式，避免把 cross-batch 设计误写成更大的 token batch。

---

## 2026-03-09: DeepScaler `num_generations=4` no-OOM feasibility review

### Scope

- 无代码改动。
- 结合当前 DeepScaler fast-path 训练实现，分析把 `num_generations` 从 `2` 提到 `4` 时，哪些参数能真实降低 actor / rollout 显存占用，哪些参数不会改变 OOM 主因。

### Changed files

1. `develop.md`

### Validation

- `rg -n "def update_actor|gradient_accumulation_steps|train_micro_batch_size|mini_batch_size|rollout_micro_batch_size|compute_logps_micro_batch_size" tunix -g '!**/__pycache__/**'`
- `nl -ba tunix/rl/experimental/agentic_rl_learner.py | sed -n '224,324p'`
- `nl -ba tunix/rl/experimental/agentic_rl_learner.py | sed -n '820,910p'`
- `nl -ba tunix/rl/experimental/agentic_grpo_learner.py | sed -n '282,430p'`
- `nl -ba tunix/rl/rl_cluster.py | sed -n '84,150p'`
- `nl -ba tunix/sft/peft_trainer.py | sed -n '180,230p'`
- `nl -ba tunix/sft/peft_trainer.py | sed -n '560,705p'`
- 确认：
  - RL 训练里的梯度累积由 `mini_batch_size // train_micro_batch_size` 自动推导。
  - fast-path rollout 的一次生成规模是 `rollout_prompt_batch_size * num_generations`。
  - actor 训练侧一次送入 train step 的样本数是 `train_micro_batch_size * num_generations`。
  - 因此要让 `num_generations=4` 不 OOM，优先要缩的是这两个乘积，而不是只改逻辑层统计。

### Known risks / TODO

- 当前 `examples/deepscaler/train_deepscaler_nb.py` 在 agentic fast-path 下把 `_rollout_micro_batch_size` 和 `_compute_logps_micro_batch_size` 固定成 `1`，因此额外调这两个值对当前路径帮助有限。
- 如果 `num_generations=4` 后 completion 长度也变长，即使把 `train_micro_batch_size` / `rollout_prompt_batch_size` 降低，仍可能因长序列导致 compile 或 runtime OOM。

---

## 2026-03-09: DeepScaler actor-side chunking explanation

### Scope

- 无代码改动。
- 进一步解释在保持 `num_generations=4` 语义不变的前提下，为什么“actor-side generation chunking / sequence microbatching”能比单纯调参更稳地降低 OOM 风险。

### Changed files

1. `develop.md`

### Validation

- 复用前一条关于 DeepScaler fast-path 训练路径的代码审阅结果，无新增代码执行。
- 关键依据：
  - `tunix/rl/experimental/agentic_rl_learner.py`
  - `tunix/rl/experimental/agentic_grpo_learner.py`
  - `tunix/sft/peft_trainer.py`
- 确认：
  - 当前实现先对一个 prompt 的 `num_generations` 条 completion 算完 reward/advantage，再把这些序列直接拼成一个 `merged_train_micro_batch` 做单次 actor update。
  - 更稳的降内存思路不是减少逻辑组大小，而是把同一组里的多条 completion 分几次前向/反向，再通过现有梯度累积维持等价更新。

### Known risks / TODO

- 这种改法会增加 wall-clock time，因为同一逻辑更新被拆成更多次前向/反向。
- 若实现时没有正确保留“4 条 completion 共用同一组 reward/advantage 统计”，就会把 `num_generations=4` 退化成语义不同的训练。

---

## 2026-03-10: DeepScaler actor-side chunking hyperparameter count clarification

### Scope

- 无代码改动。
- 说明若为 DeepScaler `num_generations=4` 增加 actor-side generation chunking，最小实现需要新增多少超参数，以及哪些参数可以保持内部常量而不暴露给用户。

### Changed files

1. `develop.md`

### Validation

- 无新增代码执行。
- 复用前序对 `tunix/rl/experimental/agentic_rl_learner.py`、`tunix/rl/experimental/agentic_grpo_learner.py`、`tunix/sft/peft_trainer.py` 的审阅结论。

### Known risks / TODO

- 如果后续把过多调度细节都暴露成 CLI，会增加使用复杂度并抬高误配风险。
- 更合适的做法通常是只暴露 1 个主开关或 1 个 chunk 大小参数，其余行为由代码按 `num_generations` 和现有 batch 参数自动推导。

---

## 2026-03-10: DeepScaler actor-side generation chunking for `num_generations=4`

### Scope

- 为 `examples/deepscaler` 增加可选的 actor-side generation chunking。
- 保持 reward / advantage 仍按完整 `num_generations` 分组计算，只在 actor 训练更新阶段按更小的 completion chunk 分批送入前向/反向。
- 同步放大 actor trainer 的梯度累积步数与 weight sync 计数，避免 chunking 改变 optimizer step 频率。

### Changed files

1. `tunix/rl/experimental/agentic_rl_learner.py`
2. `tunix/rl/rl_cluster.py`
3. `examples/deepscaler/train_deepscaler_nb.py`
4. `examples/deepscaler/run_train.sh`
5. `examples/deepscaler/README.md`
6. `develop.md`

### Validation

- `python -m py_compile examples/deepscaler/train_deepscaler_nb.py tunix/rl/experimental/agentic_rl_learner.py tunix/rl/rl_cluster.py`
- `bash -n examples/deepscaler/run_train.sh`
- `source .venv_sglang312/bin/activate && python examples/deepscaler/train_deepscaler_nb.py --help | rg -n "actor-generation-chunk-size|num-generations|rollout-prompt-batch-size"`
- 确认：
  - 新参数 `--actor-generation-chunk-size` 已出现在 DeepScaler CLI help 中。
  - `agentic` 训练循环会把每个 prompt micro-batch 按 `actor_generation_chunk_size` 切成多个 actor train batch。
  - `RLCluster` 会在 actor trainer 初始化时按 chunk 因子放大 `gradient_accumulation_steps`，只影响 actor 分支，不改 critic / baseline 路径。
  - `run_train.sh` 已支持通过环境变量 `ACTOR_GENERATION_CHUNK_SIZE` 传递该新参数。

### Known risks / TODO

- 这次只做了静态验证，没有在当前机器上跑完整 `num_generations=4` 训练，因此还不能宣称已实测消除所有 OOM。
- 若 rollout 侧仍然 OOM，仍需同时降低 `ROLLOUT_PROMPT_BATCH_SIZE`；actor-side chunking 只缓解 actor 训练峰值。
- 当前实现要求 `actor_generation_chunk_size` 必须整除 `num_generations`，这是为了保持 chunk 形状稳定并避免额外 JIT 形状分叉。

---

## 2026-03-10: DeepScaler `G=4` chunking smoke-test status clarification

### Scope

- 无代码改动。
- 回答本次 actor-side chunking 改动是否已经实际跑过 smoke test，并记录当前最接近真实运行态的验证进度。

### Changed files

1. `develop.md`

### Validation

- 运行：
  - `source .venv_sglang312/bin/activate && RUN_TS=$(date +%Y%m%d_%H%M%S) CHECKPOINT_DIR=/tmp/deepscaler_ckpt_${RUN_TS} METRICS_LOG_DIR=/tmp/deepscaler_tb_${RUN_TS} NUM_GENERATIONS=4 ACTOR_GENERATION_CHUNK_SIZE=2 ROLLOUT_PROMPT_BATCH_SIZE=2 ./examples/deepscaler/run_train.sh --smoke-test --rollout-engine sglang_jax --rollout-tp 2`
- 观测到：
  - 启动日志打印了 `actor_generation_chunk_size=2` 与 `actor_grad_acc_factor=2`
  - 数据预处理完成
  - `sglang_jax` 的 extend/decode precompile 完成
  - 进度条进入 `Actor Training: 0%|...| 0/315`
- 后续处理：
  - 未等待该 smoke test 完整收尾；在确认新参数链路已进入真实 actor training 入口后停止继续等待
  - 运行目录已创建：`/tmp/deepscaler_ckpt_20260310_012727`、`/tmp/deepscaler_tb_20260310_012727`

### Known risks / TODO

- 这说明“参数解析 -> rollout precompile -> actor training 入口”是通的，但还不等于完整 smoke test 成功退出。
- 若要把结论升级成“smoke test passed”，还需要再跑一次并等待完整退出码与首步/收尾日志。

---

## 2026-03-07: DeepScaler eval seed flow clarification

### Scope

- 无代码改动。
- 说明 `run_eval_pass1_avg16.sh` 当前评测链路里 seed 的实际来源，以及 `run_idx` 为什么尚未参与采样 seed。

### Changed files

1. `develop.md`

### Validation

- `nl -ba examples/deepscaler/run_eval_pass1_avg16.sh | sed -n '24,40p'`
- `nl -ba examples/deepscaler/run_eval.sh | sed -n '31,46p'`
- `nl -ba examples/deepscaler/math_eval_nb.py | sed -n '501,509p'`
- `nl -ba tunix/generate/sampler.py | sed -n '719,723p'`
- `nl -ba tunix/generate/sglang_jax_sampler.py | sed -n '243,252p'`
- 确认：
  - wrapper 里的 `run_idx` 当前只用于循环轮次、日志文件名和日志输出。
  - `run_eval.sh` 没有单独的 seed 参数透传。
  - `math_eval_nb.py` 里实际采样 seed 来自 `pass_idx`。
  - 当 `EVAL_NUM_PASSES=1` 时，`pass_idx` 恒为 `0`，因此当前每轮实际传给采样器的 seed 都是 `0`。

### Known risks / TODO

- 当前 wrapper 的“16 次平均”仍未显式构造 16 个不同 seed；若需要严格独立采样，应新增 seed 参数并将 `run_idx` 接入该参数。

---

## 2026-03-07: DeepScaler eval wrapper switched to sglang-jax

### Scope

- 将 `examples/deepscaler/run_eval_pass1_avg16.sh` 固定切换到 `sglang-jax` 采样 backend。
- 在 wrapper 日志和最终汇总中输出所用 sampler，避免误读评测口径。

### Changed files

1. `examples/deepscaler/run_eval_pass1_avg16.sh`
2. `develop.md`

### Validation

- `sed -n '1,120p' examples/deepscaler/run_eval_pass1_avg16.sh`
- `bash -n examples/deepscaler/run_eval_pass1_avg16.sh`
- 确认 wrapper 调用 `run_eval.sh` 时固定追加 `--sampler-type sglang-jax`。
- 确认开始日志、结束日志和最终汇总都会显示 `sampler=sglang-jax` / `Sampler: sglang-jax`。

### Known risks / TODO

- 这次修改只切换了 sampler backend，没有显式为每轮 run 注入不同 seed；“16 次独立采样平均”的语义仍不严格。
- 当前 `math_eval_nb.py` 中 `sglang-jax` 配置显式设置 `enable_deterministic_sampling=False`，因此结果可能比 `vanilla` 更容易出现 run-to-run 波动，但这不等价于严格受控的 16 个不同随机 seed。
- 运行该 wrapper 依赖 `sgl_jax` 及其运行时环境可用；若环境缺失，评测会直接失败。

---

## 2026-03-07: DeepScaler repeated-seed determinism clarification

### Scope

- 无代码改动。
- 核对 `run_eval_pass1_avg16.sh` 在默认 `vanilla` 采样 backend 下是否会因固定 `seed=0` 而得到重复结果。

### Changed files

1. `develop.md`

### Validation

- `nl -ba examples/deepscaler/run_eval_pass1_avg16.sh | sed -n '1,120p'`
- `nl -ba examples/deepscaler/math_eval_nb.py | sed -n '495,510p'`
- `nl -ba tunix/generate/sampler.py | sed -n '632,740p'`
- `nl -ba tunix/generate/sampler.py | sed -n '436,452p'`
- `nl -ba tunix/generate/sglang_jax_sampler.py | sed -n '202,255p'`
- `rg -n "sampler_type|vanilla|sglang-jax" examples/deepscaler/math_eval_nb.py`
- 确认：
  - `run_eval_pass1_avg16.sh` 每轮都固定 `EVAL_NUM_PASSES=1`。
  - `math_eval_nb.py` 在 `num_passes=1` 时每轮都用 `seed=0`。
  - 默认 `sampler_type` 为 `vanilla`。
  - `vanilla` 采样器会将整数 seed 转成 `jax.random.PRNGKey(seed)`，并在每个 decoding step 通过 `jax.random.fold_in(sampler_state.seed, decoding_step)` 取样，因此相同模型、相同输入、相同 seed 下属于确定性采样路径。

### Known risks / TODO

- 若调用方改成 `sglang-jax` 或其他 backend，或底层运行时存在非确定性，重复运行结果可能不完全一致。
- 当前结论基于代码路径推断，未在本机对完整大模型评测做 16 次重复实测。

---

## 2026-03-07: DeepScaleR baseline metric interpretation follow-up

### Scope

- 无代码改动。
- 继续核对官方 `22.9%` 与 `28.8%` 的含义差异，确认二者不应被视为“同一模型同一评测预算下仅因 8K/长上下文不同而严格一一对应”的公开结论。

### Changed files

1. `develop.md`

### Validation

- 查阅官方模型卡：
  - `https://huggingface.co/agentica-org/DeepScaleR-1.5B-Preview`
- 查阅官方讨论：
  - `https://huggingface.co/agentica-org/DeepScaleR-1.5B-Preview/discussions/13`
- 复核本地评测脚本：
  - `nl -ba examples/deepscaler/run_eval.sh | sed -n '1,120p'`
  - `nl -ba examples/deepscaler/run_eval_pass1_avg16.sh | sed -n '1,120p'`
- 确认：
  - 模型卡公开给出 `22.9% -> 33%` 的描述仅标注为 `Initial 8K Context (0-1040 steps)` 训练曲线阶段。
  - 模型卡公开给出 `28.8%` 时仅标注为汇总评测表中的 `DeepSeek-R1-Distill-Qwen-1.5B`，并说明该表为 `Pass@1 accuracy averaged over 16 samples for each problem`。
  - 官方讨论中作者建议复现其公开结果时使用 `max length 2**15, temperature 0.6, top_p 0.95`，这说明公开表分数更接近长推理预算评测，而不是本地 `run_eval.sh` 当前默认的 `8192` 生成上限。

### Known risks / TODO

- 官方公开材料没有把 `22.9%` 与 `28.8%` 的评测脚本、采样次数、长度限制逐项并排写清，因此两者差异来源只能做有限推断，不能当成官方明示结论。

---

## 2026-03-07: DeepScaleR 22.9 vs 28.8 vs 43.1 metric mapping clarification

### Scope

- 无代码改动。
- 进一步核对 DeepScaleR 官方公开数字 `22.9%`、`28.8%`、`33%`、`43.1%` 各自对应的模型/训练阶段，并与本仓库默认评测脚本的默认模型和参数做映射。

### Changed files

1. `develop.md`

### Validation

- `nl -ba examples/deepscaler/run_eval.sh | sed -n '1,120p'`
- `nl -ba examples/deepscaler/run_eval_pass1_avg16.sh | sed -n '1,120p'`
- `nl -ba examples/deepscaler/math_eval_nb.py | sed -n '420,520p'`
- 查阅官方 Hugging Face 模型卡与讨论：
  - `https://huggingface.co/agentica-org/DeepScaleR-1.5B-Preview`
  - `https://huggingface.co/agentica-org/DeepScaleR-1.5B-Preview/discussions/13`
- 确认：
  - `22.9% -> 33%` 对应的是官方 RL 训练的 `Initial 8K Context (0-1040 steps)` 阶段内，同一训练过程从早期到后期的提升，并非默认基座模型分数。
  - `28.8%` 对应官方表格中的基座模型 `DeepSeek-R1-Distill-Qwen-1.5B`。
  - `43.1%` 对应最终公开模型 `DeepScaleR-1.5B-Preview`。
  - 本地 `run_eval.sh` 默认模型仍是 `DeepSeek-R1-Distill-Qwen-1.5B`，不是官方 8K 阶段中间 checkpoint，也不是最终 DeepScaleR preview checkpoint。

### Known risks / TODO

- 即使切换到相同模型，若评测采样实现与官方“多次独立 pass@1 取平均”不一致，结果仍可能与官方数字有系统偏差。

---

## 2026-03-07: DeepScaleR official eval comparison clarification

### Scope

- 无代码改动。
- 核对 DeepScaleR 官方公开评测口径，并与仓库内 `examples/deepscaler/run_eval_pass1_avg16.sh` / `examples/deepscaler/eval_all.sh` 的实现语义做对比。

### Changed files

1. `develop.md`

### Validation

- `nl -ba examples/deepscaler/run_eval.sh | sed -n '1,120p'`
- `nl -ba examples/deepscaler/run_eval_pass1_avg16.sh | sed -n '1,120p'`
- `nl -ba examples/deepscaler/math_eval_nb.py | sed -n '420,548p'`
- `nl -ba examples/deepscaler/eval_all.sh | sed -n '1,120p'`
- 查阅官方 Hugging Face 模型卡与项目博客：
  - `https://huggingface.co/agentica-org/DeepScaleR-1.5B-Preview`
  - `https://pretty-radio-b75.notion.site/DeepScaleR-Surpassing-O1-Preview-with-a-1-5B-Model-by-Scaling-RL-19681902c1468005bed8ca303013a4e2`
- 确认官方模型卡写明：
  - 最终 `DeepScaleR-1.5B-Preview` 在 AIME 2024 上为 `43.1%`
  - 基座 `DeepSeek-R1-Distill-Qwen-1.5B` 为 `28.8%`
  - 指标口径为 `Pass@1 accuracy averaged over 16 samples for each problem`
  - 8K 上下文训练阶段写明 `22.9% -> 33% Pass@1 on AIME 2024`
- 确认本地 `run_eval_pass1_avg16.sh` 默认沿用 `run_eval.sh` 的基座模型 `DeepSeek-R1-Distill-Qwen-1.5B`，并非默认评测 `DeepScaleR-1.5B-Preview`。
- 确认本地 `run_eval_pass1_avg16.sh` 每轮都强制 `EVAL_NUM_PASSES=1`，而 `math_eval_nb.py` 在 `num_passes=1` 时固定使用 `seed=0`，因此“16 次平均”未显式引入 16 个不同采样 seed。

### Known risks / TODO

- 如果底层采样器在相同 seed 下仍存在非确定性，`run_eval_pass1_avg16.sh` 可能仍会出现轻微波动；但从实现看，它并没有显式构造官方口径所需的 16 个不同样本。
- 官方 8K 数字来自训练阶段曲线描述，不应直接等同于“最终公开模型在本仓库 `8192` 生成上限配置下的可复现分数”。

---

## 2026-03-07: DeepScaler pass1_avg16 wrapper clarification

### Scope

- 无代码改动。
- 复核 `examples/deepscaler/run_eval_pass1_avg16.sh` 的评测语义，确认它是否等价于 `pass@1` 独立运行 16 次后取平均。

### Changed files

1. `develop.md`

### Validation

- `nl -ba examples/deepscaler/run_eval_pass1_avg16.sh | sed -n '1,120p'`
- 确认默认 `NUM_RUNS="${NUM_RUNS:-16}"`。
- 确认脚本在每轮强制设置 `EVAL_NUM_PASSES=1` 后调用 `run_eval.sh`。
- 确认脚本逐轮解析 `Correct:` 与 `Accuracy:`，并在结束时输出 `Metric: Pass@1 averaged over ${completed_runs} independent runs`。

### Known risks / TODO

- 汇总逻辑依赖当前评测输出中的 `Correct:` 和 `Accuracy:` 固定文本；若输出格式变更，脚本解析会失效。

---

## 2026-03-07: DeepScaler eval semantics clarification only

### Scope

- 无代码改动。
- 核对 `examples/deepscaler/run_eval.sh`、`examples/deepscaler/math_eval_nb.py` 与 `examples/deepscaler/run_eval_pass1_avg16.sh` 的评测语义，确认 `pass@1` 与 `16` 的含义。

### Changed files

1. `develop.md`

### Validation

- `sed -n '1,220p' examples/deepscaler/run_eval.sh`
- `sed -n '430,640p' examples/deepscaler/math_eval_nb.py`
- `sed -n '1,260p' examples/deepscaler/run_eval_pass1_avg16.sh`
- 确认 `run_eval.sh` 默认 `EVAL_NUM_PASSES="${EVAL_NUM_PASSES:-1}"`，即默认单次采样评测。
- 确认 `math_eval_nb.py` 对每道题执行 `num_passes` 次生成，并在任一次回答正确时将该题记为正确；这是单次评测内的 pass@k 语义，不是多次独立运行求平均。
- 确认 `run_eval_pass1_avg16.sh` 才是固定 `EVAL_NUM_PASSES=1` 并默认独立运行 `16` 次后汇总平均结果的脚本。

### Known risks / TODO

- 结论依赖当前脚本实现；如果后续评测脚本输出格式或 `num_passes` 逻辑变化，需要重新核对。

---

## 2026-03-06: DeepScaler eval default model switch

### Scope

- Switched the default evaluation model in `examples/deepscaler/run_eval.sh` from DeepScaleR preview to DeepSeek R1 Distill Qwen 1.5B.
- Changed the default evaluation `num_passes` in `examples/deepscaler/run_eval.sh` from `16` to `1`.
- Changed the default evaluation `max_generation_steps` in `examples/deepscaler/run_eval.sh` from `32768` to `8192`.
- Added a new wrapper script to run pass@1 evaluation 16 times and report the average over runs.
- Made the averaging wrapper tolerate environments without `rg` by falling back to `grep`.

### Changed files

1. `examples/deepscaler/run_eval.sh`
2. `examples/deepscaler/run_eval_pass1_avg16.sh`
3. `develop.md`

### Validation

- `sed -n '1,40p' examples/deepscaler/run_eval.sh`
- `bash -n examples/deepscaler/run_eval.sh`
- `bash -n examples/deepscaler/run_eval_pass1_avg16.sh`
- Confirmed default values now point to:
  - `deepseek-ai/DeepSeek-R1-Distill-Qwen-1.5B`
  - local HF cache snapshot `models--deepseek-ai--DeepSeek-R1-Distill-Qwen-1.5B/...`
- Confirmed `EVAL_NUM_PASSES="${EVAL_NUM_PASSES:-1}"`.
- Confirmed `EVAL_MAX_GENERATION_STEPS="${EVAL_MAX_GENERATION_STEPS:-8192}"`.
- Confirmed the new wrapper forces `EVAL_NUM_PASSES=1`, runs `NUM_RUNS` times (default `16`), and parses `Correct:` / `Accuracy:` lines from each run log.
- Confirmed the wrapper now uses `rg` if available and falls back to `grep` otherwise.

### Known risks / TODO

- This only changes the default model selection for `run_eval.sh`; callers that explicitly set `MODEL_PATH` or `MODEL_VERSION` are unchanged.
- This only changes the default `num_passes`; callers that explicitly set `EVAL_NUM_PASSES` are unchanged.
- This only changes the default `max_generation_steps`; callers that explicitly set `EVAL_MAX_GENERATION_STEPS` are unchanged.
- The averaging wrapper assumes each run finishes with `Correct:` and `Accuracy:` summary lines; if the Python evaluator output format changes, parsing will break.
- `grep` fallback matches the current fixed summary lines; if those labels change, parsing still breaks.
- The default local snapshot path is machine-specific and will fail on hosts where that HF cache entry does not exist.

---

## 2026-03-04: DeepScaler rollout backend integration + sglang_jax stability work

### Scope

- Added rollout backend selection for DeepScaler training (`vanilla`, `vllm`, `sglang_jax`).
- Added sglang_jax rollout support and stability guards.
- Added configurable GRPO rollout orchestration concurrency for `sglang_jax` with safe default.
- Added runnable command documentation and troubleshooting notes.

### Key behavior changes

- `run_train.sh` now supports non-vanilla rollout engines through `train_deepscaler_nb.py` CLI.
- `run_train.sh` now passes `--grpo-max-concurrency`, defaulting to `1` via env var `GRPO_MAX_CONCURRENCY`.
- `sglang_jax` rollout remains conservative by default (sequential episodes + concurrency 1) for stability.

### Changed files

1. `examples/deepscaler/train_deepscaler_nb.py`
2. `examples/deepscaler/run_train.sh`
3. `examples/deepscaler/README.md`
4. `tunix/generate/sglang_jax_sampler.py`
5. `tunix/rl/agentic/pipeline/rollout_orchestrator.py`
6. `tunix/rl/experimental/agentic_rl_learner.py`
7. `tunix/rl/rollout/sglang_jax_rollout.py`

### Detailed change notes

#### 1) `examples/deepscaler/train_deepscaler_nb.py`

- Added rollout-engine CLI surface:
  - `--rollout-engine {vanilla,vllm,sglang_jax,sglang-jax}`
  - `--rollout-model-source`
  - backend-specific flags for vLLM and sglang-jax
- Added helper utilities:
  - rollout engine normalization
  - rollout model source resolution
  - rollout mesh building (separate from training mesh for sglang_jax)
- Added non-vanilla preflight checks:
  - dependency presence (`vllm`, `sgl_jax`)
  - rollout arg sanity checks
  - rollout model source path/repo validation
- Replaced hardcoded rollout config with per-engine `_build_rollout_config(...)`.
- Role mesh now uses:
  - actor/reference -> training mesh
  - rollout -> rollout mesh
- Added `--grpo-max-concurrency`:
  - validation: must be positive integer if set
  - applied to `sglang_jax` path
  - default remains `1` for `sglang_jax` when unset

#### 2) `examples/deepscaler/run_train.sh`

- Added:
  - `GRPO_MAX_CONCURRENCY="${GRPO_MAX_CONCURRENCY:-1}"`
- Added passthrough:
  - `--grpo-max-concurrency "$GRPO_MAX_CONCURRENCY"`

#### 3) `examples/deepscaler/README.md`

- Added rollout backend usage section and env notes.
- Added reproducible commands:
  - vanilla smoke
  - sglang_jax smoke (`--rollout-tp 2`)
  - sglang_jax non-smoke
- Added low-memory fallback profile for `RESOURCE_EXHAUSTED`.
- Added first-step probe command.
- Added disk cleanup note for checkpoint failures (`No space left on device`).
- Added note for overriding default GRPO concurrency via env var.

#### 4) `tunix/generate/sglang_jax_sampler.py`

- Added engine args change to reduce instability:
  - `disable_overlap_schedule=True`

#### 5) `tunix/rl/agentic/pipeline/rollout_orchestrator.py`

- Added `run_episodes_sequentially` option.
- Supports sequential per-pair episode execution mode.

#### 6) `tunix/rl/experimental/agentic_rl_learner.py`

- Enabled `run_episodes_sequentially` only for `sglang_jax`.

#### 7) `tunix/rl/rollout/sglang_jax_rollout.py`

- Updated sync behavior to only sync `nnx.Param` state.

### Runtime validations performed

- CLI/parse/compile checks:
  - `python examples/deepscaler/train_deepscaler_nb.py --help`
  - `./examples/deepscaler/run_train.sh --help`
  - `python -m py_compile examples/deepscaler/train_deepscaler_nb.py`
- Dependency preflight checks verified:
  - `--rollout-engine vllm` fails early if `vllm` missing
  - `--rollout-engine sglang_jax` fails early if `sgl_jax` missing
- Alias check verified:
  - `--rollout-engine sglang-jax`
- Training smoke validation:
  - vanilla smoke path: success
  - sglang_jax smoke path: success
- Non-smoke experiments:
  - Reached training loop on sglang_jax path
  - Encountered/mitigated infra/runtime issues (see below)

### Observed runtime issues and mitigations

1. TPU metadata access failures in sandboxed run  
   - Symptom: repeated `Failed to get TPU metadata (tpu-env)`  
   - Mitigation: rerun outside sandbox restrictions.

2. Checkpoint finalize failure due to disk exhaustion  
   - Symptom: `No space left on device` during Orbax write  
   - Mitigation: cleaned old `/tmp/deepscaler_ckpt_*` directories.

3. Occasional sglang_jax SIGTERM during precompile  
   - Symptom: process received SIGTERM in decode precompile stage  
   - Mitigation: rerun; observed successful completion on retry.

4. Non-smoke default profile OOM (`jit__train_step`)  
   - Symptom: attempted reserve ~81G with ~66.95G available  
   - Mitigation: use lower-memory run profile:
     - `--max-prompt-length 1024`
     - `--total-generation-steps 512` (or controlled increase)
     - `--batch-size 8 --mini-batch-size 8 --train-micro-batch-size 1`

### Commit reference

- Pushed commit: `b5be7bf`
- Branch: `my-changes`
- Remote: `origin` (`yangziao56/tunix`)

---

## 2026-03-04: Fix empty-pytree offload crash in RL memory-kind transfer

### Scope

- Fixed crash when rollout model variables pytree is empty and offload/load path
  tries to infer memory kind.

### Root cause

- In `tunix/rl/utils.py::put_params_on_memory_kind`, code computed:
  - `original_shardings = jax.tree.map(lambda x: x.sharding, params)`
  - then `tree_reduce(operator.or_, ...)`
- For empty pytrees, `tree_reduce` raised:
  - `TypeError: reduce() of empty iterable with no initial value`

### Fix

- Added early return guard for empty `original_shardings` leaves:
  - if no leaves, log and return original params without transfer.

### Changed files

1. `tunix/rl/utils.py`

### Validation

- `python -m py_compile tunix/rl/utils.py`
- Runtime check in `.venv_sglang312`:
  - `put_params_on_memory_kind({}, 'device')` -> OK
  - `put_params_on_memory_kind({}, 'pinned_host')` -> OK

### Risk

- Minimal/low risk: behavior changes only for empty pytrees.
- Non-empty parameter trees keep previous logic unchanged.

---

## 2026-03-04: DeepScaler dtype controls (train + reward/advantage + sglang_jax rollout)

### Scope

- Added configurable dtype controls for DeepScaler training instead of fixed FP32-only behavior.
- Added a single reward/advantage dtype switch (one parameter, not separate reward/advantage flags).
- Added sglang_jax rollout dtype and KV-cache dtype controls with safe defaults and alias support.

### Changed files

1. `examples/deepscaler/run_train.sh`
2. `examples/deepscaler/train_deepscaler_nb.py`
3. `tunix/rl/experimental/agentic_grpo_learner.py`
4. `tunix/rl/rollout/base_rollout.py`
5. `tunix/rl/rollout/sglang_jax_rollout.py`
6. `tunix/generate/sglang_jax_sampler.py`

### Key behavior changes

- `run_train.sh` adds env-based defaults and passthrough:
  - `TRAIN_DTYPE` (default `bf16`, options `fp32|bf16`)
  - `REWARD_ADVANTAGE_DTYPE` (default `bf16`, options `fp32|bf16`)
  - `ROLLOUT_SGLANG_JAX_DTYPE` (default `auto`, supports `float32|bfloat16|float16|half|float|fp32|bf16`)
  - `ROLLOUT_SGLANG_JAX_KV_CACHE_DTYPE` (default `auto`, supports `bf16|fp8_e5m2|fp8_e4m3`)
- `train_deepscaler_nb.py`:
  - new CLI flags for the four dtype knobs above
  - normalization/validation helpers for sglang_jax dtype arguments
  - model load dtype now follows `--train-dtype` instead of hardcoded `jnp.float32`
  - exports `TUNIX_REWARD_ADVANTAGE_DTYPE` for learner-side reward/advantage casting
- GRPO learner path now optionally casts rewards and advantages via `TUNIX_REWARD_ADVANTAGE_DTYPE`.
- sglang_jax rollout config path now forwards `dtype` and `kv_cache_dtype` to sampler engine args.

### Validation

- Syntax/compile check:
  - `python -m py_compile examples/deepscaler/train_deepscaler_nb.py`
- CLI surface check:
  - `python examples/deepscaler/train_deepscaler_nb.py --help`
  - `./examples/deepscaler/run_train.sh --help`
- Static verification by diff inspection:
  - confirmed single reward/advantage dtype switch (`--reward-advantage-dtype`)
  - confirmed rollout dtype knobs are passed end-to-end into `SglangJaxConfig`

### Known risks / TODO

- Runtime numerics differ when using `bf16` vs `fp32`; this is expected and workload-dependent.
- `--rollout-sglang-jax-kv-cache-dtype float32` remains unsupported by sglang_jax API surface (no change).
- End-to-end long-run training validation for all dtype combinations is still pending.

---

## 2026-03-04: DeepScaler add configurable CPU offload switch

### Scope

- Added explicit `offload_to_cpu` switch for DeepScaler training flow.
- Kept default behavior unchanged (`offload_to_cpu=False`).
- Exposed shell-level env toggle in `run_train.sh` for easy use.

### Changed files

1. `examples/deepscaler/train_deepscaler_nb.py`
2. `examples/deepscaler/run_train.sh`

### Key behavior changes

- New CLI in training entry:
  - `--offload-to-cpu` / `--no-offload-to-cpu`
  - default: `--no-offload-to-cpu`
- `ClusterConfig.offload_to_cpu` is now wired to CLI argument (previously hardcoded `False`).
- `run_train.sh` now supports:
  - `OFFLOAD_TO_CPU=true|false` (default `false`)
  - auto-maps env to the corresponding boolean flag.

### Validation

- `python -m py_compile examples/deepscaler/train_deepscaler_nb.py`
- `python examples/deepscaler/train_deepscaler_nb.py --help`
- `bash examples/deepscaler/run_train.sh --help`

### Known risks / TODO

- Enabling CPU offload may reduce throughput due to host-device transfer overhead.
- Memory-pressure relief depends on workload shape and rollout backend.

---

## 2026-03-04: run_train.sh expose batch-size env knobs

### Scope

- Added batch-related env knobs to `run_train.sh` for easier shell-level tuning.
- Restored `OFFLOAD_TO_CPU` default in `run_train.sh` to `false` to match documented and CLI default behavior.

### Changed files

1. `examples/deepscaler/run_train.sh`

### Key behavior changes

- New env vars in shell entrypoint:
  - `BATCH_SIZE` (default `32`) -> `--batch-size`
  - `MINI_BATCH_SIZE` (default `32`) -> `--mini-batch-size`
  - `TRAIN_MICRO_BATCH_SIZE` (default `1`) -> `--train-micro-batch-size`
- `OFFLOAD_TO_CPU` default is now `false` in `run_train.sh`.

### Validation

- `bash examples/deepscaler/run_train.sh --help`
- `python examples/deepscaler/train_deepscaler_nb.py --help`

### Known risks / TODO

- Invalid numeric env values (non-integers) will fail in argparse, as expected.

---

## 2026-03-04: Git rollback triage (no code changes)

### Scope

- Investigated whether recent repository history was rolled back too far.
- Focused on branch/HEAD movement and working-tree diffs.

### Changed files

1. `develop.md`

### Key behavior changes

- No code changes.
- No script changes.
- No config changes.

### Validation

- `git status --short --branch`
- `git reflog --all -n 30 --date=iso`
- `git stash list`
- `git diff -- examples/deepscaler/run_train.sh`
- `git diff -- examples/deepscaler/train_deepscaler_nb.py`

### Validation results

- `HEAD` remains at `64d0e7a` on `my-changes`; no `reset`/`rebase` rollback events found in reflog.
- Current differences are uncommitted working-tree edits, not branch history rollback.
- No stash entries available for recovery.

### Known risks / TODO

- If content was lost via IDE undo/local history (never committed/stashed), Git cannot recover it.

---

## 2026-03-04: Re-add OFFLOAD_TO_CPU passthrough in run_train.sh

### Scope

- Restored `OFFLOAD_TO_CPU` env passthrough in `examples/deepscaler/run_train.sh` after local rollback.
- No changes to Python CLI structure (already had `--offload-to-cpu` in training entrypoint).

### Changed files

1. `examples/deepscaler/run_train.sh`
2. `develop.md`

### Key behavior changes

- Added `OFFLOAD_TO_CPU` env knob with accepted values:
  - `true|1|yes|y` -> `--offload-to-cpu`
  - `false|0|no|n` -> `--no-offload-to-cpu`
- Default remains `OFFLOAD_TO_CPU=false`.
- Invalid values fail fast with a clear error.

### Validation

- `bash examples/deepscaler/run_train.sh --help`
- `python examples/deepscaler/train_deepscaler_nb.py --help`

### Known risks / TODO

- None beyond existing offload throughput tradeoff.

---

## 2026-03-04: Fix sglang_jax concurrent event-loop re-entry in rollout

### Scope

- Fixed `RuntimeError: this event loop is already running` when using sglang_jax rollout with concurrency > 1.
- Root cause was concurrent thread access into one `sglang_jax Engine` instance (`engine.generate(...)`) and concurrent param update/generate races.

### Changed files

1. `tunix/generate/sglang_jax_sampler.py`

### Key behavior changes

- Added a sampler-level re-entrant lock guarding engine-facing operations.
- Serialized concurrent calls to:
  - `Engine.generate(...)`
  - parameter updates (`update_params(...)`) that mutate engine model state.
- Replaced shared mutable `self.sampling_params` with a per-call local sampling params object to avoid cross-thread data races.

### Validation

- `python -m py_compile tunix/generate/sglang_jax_sampler.py`

### Known risks / TODO

- This fix prioritizes correctness/stability; heavy concurrent requests will serialize at engine boundary.
- Throughput scaling for high concurrency may still be limited by sglang_jax engine design.

---

## 2026-03-05: DeepScaler GRPO slow-train path review (no code changes)

### Scope

- Read and traced the full DeepScaler training path for:
  - `examples/deepscaler/run_train.sh`
  - `examples/deepscaler/train_deepscaler_nb.py`
  - `tunix/rl/experimental/agentic_rl_learner.py`
  - `tunix/rl/experimental/agentic_grpo_learner.py`
  - `tunix/rl/rl_cluster.py`
  - `tunix/rl/rollout/sglang_jax_rollout.py`
  - `tunix/generate/sglang_jax_sampler.py`
  - related agentic orchestrator/trajectory/reward utilities
- Goal of this task was performance diagnosis only; no behavior change requested.

### Changed files

1. `develop.md`

### Key behavior changes

- 无代码改动。
- 无脚本改动。
- 无配置改动。

### Validation

- `sed -n '1,220p' examples/deepscaler/run_train.sh`
- `sed -n '1,980p' examples/deepscaler/train_deepscaler_nb.py`
- `sed -n '1,820p' tunix/rl/experimental/agentic_rl_learner.py`
- `sed -n '1,620p' tunix/rl/experimental/agentic_grpo_learner.py`
- `sed -n '1,1120p' tunix/rl/rl_cluster.py`
- `sed -n '1,340p' tunix/generate/sglang_jax_sampler.py`
- `sed -n '1,520p' tunix/utils/math_utils.py`

### Known risks / TODO

- Bottleneck ranking is based on static code-path analysis; no runtime profiler trace was collected in this task.

---

## 2026-03-05: Add sglang_jax rollout fast-path (batched generate) for DeepScaler GRPO

### Scope

- Implemented explicit rollout fast-path for agentic GRPO training path to reduce per-sample orchestrator overhead under `rollout_engine=sglang_jax`.
- Added independent rollout prompt batch-size control for fast-path.
- Kept legacy orchestrator path unchanged as default/fallback.

### Changed files

1. `tunix/rl/experimental/agentic_rl_learner.py`
2. `examples/deepscaler/train_deepscaler_nb.py`
3. `tests/rl/experimental/agentic_grpo_learner_test.py`
4. `develop.md`

### Key behavior changes

- New algorithm config fields in agentic RL base config:
  - `enable_rollout_fast_path: bool = False`
  - `rollout_prompt_batch_size: int | None = None`
- New fast-path producer in `AgenticRLLearner`:
  - Uses batched `rl_cluster.generate(...)` calls.
  - Splits full-batch prompts by `rollout_prompt_batch_size`.
  - Expands each prompt by `num_generations` and reconstructs per-prompt groups for existing `_batch_to_train_example(...)` pipeline.
  - Preserves training-side micro-batch consumption and weight-sync behavior.
- OOM handling in fast-path rollout:
  - Detects memory-exhausted errors and raises a clear actionable RuntimeError with parameter tuning suggestions.
- DeepScaler CLI additions:
  - `--enable-rollout-fast-path`
  - `--rollout-prompt-batch-size`
- DeepScaler runtime validation:
  - Fast-path only allowed with `--rollout-engine sglang_jax`.
  - `--rollout-prompt-batch-size` must be positive when set.
  - Warn if rollout prompt batch size is provided without fast-path enabled.
  - Print note that `--grpo-max-concurrency` is ignored when fast-path is enabled.
- New tests:
  - Fast-path chunking + queue count correctness.
  - Fast-path memory error message surfacing.

### Validation

- `python -m py_compile tunix/rl/experimental/agentic_rl_learner.py examples/deepscaler/train_deepscaler_nb.py`
- `python -m py_compile tests/rl/experimental/agentic_grpo_learner_test.py`
- `JAX_PLATFORMS=cpu python -m unittest tests.rl.experimental.agentic_grpo_learner_test.AgenticGrpoLearnerTest.test_fast_path_producer_chunking_and_queue_count tests.rl.experimental.agentic_grpo_learner_test.AgenticGrpoLearnerTest.test_fast_path_producer_memory_error_message`
- `JAX_PLATFORMS=cpu python -m unittest tests.rl.experimental.agentic_grpo_learner_test.AgenticGrpoLearnerTest.test_iterator tests.rl.experimental.agentic_grpo_learner_test.AgenticGrpoLearnerTest.test_grpo_config_validation`

### Validation results

- Python syntax checks passed.
- New fast-path unit tests passed.
- Selected existing agentic GRPO tests passed in CPU backend mode.

### Known risks / TODO

- Fast-path currently targets single-turn prompt->assistant trajectory reconstruction pattern used by DeepScaler GRPO.
- Eval path still uses orchestrator producer; only train rollout production is fast-pathed.
- Throughput gain depends on safe `--rollout-prompt-batch-size`; overly large values can still trigger HBM pressure.

---

## 2026-03-05: TPU fast-path stability fixes (event-loop + irregular output ids)

### Scope

- Debugged and fixed TPU runtime failures for DeepScaler fast-path training command:
  - `GRPO_MAX_CONCURRENCY=4 ./examples/deepscaler/run_train.sh --rollout-engine sglang_jax --rollout-tp 2 --max-steps 100 --total-generation-steps 4096 --max-prompt-length 512 --enable-rollout-fast-path --rollout-prompt-batch-size 4`
- Fixed two independent crash points observed only in end-to-end TPU runs:
  - uvloop nested event loop conflict in fast-path producer
  - irregular sampler output id shapes causing `jnp.array(...)` failure

### Changed files

1. `tunix/rl/experimental/agentic_rl_learner.py`
2. `tunix/generate/sglang_jax_sampler.py`
3. `tests/generate/sglang_jax_sampler_unit_test.py`
4. `develop.md`

### Key behavior changes

- In fast-path producer, moved blocking rollout call into worker thread:
  - `await asyncio.to_thread(self.rl_cluster.generate, ...)`
  - avoids `RuntimeError: Cannot run the event loop while another loop is running` from uvloop-backed sglang_jax engine.
- Added robust normalization for sglang_jax engine outputs before padding/stacking:
  - `_normalize_output_ids(...)`: flatten nested outputs, coerce int32, truncate to `max_generation_steps` when over-length.
  - `_normalize_output_text(...)`: normalize list/scalar output text to scalar string.
- Added lightweight unit tests for normalization helpers.

### Validation

- `python -m py_compile tunix/rl/experimental/agentic_rl_learner.py tunix/generate/sglang_jax_sampler.py tests/generate/sglang_jax_sampler_unit_test.py`
- `source .venv_sglang312/bin/activate && python -m unittest tests.generate.sglang_jax_sampler_unit_test`
- `JAX_PLATFORMS=cpu python -m unittest tests.rl.experimental.agentic_grpo_learner_test.AgenticGrpoLearnerTest.test_fast_path_producer_chunking_and_queue_count tests.rl.experimental.agentic_grpo_learner_test.AgenticGrpoLearnerTest.test_fast_path_producer_memory_error_message`
- TPU实跑（同上完整命令）

### Validation results

- Python syntax checks passed.
- New sampler unit tests passed.
- Existing fast-path producer CPU tests passed.
- TPU command now passes previous two crash points and enters sustained training loop:
  - observed `Actor Training` progression to `2/100` without reproducing prior exceptions.
  - generated checkpoint artifacts under `/tmp/deepscaler_ckpt_20260305_021007/actor/1`.

### Known risks / TODO

- With `--total-generation-steps 4096 --max-prompt-length 512`, per-step wall time is high (observed ~12-15 min/step on current TPU env); full `100` steps will take many hours.
- Current run confirmation is "稳定推进到多步"; full 100-step completion was still in progress at log capture time.

---

## 2026-03-05: Stop running DeepScaler TPU job and handoff run command

### Scope

- Stopped an in-flight DeepScaler TPU training job per user request.
- Prepared the exact command for user-side rerun.

### Changed files

1. `develop.md`

### Key behavior changes

- 无代码改动。
- 无脚本改动。
- 无配置改动。

### Validation

- `ps -eo pid,ppid,cmd | grep -E "examples/deepscaler/run_train.sh|examples/deepscaler/train_deepscaler_nb.py" | grep -v grep`
- `kill -TERM <pids>`
- Rechecked process list is empty.

### Known risks / TODO

- If user re-runs with `--max-steps 100` and current speed, wall time remains long (multi-hour).

---

## 2026-03-05: TPU timing run with longer generation length (no code changes)

### Scope

- Reran DeepScaler fast-path TPU training with:
  - `--max-prompt-length 512`
  - `--total-generation-steps 7680`
- Goal was runtime estimation under longer generation cap.

### Changed files

1. `develop.md`

### Key behavior changes

- 无代码改动。
- 无脚本改动。
- 无配置改动。

### Validation

- Run command:
  - `source .venv_sglang312/bin/activate && GRPO_MAX_CONCURRENCY=4 timeout 14400 ./examples/deepscaler/run_train.sh --rollout-engine sglang_jax --rollout-tp 2 --max-steps 100 --max-prompt-length 512 --total-generation-steps 7680 --enable-rollout-fast-path --rollout-prompt-batch-size 4`
- Checked runtime logs:
  - `/tmp/deepscaler_fastpath_7680_20260305_042535.log`

### Validation results

- Run reached training stage and emitted:
  - `Actor Training: ... 1/100 ... 1190.07s/step`
- Indicates step-1 wall time around 19m50s with this configuration.

### Known risks / TODO

- This run was launched with `timeout 14400` (4h); for full completion remove timeout.
- First-step timing includes warmup effects; steady-state may differ.

---

## 2026-03-05: Stop long run and hyperparameter speed analysis only (no code changes)

### Scope

- Stopped the in-flight DeepScaler TPU run with `--total-generation-steps 7680`.
- Performed static/runtime-log based analysis only; no new training launched.
- Focused on speed-vs-HBM tradeoff knobs while keeping most parameters unchanged.

### Changed files

1. `develop.md`

### Key behavior changes

- 无代码改动。
- 无脚本改动。
- 无配置改动。

### Validation

- Confirmed process stop via:
  - `ps -ef | grep -E "examples/deepscaler/run_train.sh|examples/deepscaler/train_deepscaler_nb.py" | grep -v grep`
- Reviewed relevant arg definitions and fast-path code paths in:
  - `examples/deepscaler/train_deepscaler_nb.py`
  - `tunix/rl/experimental/agentic_rl_learner.py`
- Compared recent runtime logs for 4096 vs 7680 generation lengths.

### Validation results

- No training process remained after termination.
- Analysis-only task completed without code execution changes.

### Known risks / TODO

- Final throughput recommendation still needs controlled A/B runs to quantify exact gains for each knob in current TPU environment.

---

## 2026-03-05: TPU hyperparameter tuning runbook for 7680-step rollout (no code changes)

### Scope

- Explored rollout-speed related hyperparameters while keeping core setup unchanged:
  - fixed `--total-generation-steps 7680`
  - fixed `--max-prompt-length 512`
  - fast-path enabled
- Tuned/checked knobs:
  - `--rollout-prompt-batch-size`
  - `--rollout-sglang-jax-mem-fraction-static`
  - `--rollout-tp`

### Changed files

1. `develop.md`

### Key behavior changes

- 无代码改动。
- 无脚本改动。
- 无配置改动。

### Validation

- Baseline reference log (existing long run):
  - `/tmp/deepscaler_fastpath_7680_20260305_042535.log`
- Candidate A:
  - `--rollout-prompt-batch-size 6 --rollout-sglang-jax-mem-fraction-static 0.25 --rollout-tp 2`
  - log: `/tmp/tune7680_A_rpbs6_mem025_tp2_20260305_060801.log`
- Candidate B:
  - `--rollout-prompt-batch-size 6 --rollout-sglang-jax-mem-fraction-static 0.25 --rollout-tp 4`
  - log: `/tmp/tune7680_B_rpbs6_mem025_tp4_20260305_063824.log`
- Candidate C:
  - `--rollout-prompt-batch-size 4 --rollout-sglang-jax-mem-fraction-static 0.25 --rollout-tp 2`
  - log: `/tmp/tune7680_C_rpbs4_mem025_tp2_20260305_064352.log`

### Validation results

- Baseline 7680 run provides stable step-time references to step 6:
  - step-2..6 around `864, 764, 728, 703, 721 s/step`.
  - median around `~728 s/step`.
- Candidate A did not OOM but was slower (did not finish first step in practical profiling window).
- Candidate B failed early with shape mismatch under current implementation:
  - `ShapeMismatchError ... k_bias: (256,) vs (512,)`.
- Candidate C (mem fraction only increase) also did not show first-step speedup in practical profiling window.

### Known risks / TODO

- For strict apples-to-apples ranking, a controlled profiling harness that captures first completed-step wall time directly (without long producer tail effects) should be added.
- Current recommendation is based on observed practical throughput and failure modes in this TPU runtime.

---

## 2026-03-05: `num-generations=4` parameter exploration under fixed 7680/512 (no code changes)

### Scope

- Objective: keep `--num-generations=4` and search for runnable / fastest settings.
- Fixed core constraints during tests:
  - `--max-prompt-length 512`
  - `--total-generation-steps 7680`
  - `--rollout-engine sglang_jax`
  - fast-path enabled (`--enable-rollout-fast-path --rollout-prompt-batch-size 4`)

### Changed files

1. `develop.md`

### Key behavior changes

- 无代码改动。
- 无脚本改动。
- 无配置改动。

### Validation

- Base candidate (offload true):
  - `OFFLOAD_TO_CPU=true ... --num-generations 4 --rollout-tp 2`
  - log: `/tmp/profile_numgen4_A_offload_true_tp2_rpbs4_mem020_20260305_143844.log`
- Rollout TP reduced:
  - `OFFLOAD_TO_CPU=false ... --num-generations 4 --rollout-tp 1`
  - log: `/tmp/profile_numgen4_B_tp1_rpbs4_mem020_offloadfalse_20260305_144910.log`
- LoRA attempt:
  - `--train-with-lora --lora-rank 32 --lora-alpha 32`
  - log: `/tmp/profile_numgen4_C_lora32_tp2_rpbs4_mem020_20260305_145917.log`
- Mini/micro batch simplification:
  - `--mini-batch-size 1 --train-micro-batch-size 1`
  - log: `/tmp/profile_numgen4_D_minib1_micro1_tp2_rpbs4_mem020_20260305_150019.log`
- Mesh variants:
  - `MESH_FSDP=4 MESH_TP=1 OFFLOAD_TO_CPU=true --rollout-tp 1`
  - log: `/tmp/profile_numgen4_E_mesh4x1_offloadtrue_tp1_rpbs4_mem020_20260305_151234.log`
  - `MESH_FSDP=4 MESH_TP=1 OFFLOAD_TO_CPU=false --rollout-tp 1`
  - log: `/tmp/profile_numgen4_F_mesh4x1_offloadfalse_tp1_rpbs4_mem020_20260305_151720.log`
- KL-off attempt:
  - `--beta 0`
  - log: `/tmp/profile_numgen4_G_beta0_tp2_rpbs4_mem020_20260305_152829.log`

### Validation results

- Most candidates fail at actor compile with TPU sflag OOM,典型报错:
  - `RESOURCE_EXHAUSTED ... Ran out of memory in memory space sflag`
- `MESH_FSDP=4 MESH_TP=1 OFFLOAD_TO_CPU=true` fails earlier in rollout init with memory kind mismatch:
  - `ValueError: Memory kind mismatch ... sharding memory kind 'device' vs buffer 'pinned_host'`
- LoRA candidate fails for current sglang_jax mapping path:
  - `RuntimeError: sglang_jax mappings not available for Qwen2.`
- No tested configuration achieved a successful first actor step with `num-generations=4` under fixed `7680/512`.

### Known risks / TODO

- Current hardware/runtime + graph shape appears incompatible with `num-generations=4` at these lengths without further algorithm/code-level changes.
- If `num-generations=4` is hard requirement, next step should be code-path changes (not hyperparameter-only), e.g. reducing actor graph complexity or changing compile/runtime strategy.

---

## 2026-03-05: Check whether `rollout_prompt_batch_size=1` was tested (no code changes)

### Scope

- Verified whether any existing `num-generations=4` profiling run used `--rollout-prompt-batch-size 1`.

### Changed files

1. `develop.md`

### Key behavior changes

- 无代码改动。
- 无脚本改动。
- 无配置改动。

### Validation

- Inspected `/tmp/profile_numgen4_*` logs and searched for:
  - `rollout_prompt_batch_size=1`
  - `--rollout-prompt-batch-size 1`

### Validation results

- No run with `rollout_prompt_batch_size=1` was found in current `num-generations=4` profiling set.
- Existing runs were with `rollout_prompt_batch_size=4`.

### Known risks / TODO

- `rollout_prompt_batch_size=1` was not empirically run yet in this round.

---

## 2026-03-05: Disk capacity and checkpoint footprint check for deepscaler run (no code changes)

### Scope

- Checked whether running the `num-generations=2` command is likely to run out of disk.
- Verified checkpoint save frequency and observed checkpoint footprint on current machine.

### Changed files

1. `develop.md`

### Key behavior changes

- 无代码改动。
- 无脚本改动。
- 无配置改动。

### Validation

- Checked disk free space: `df -h /tmp`
- Inspected existing checkpoint roots and sizes:
  - `du -sh /tmp/deepscaler_ckpt_*`
  - `du -sh /tmp/deepscaler_ckpt_*/actor`
- Verified checkpoint structure:
  - `find /tmp/deepscaler_ckpt_* -maxdepth 3 -type d`
- Confirmed defaults in code:
  - `SAVE_INTERVAL_STEPS = 500`, `MAX_TO_KEEP = 4`
  - trainer forces final save at close.

### Validation results

- Current `/tmp` filesystem free space is about `3.2G` (`97%` used).
- Observed checkpoint directory sizes vary around:
  - `~2.6G` for bf16-style runs.
  - up to `~5.8G` in some runs.
- With `--max-steps 100` and default `--save-interval-steps 500`, periodic save is typically not triggered; usually only final checkpoint is written.

### Known risks / TODO

- Current free space is near the lower bound for one bf16 checkpoint and not enough for larger (~5.8G) checkpoints.
- Recommend cleanup or redirect `CHECKPOINT_DIR`/`METRICS_LOG_DIR` to a larger volume before launching long runs.

---

## 2026-03-05: Clean `/tmp/deepscaler_ckpt_*` and confirm checkpoint save policy (no code changes)

### Scope

- Removed old temporary DeepScaler checkpoint directories under `/tmp`.
- Verified current checkpoint save cadence and how to keep only final checkpoint.

### Changed files

1. `develop.md`

### Key behavior changes

- 无代码改动。
- 无脚本改动。
- 无配置改动。

### Validation

- Cleanup commands:
  - `rm -rf /tmp/deepscaler_ckpt_*`
- Count before/after:
  - before: `70`
  - after: `0`
- Disk status after cleanup:
  - `df -h /tmp` shows available space about `42G`.
- Save policy references checked:
  - `examples/deepscaler/train_deepscaler_nb.py`:
    - `SAVE_INTERVAL_STEPS = 500`
    - `CheckpointManagerOptions(save_interval_steps=args.save_interval_steps, max_to_keep=args.max_to_keep)`
  - `tunix/sft/peft_trainer.py`:
    - `_save_last_checkpoint()` always force-saves final step if not already saved.

### Validation results

- Temporary checkpoint directories were cleaned successfully.
- Current default policy is periodic save every 500 train steps plus final forced save at trainer close.
- With `--max-steps 100`, periodic save does not trigger; effectively only final save happens.

### Known risks / TODO

- If `--max-steps` exceeds `--save-interval-steps`, periodic checkpoints will be produced unless interval is increased.
- For strict "final-only" behavior in longer runs, set a very large `--save-interval-steps` and optionally `--max-to-keep 1`.

---

## 2026-03-05: Verify reward-curve artifacts for full-dataset run (no code changes)

### Scope

- Confirmed whether current run command writes artifacts for plotting reward curves.
- Verified logging backend/output format and representative metric names.

### Changed files

1. `develop.md`

### Key behavior changes

- 无代码改动。
- 无脚本改动。
- 无配置改动。

### Validation

- Inspected logger implementation in `tunix/sft/metrics_logger.py`.
- Confirmed metrics emission points in:
  - `tunix/rl/experimental/agentic_rl_learner.py`
  - `tunix/rl/experimental/agentic_grpo_learner.py`
  - `tunix/sft/peft_trainer.py`
- Checked latest metrics directory contents under `/tmp/deepscaler_tb_*`.

### Validation results

- Metrics are written as TensorBoard event files in `METRICS_LOG_DIR`.
- Reward-related scalars are logged (e.g., `rewards/sum`, `rewards/min`, `rewards/max`, and reward-fn specific keys).
- Training scalars like `loss`, `steps_per_sec`, and GRPO `kl` are also logged.

### Known risks / TODO

- String fields (`prompts`, `completions`) are filtered by jax.monitoring and will not appear as scalar curves.

---

## 2026-03-05: Snapshot current metric-recording counts for active run (no repo code changes)

### Scope

- Queried current TensorBoard event counts for the active full-dataset run.
- Reported reward-related tag counts and latest recorded step.

### Changed files

1. `develop.md`

### Key behavior changes

- 仓库代码无改动。
- 训练命令无改动。
- 仅做日志统计与运行状态查询。

### Validation

- Active process check:
  - `ps -fp <run_shell_pid>` and child python process check.
- Event file inspected:
  - `/tmp/deepscaler_tb_20260305_180308/events.out.tfevents.1772733809.t1v-n-74398e44-w-0`
- Parsed scalar counts via TensorBoard event accumulator.

### Validation results

- Scalar tags: `21`
- Total scalar points: `3508`
- Reward tags current counts:
  - `global/train/rewards/sum`: `17`
  - `global/train/rewards/min`: `17`
  - `global/train/rewards/max`: `17`
  - `global/train/rewards/math_reward`: `17`
- Actor train metrics current counts:
  - `actor/train/loss`: `16`
  - `actor/train/steps_per_sec`: `16`
- Latest recorded train step in sampled tags: `16`.

### Known risks / TODO

- Counts are a snapshot and will increase while process keeps running.

---

## 2026-03-05: Generate training-curve snapshot image from TensorBoard event (no repo code changes)

### Scope

- Parsed latest DeepScaler TensorBoard event file and rendered a snapshot plot.
- Included reward/loss/kl/throughput/completion-length curves.

### Changed files

1. `develop.md`

### Key behavior changes

- 仓库代码无改动。
- 训练命令无改动。
- 生成了日志目录下的可视化图片产物。

### Validation

- Event source:
  - `/tmp/deepscaler_tb_20260305_180308/events.out.tfevents.1772733809.t1v-n-74398e44-w-0`
- Output image:
  - `/tmp/deepscaler_tb_20260305_180308/training_curves_snapshot.png`
- Tags plotted:
  - `global/train/rewards/sum`
  - `global/train/rewards/math_reward`
  - `actor/train/loss`
  - `actor/train/kl`
  - `actor/train/steps_per_sec`
  - `global/train/completions/mean_length`

### Validation results

- Snapshot generated successfully.
- At snapshot time, latest visible step for these tags was around step `19`.

### Known risks / TODO

- Training still running, so this snapshot is point-in-time and will become stale.

---

## 2026-03-05: Analyze early training curves from active full-dataset run (no code changes)

### Scope

- Performed numerical trend analysis on early-stage training curves from the active run.
- Focused on rewards, actor loss, KL, throughput, and completion length.

### Changed files

1. `develop.md`

### Key behavior changes

- 无代码改动。
- 无脚本改动。
- 无配置改动。

### Validation

- Source event:
  - `/tmp/deepscaler_tb_20260305_180308/events.out.tfevents.1772733809.t1v-n-74398e44-w-0`
- Analyzed tags:
  - `global/train/rewards/sum`
  - `global/train/rewards/math_reward`
  - `actor/train/loss`
  - `actor/train/kl`
  - `actor/train/steps_per_sec`
  - `global/train/completions/mean_length`

### Validation results

- Snapshot window around steps `0~19` (actor tags `1~19`).
- Reward is relatively stable in early stage:
  - mean ~`0.659`, median ~`0.680`, latest ~`0.734`.
- Actor loss / KL show heavy-tailed spikes (notably around steps `7` and `14`), but last-5 values are much smaller:
  - loss last-5 mean ~`0.406`, median ~`0.179`
  - kl last-5 mean ~`475.7`, median ~`182.5`
- Throughput (`actor/train/steps_per_sec`) remains noisy in early phase; median ~`0.169`.
- Completion mean length is high and rising in this window (latest ~`3703`).

### Known risks / TODO

- Current analysis is early-stage only; training is still running and distributions may shift later.
- Large KL/loss spikes should continue to be monitored to rule out mid-run instability.

---

## 2026-03-05: Clarify effect of `GRPO_MAX_CONCURRENCY=4` under fast-path (no code changes)

### Scope

- Answered whether `GRPO_MAX_CONCURRENCY=4` matters for current run command.

### Changed files

1. `develop.md`

### Key behavior changes

- 无代码改动。
- 无脚本改动。
- 无配置改动。

### Validation

- Based on current command using:
  - `--rollout-engine sglang_jax`
  - `--enable-rollout-fast-path`
- Confirmed code path notes that `--grpo-max-concurrency` is ignored in fast-path.

### Validation results

- For this command, `GRPO_MAX_CONCURRENCY` has no runtime effect.
- It becomes relevant again only if fast-path is disabled.

### Known risks / TODO

- None.

---

## 2026-03-05: Bake full-dataset defaults into `examples/deepscaler/run_train.sh`

### Scope

- Updated `examples/deepscaler/run_train.sh` to include the user's current stable full-dataset defaults.
- Kept `"$@"` passthrough so ad-hoc overrides still work.

### Changed files

1. `examples/deepscaler/run_train.sh`
2. `develop.md`

### Key behavior changes

- Added default knobs in script for:
  - `rollout_engine=sglang_jax`
  - `rollout_tp=2`
  - `enable_rollout_fast_path`
  - `rollout_prompt_batch_size=4`
  - `num_generations=2`
  - `max_prompt_length=512`
  - `total_generation_steps=7680`
  - `batch_size=32`
  - `num_batches=1260`
  - `num_epochs=1`
  - `train_fraction=1.0`
  - `max_steps=num_batches`
  - `save_interval_steps=1000000000`
  - `max_to_keep=1`
- Existing env/path and dtype knobs remain intact.

### Validation

- `bash -n examples/deepscaler/run_train.sh`

### Validation results

- Shell syntax check passed.

### Known risks / TODO

- `num_batches=1260` is tied to current dataset size and `batch_size=32`; if dataset size changes, full-epoch equivalence may drift.

---

## 2026-03-06: Confirm active training model path (no code changes)

### Scope

- Verified which model is currently used by the active DeepScaler training process.

### Changed files

1. `develop.md`

### Key behavior changes

- 无代码改动。
- 无脚本改动。
- 无配置改动。

### Validation

- Inspected active process args (`ps`/`pgrep`) for `examples/deepscaler/train_deepscaler_nb.py`.
- Cross-checked script default `DEFAULT_MODEL_PATH` in `examples/deepscaler/run_train.sh`.

### Validation results

- Active process is running with:
  - `--model-path /home/lhf_hongfu_gmail_com/.cache/huggingface/hub/models--agentica-org--DeepScaleR-1.5B-Preview/snapshots/e3f524ce413a296b4d388e7560dd5c82c1c56725`
- This corresponds to `agentica-org/DeepScaleR-1.5B-Preview` snapshot.

### Known risks / TODO

- None.

---

## 2026-03-06: Clarify which training models can be swapped in current DeepScaler script (no code changes)

### Scope

- Clarified model replacement scope for current `examples/deepscaler/train_deepscaler_nb.py` without changing code.

### Changed files

1. `develop.md`

### Key behavior changes

- 无代码改动。
- 无脚本改动。
- 无配置改动。

### Validation

- Checked model config binding in training entrypoint:
  - `ModelConfig.deepseek_r1_distill_qwen_1p5b()`
- Checked Qwen2 loader and mapping path constraints.

### Validation results

- Current script is effectively bound to Qwen2.5-like 1.5B tensor shapes for actor/reference loading.
- Cross-size swaps (0.5B/3B/7B, Llama family) are not directly compatible without code changes.

### Known risks / TODO

- For broader model support, expose model-config selection as CLI and align rollout mapping/runtime checks.

---

## 2026-03-06: Switch DeepScaler default training model to DeepSeek-R1-Distill-Qwen-1.5B

### Scope

- Updated DeepScaler training wrapper default model path to local cached snapshot of `deepseek-ai/DeepSeek-R1-Distill-Qwen-1.5B`.

### Changed files

1. `examples/deepscaler/run_train.sh`
2. `develop.md`

### Key behavior changes

- `DEFAULT_MODEL_PATH` now points to:
  - `/home/lhf_hongfu_gmail_com/.cache/huggingface/hub/models--deepseek-ai--DeepSeek-R1-Distill-Qwen-1.5B/snapshots/ad9f0ae0864d7fbcd1cd905e3c6c5b069cc8b562`
- All other script defaults remain unchanged.

### Validation

- `bash -n examples/deepscaler/run_train.sh`
- `sed -n '1,8p' examples/deepscaler/run_train.sh`
- `test -d /home/lhf_hongfu_gmail_com/.cache/huggingface/hub/models--deepseek-ai--DeepSeek-R1-Distill-Qwen-1.5B/snapshots/ad9f0ae0864d7fbcd1cd905e3c6c5b069cc8b562`

### Validation results

- Shell syntax check passed.
- New default model path is present in script.
- Target local model snapshot directory exists.

### Known risks / TODO

- Existing already-running process keeps using its original launched model path; the new default applies to subsequent runs.

---

## 2026-03-06: Explain dataset pass / ETA / checkpoint count for current `run_train.sh` defaults (no code changes)

### Scope

- Interpreted whether current `./examples/deepscaler/run_train.sh` defaults correspond to one dataset pass.
- Estimated runtime from live event-file step cadence.
- Confirmed expected checkpoint save count.

### Changed files

1. `develop.md`

### Key behavior changes

- 无代码改动。
- 无脚本改动。
- 无配置改动。

### Validation

- Active run process and args verified.
- Parsed latest TensorBoard event scalars from:
  - `/tmp/deepscaler_tb_20260305_180308/events.out.tfevents.1772733809.t1v-n-74398e44-w-0`
- Measured global-step cadence via `global/train/rewards/sum` wall-time deltas.

### Validation results

- Current progress snapshot: step `43/1260`.
- Measured pace:
  - all-so-far average ~`707.4 s/step`
  - last-20 average ~`744.6 s/step`
- Estimated full run (1260 steps) at current last-20 pace:
  - total ~`938,202 s` (~`260.6 h`, ~`10.9 days`)
  - remaining from step 43 ~`906,184 s` (~`251.7 h`, ~`10.5 days`)
- Checkpoint policy with current defaults (`save_interval_steps=1e9`, `max_steps=1260`): periodic save won't trigger; final forced save at close yields one final checkpoint on successful completion.

### Known risks / TODO

- ETA can drift with runtime load and sequence-length mix.
- If process is killed ungracefully, final checkpoint may be missing.

---

## 2026-03-06: Mid-run checkpoint request guidance (no code changes)

### Scope

- Clarified how to keep one halfway checkpoint plus final checkpoint for current full-epoch setup.

### Changed files

1. `develop.md`

### Key behavior changes

- 无代码改动。
- 无脚本改动。
- 无配置改动。

### Validation

- Based on current defaults: `max_steps=1260`.
- Recommended interval target: `630` (halfway).

### Validation results

- Use `--save-interval-steps 630 --max-to-keep 2` to keep step-630 and final checkpoint.

### Known risks / TODO

- Running process cannot hot-update checkpoint interval; needs restart to apply.

---

## 2026-03-06: Update default checkpoint policy to halfway + final in `run_train.sh`

### Scope

- Changed DeepScaler wrapper defaults to save one mid-run checkpoint and keep final checkpoint.

### Changed files

1. `examples/deepscaler/run_train.sh`
2. `develop.md`

### Key behavior changes

- Updated defaults:
  - `SAVE_INTERVAL_STEPS` from `1000000000` to `630`
  - `MAX_TO_KEEP` from `1` to `2`
- This matches the current full-run default `max_steps=1260` and yields save at step `630` plus final save.

### Validation

- `bash -n examples/deepscaler/run_train.sh`
- `rg -n "SAVE_INTERVAL_STEPS|MAX_TO_KEEP" examples/deepscaler/run_train.sh`

### Validation results

- Shell syntax check passed.
- Updated defaults are present and wired into CLI args.

### Known risks / TODO

- Existing already-running process keeps old launch-time args; restart is required for new defaults to take effect.

---

## 2026-03-06: Update `run_train.sh` defaults for grad norm / sampling / weight decay

### Scope

- Applied requested default hyperparameter changes in DeepScaler wrapper script.

### Changed files

1. `examples/deepscaler/run_train.sh`
2. `develop.md`

### Key behavior changes

- Updated defaults:
  - `MAX_GRAD_NORM`: `0.1 -> 1.0`
  - `TOP_P`: default now `1.0`
  - `TOP_K`: default now `-1`
  - `WEIGHT_DECAY`: `0.1 -> 0.01`
- Wired these defaults into CLI args passed to `train_deepscaler_nb.py`:
  - `--max-grad-norm`
  - `--top-p`
  - `--top-k`
  - `--weight-decay`

### Validation

- `bash -n examples/deepscaler/run_train.sh`
- `rg -n "WEIGHT_DECAY|MAX_GRAD_NORM|TOP_P|TOP_K|--top-p|--top-k|--weight-decay|--max-grad-norm" examples/deepscaler/run_train.sh`

### Validation results

- Shell syntax check passed.
- All requested defaults and arg pass-throughs are present.

### Known risks / TODO

- Existing already-running process uses launch-time args; restart needed for new defaults to take effect.

---

## 2026-03-06: Update `run_train.sh` defaults for batch-size 128 one-command run

### Scope

- Applied requested batch-size-128 aligned defaults so `./examples/deepscaler/run_train.sh` can be used directly.
- Added explicit mini-batch and train-micro-batch args passthrough.

### Changed files

1. `examples/deepscaler/run_train.sh`
2. `develop.md`

### Key behavior changes

- Updated defaults:
  - `BATCH_SIZE=128`
  - `MINI_BATCH_SIZE=128`
  - `TRAIN_MICRO_BATCH_SIZE=1`
  - `NUM_BATCHES=315`
  - `MAX_STEPS` remains defaulting to `NUM_BATCHES`
  - `SAVE_INTERVAL_STEPS=158` (halfway for 315-step run)
  - `MAX_TO_KEEP=2`
- Added CLI args emission:
  - `--mini-batch-size "$MINI_BATCH_SIZE"`
  - `--train-micro-batch-size "$TRAIN_MICRO_BATCH_SIZE"`

### Validation

- `bash -n examples/deepscaler/run_train.sh`
- `rg -n "BATCH_SIZE|MINI_BATCH_SIZE|TRAIN_MICRO_BATCH_SIZE|NUM_BATCHES|MAX_STEPS|SAVE_INTERVAL_STEPS|--mini-batch-size|--train-micro-batch-size" examples/deepscaler/run_train.sh`

### Validation results

- Shell syntax check passed.
- New defaults and arg pass-through lines are present.

### Known risks / TODO

- Existing already-running process uses old launch-time args; restart is required for new defaults to take effect.

---

## 2026-03-06: Inspect whether old running process generated many intermediate files (no code changes)

### Scope

- Audited file artifacts produced by the earlier long-running process tied to:
  - `checkpoint_dir=/tmp/deepscaler_ckpt_20260305_180308`
  - `metrics_log_dir=/tmp/deepscaler_tb_20260305_180308`

### Changed files

1. `develop.md`

### Key behavior changes

- 无代码改动。
- 无脚本改动。
- 无配置改动。

### Validation

- Checked process status and child process args.
- Checked directory sizes and file counts:
  - `du -sh ...`
  - `find ... -type f | wc -l`
- Inspected checkpoint tree and file timestamps.
- Scanned `/tmp` top-size directories.

### Validation results

- Checkpoint artifacts are concentrated in a single checkpoint folder:
  - `/tmp/deepscaler_ckpt_20260305_180308` size ~`2.6G`
  - only `14` files under this checkpoint tree
  - only one step directory present: `actor/1/...`
- Metrics artifacts are small:
  - `/tmp/deepscaler_tb_20260305_180308` size ~`532K`
  - `2` files (event + snapshot png)
- No evidence of large accumulation of many intermediate temp files from this run.

### Known risks / TODO

- Current run is still active; if allowed to finish with updated save policy in future runs, additional checkpoints may be added by configured interval.

---

## 2026-03-06: Final pre-push verification for DeepScaler fast-path and wrapper updates

### Scope

- Prepared the accumulated DeepScaler local changes for push on `my-changes`.
- Verified the fast-path / sampler / wrapper updates against syntax and targeted unit tests.

### Changed files

1. `examples/deepscaler/run_train.sh`
2. `examples/deepscaler/train_deepscaler_nb.py`
3. `tests/generate/sglang_jax_sampler_unit_test.py`
4. `tests/rl/experimental/agentic_grpo_learner_test.py`
5. `tunix/generate/sglang_jax_sampler.py`
6. `tunix/rl/experimental/agentic_rl_learner.py`
7. `tunix/rl/utils.py`
8. `develop.md`

### Key behavior changes

- Consolidates the local DeepScaler work since the last push:
  - empty-pytree offload guard
  - sglang_jax fast-path rollout producer
  - sampler normalization and engine locking fixes
  - `run_train.sh` default updates for checkpointing and requested hyperparameters
  - targeted unit coverage for fast-path producer and sampler normalization

### Validation

- `python -m py_compile examples/deepscaler/train_deepscaler_nb.py tunix/rl/experimental/agentic_rl_learner.py tunix/generate/sglang_jax_sampler.py tunix/rl/utils.py tests/rl/experimental/agentic_grpo_learner_test.py tests/generate/sglang_jax_sampler_unit_test.py`
- `bash -n examples/deepscaler/run_train.sh`
- `source .venv_sglang312/bin/activate && JAX_PLATFORMS=cpu python -m unittest tests.rl.experimental.agentic_grpo_learner_test.AgenticGrpoLearnerTest.test_fast_path_producer_chunking_and_queue_count tests.rl.experimental.agentic_grpo_learner_test.AgenticGrpoLearnerTest.test_fast_path_producer_memory_error_message tests.generate.sglang_jax_sampler_unit_test`

### Validation results

- Python syntax checks passed.
- Shell syntax check passed.
- Targeted CPU unit tests passed (`Ran 4 tests ... OK`).

### Known risks / TODO

- Full TPU end-to-end validation still depends on runtime availability and absence of external TPU lock/process interference.

## 2026-03-07 - DeepScaler eval progress inspection

### Scope

- No code changes.
- Inspected the live `run_eval_pass1_avg16.sh` evaluation progress and extracted completed-run accuracies from the active log directory.

### Changed files

1. `develop.md`

### Validation

- `ls -td /tmp/deepscaler_pass1_avg16_* | head`
- `ps -eo pid,etimes,cmd | rg 'run_eval_pass1_avg16.sh|examples/deepscaler/math_eval_nb.py'`
- `rg -n 'Correct:|Accuracy:' /tmp/deepscaler_pass1_avg16_20260307_151314/run_1.log /tmp/deepscaler_pass1_avg16_20260307_151314/run_2.log`
- `tail -n 40 /tmp/deepscaler_pass1_avg16_20260307_151314/run_3.log`

### Validation results

- Active log directory detected: `/tmp/deepscaler_pass1_avg16_20260307_151314`.
- Completed runs so far:
  - `run_1.log`: `Correct: 8/30`, `Accuracy: 26.67%`
  - `run_2.log`: `Correct: 8/30`, `Accuracy: 26.67%`
- `run_3.log` exists and is currently in progress (`--seed 2`); no final accuracy written yet at inspection time.

### Known risks / TODO

- The live results can change while the script is still running; check the active log directory again for updated averages after more runs complete.

## 2026-03-07 - DeepScaler run_1 vs run_2 output comparison

### Scope

- No code changes.
- Compared the first two completed `run_eval_pass1_avg16.sh` logs to determine whether identical accuracies came from different answer sets or from identical generations.

### Changed files

1. `develop.md`

### Validation

- `sha256sum /tmp/deepscaler_pass1_avg16_20260307_151314/run_1.log /tmp/deepscaler_pass1_avg16_20260307_151314/run_2.log`
- `diff -u /tmp/deepscaler_pass1_avg16_20260307_151314/run_1.log /tmp/deepscaler_pass1_avg16_20260307_151314/run_2.log`
- Compared full logs again after removing the `Base seed:` line.
- Parsed each log's 30 `model_answer ... IS CORRECT/NOT CORRECT` lines and compared the full sequence.

### Validation results

- `run_1.log` and `run_2.log` differ in the raw file hash, but the only textual diff found was:
  - `Base seed: 0`
  - `Base seed: 1`
- After removing the `Base seed:` line, the two logs are byte-for-byte identical at the line level.
- The full per-problem answer/correctness sequence is identical across both runs.
- Correct positions in dataset order are identical: `1, 7, 8, 9, 10, 16, 20, 25`.

### Known risks / TODO

- This strongly suggests the current `sglang-jax` eval path is effectively deterministic for these runs, or the backend is not varying outputs with the provided `sampling_seed`; confirm after more runs complete before drawing a final conclusion.

## 2026-03-07 - DeepScaler sglang-jax identical-run root cause analysis

### Scope

- No code changes.
- Traced why `run_eval_pass1_avg16.sh` produced identical outputs for `run_1` and `run_2` despite different wrapper-level seeds.

### Changed files

1. `develop.md`

### Validation

- Read [examples/deepscaler/math_eval_nb.py](/home/lhf_hongfu_gmail_com/tunix/examples/deepscaler/math_eval_nb.py) around sampler construction and eval seed usage.
- Read [tunix/generate/sglang_jax_sampler.py](/home/lhf_hongfu_gmail_com/tunix/tunix/generate/sglang_jax_sampler.py) around engine args and `sampling_seed` request wiring.
- Read local installed `sgl_jax` sources under `/tmp/sglang-jax/python/sgl_jax/`:
  - `srt/sampling/sampling_batch_info.py`
  - `srt/layers/sampler.py`
  - `srt/server_args.py`
  - `srt/model_executor/model_runner.py`

### Validation results

- Eval constructs `SglangJaxConfig(enable_deterministic_sampling=False)`.
- The wrapper seed is written into per-request `sampling_seed`, but `sgl_jax` only materializes `sampling_seeds` when `enable_deterministic_sampling=True`; otherwise it sets `sampling_seeds=None`.
- When `sampling_seeds=None`, the sampler falls back to engine RNG-based multinomial sampling instead of request-seeded sampling.
- Engine RNG is initialized from `server_args.random_seed`; if not provided, `sgl_jax` defaults it to `42`.
- Because each eval run starts a fresh engine with the same default RNG seed, same prompts, same order, and same batch size, the random stream is replayed identically and outputs match exactly across runs.

### Known risks / TODO

- If later runs also remain identical, the current `avg16` result should be treated as repeated single-run measurement rather than independent-sample averaging unless engine-level randomness is re-plumbed.

## 2026-03-07 - DeepScaler sglang-jax eval seeding recommendation

### Scope

- No code changes.
- Recorded the recommended fix direction for making `run_eval_pass1_avg16.sh` produce meaningful independent samples while keeping `sglang-jax`.

### Changed files

1. `develop.md`

### Recommendation

- Preferred path if keeping `sglang-jax`:
  - Turn `enable_deterministic_sampling=True` in eval.
  - Keep per-run seed plumbing (`run_idx -> EVAL_SEED`) and let request `sampling_seed` drive sampling.
- Why this is preferred:
  - It makes each run reproducible.
  - Different seeds then map to intentionally different samples, instead of relying on engine-global RNG side effects.
  - It is closer to a defensible `pass@1` averaged-over-runs protocol.
- Less preferred fallback:
  - Keep deterministic sampling off, but plumb `run_idx` into engine/server `random_seed`.
  - This can make runs differ, but the randomness is engine-global and more sensitive to batching/order/runtime details.

### Known risks / TODO

- Even with deterministic sampling enabled, verify at least two adjacent runs produce different logs before treating `avg16` as independent-sample averaging.

## 2026-03-07 - DeepScaler eval enable deterministic sampling for sglang-jax

### Scope

- Enabled deterministic sampling in the `sglang-jax` eval path so per-run `EVAL_SEED` / request `sampling_seed` actually controls sampling.
- Kept the existing `run_eval_pass1_avg16.sh` seed plumbing unchanged.

### Changed files

1. `examples/deepscaler/math_eval_nb.py`
2. `develop.md`

### Validation

- `python -m py_compile examples/deepscaler/math_eval_nb.py`
- `bash -n examples/deepscaler/run_eval.sh`
- `bash -n examples/deepscaler/run_eval_pass1_avg16.sh`
- `export PYTHONPATH=/tmp/tunix_eval_shim${PYTHONPATH:+:$PYTHONPATH}`
- `source .venv_sglang312/bin/activate`
- `LOG_DIR=/tmp/deepscaler_pass1_avg16_detcheck_20260307_161338 NUM_RUNS=2 EVAL_NUM_BATCHES=5 EVAL_MAX_PROMPT_LENGTH=512 EVAL_MAX_GENERATION_STEPS=512 ./examples/deepscaler/run_eval_pass1_avg16.sh`
- Compared `/tmp/deepscaler_pass1_avg16_detcheck_20260307_161338/run_1.log` and `run_2.log`

### Validation results

- Syntax checks passed.
- Short 2-run validation completed successfully with `sglang-jax`.
- Both runs reported `0/5`, `0.00%`, but the raw generations are no longer identical:
  - `run_1.log` and `run_2.log` differ even after removing the `Base seed:` line.
  - All `5/5` recorded raw response entries differ across the two runs.
- This confirms that different eval seeds are now affecting generation, even when the tiny validation slice happens to produce the same final accuracy.

### Known risks / TODO

- The short validation used only 5 questions and a reduced token budget, so equal `acc` there is not meaningful by itself.
- A full `16`-run AIME evaluation is still needed to estimate the new averaged metric under the corrected seeding behavior.

## 2026-03-07 - DeepScaler batch size vs avg16 metric clarification

### Scope

- No code changes.
- Clarified the difference between increasing `EVAL_BATCH_SIZE` and averaging `pass@1` over 16 independent runs.

### Changed files

1. `develop.md`

### Clarification

- `EVAL_BATCH_SIZE=16` only changes how many different questions are processed in parallel inside a single eval run.
- It does not create 16 samples per question and does not replace `NUM_RUNS=16`.
- If the goal is `avg16 pass@1`, the correct setup is still:
  - `run_eval_pass1_avg16.sh`
  - `NUM_RUNS=16`
  - optionally set `EVAL_BATCH_SIZE=16` to speed up each run

### Known risks / TODO

- Larger eval batch sizes may change throughput or memory pressure, but they do not change the metric definition.

## 2026-03-07 - DeepScaler single-run batch16 vs avg16 clarification

### Scope

- No code changes.
- Clarified why a single eval run with `EVAL_BATCH_SIZE=16` is not the same metric as averaging `pass@1` over 16 independent runs.

### Changed files

1. `develop.md`

### Clarification

- `EVAL_BATCH_SIZE` controls how many different questions are processed in parallel within one run.
- `NUM_RUNS=16` in `run_eval_pass1_avg16.sh` controls how many independent seeded runs are averaged.
- A single run with `EVAL_BATCH_SIZE=16` still samples each question once.
- `avg16 pass@1` samples each question 16 times across different runs and averages the resulting accuracies.
- Under ideal batch-invariant sampling, one-run accuracy and avg16 accuracy target the same expectation, but avg16 has much lower variance and is therefore more stable.

### Known risks / TODO

- If the backend is not perfectly batch-invariant, changing `EVAL_BATCH_SIZE` may also slightly change outputs, but that still does not make one run equivalent to 16-run averaging.

## 2026-03-07 - DeepScaler batch1 run command clarification

### Scope

- No code changes.
- Clarified the exact command for `EVAL_BATCH_SIZE=1` with `NUM_RUNS=16`.

### Changed files

1. `develop.md`

### Clarification

- If the desired protocol is `pass@1` averaged over 16 independent runs while keeping per-run eval batch size at 1, use:
  - `EVAL_BATCH_SIZE=1`
  - `NUM_RUNS=16`
  - `./examples/deepscaler/run_eval_pass1_avg16.sh`

### Known risks / TODO

- None beyond the existing long runtime of the full 16-run evaluation.

## 2026-03-07 - PYTHONPATH command clarification for DeepScaler eval

### Scope

- No code changes.
- Clarified the meaning of `export PYTHONPATH=/tmp/tunix_eval_shim${PYTHONPATH:+:$PYTHONPATH}` and why it is needed for the current `sglang-jax` eval path.

### Changed files

1. `develop.md`

### Clarification

- The command prepends `/tmp/tunix_eval_shim` to Python's module search path for the current shell and child processes.
- `${PYTHONPATH:+:$PYTHONPATH}` means:
  - if `PYTHONPATH` is already non-empty, append `:$PYTHONPATH`
  - otherwise append nothing
- In this workspace it is used so Python can find the temporary shim at `/tmp/tunix_eval_shim/sitecustomize.py`, which works around the current missing `tunix.google...` import alias for `sglang-jax` eval.

### Known risks / TODO

- The command relies on the temporary shim existing at `/tmp/tunix_eval_shim`; if that directory is removed, the export no longer helps.

## 2026-03-07 - /tmp/tunix_eval_shim purpose clarification

### Scope

- No code changes.
- Inspected the temporary `/tmp/tunix_eval_shim` directory and clarified what it does and when it is required.

### Changed files

1. `develop.md`

### Validation

- `find /tmp/tunix_eval_shim -maxdepth 2 -type f -o -type d | sort`
- `nl -ba /tmp/tunix_eval_shim/sitecustomize.py`

### Validation results

- `/tmp/tunix_eval_shim` currently contains `sitecustomize.py` plus Python bytecode cache files.
- The shim injects a runtime alias:
  - `tunix.google.stubs.sglang_jax_sampler_stub`
  - mapped to `tunix.generate.sglang_jax_sampler`
- This is a temporary workaround so the current `examples/deepscaler/math_eval_nb.py` import path can resolve without editing repository code.

### Known risks / TODO

- It is required for the current `sglang-jax` eval command path as long as the repo still imports the missing `tunix.google.stubs...` alias.
- It would stop being necessary if that import path were fixed in-repo or if an equivalent real module were added.

## 2026-03-07 - Missing sglang-jax import path clarification

### Scope

- No code changes.
- Clarified the exact missing module path behind the temporary `/tmp/tunix_eval_shim` workaround.

### Changed files

1. `develop.md`

### Validation

- `rg --files | rg '(^tunix/google/|sglang_jax_sampler)'`
- Checked import resolution for:
  - `tunix.google`
  - `tunix.google.stubs`
  - `tunix.google.stubs.sglang_jax_sampler_stub`
  - `tunix.generate.sglang_jax_sampler`

### Validation results

- The eval code imports:
  - `from tunix.google.stubs import sglang_jax_sampler_stub`
- The repository currently has:
  - `tunix/generate/sglang_jax_sampler.py`
- The repository does not currently have:
  - `tunix/google/`
  - `tunix/google/stubs/`
  - `tunix/google/stubs/sglang_jax_sampler_stub.py`
- Therefore the missing piece is a Python module path / compatibility alias, not a model asset or third-party package.

### Known risks / TODO

- The `/tmp` shim is only a temporary workaround; the cleaner long-term fix is in-repo import cleanup or adding a real compatibility stub module.

## 2026-03-07 - One-line fix clarification for sglang-jax import

### Scope

- No code changes.
- Clarified whether the current missing-module issue can be fixed by editing `tunix/generate/sglang_jax_sampler.py`.

### Changed files

1. `develop.md`

### Clarification

- The missing-module issue is not inside `tunix/generate/sglang_jax_sampler.py`.
- The broken import site is in `examples/deepscaler/math_eval_nb.py`, which currently imports `tunix.google.stubs.sglang_jax_sampler_stub`.
- Therefore, the clean one-line fix is to change that import to `from tunix.generate import sglang_jax_sampler`.

### Known risks / TODO

- If other files also depend on the `tunix.google.stubs...` alias, they should be checked before removing the workaround globally.

## 2026-03-07 - DeepScaler one-line sglang-jax import fix

### Scope

- Replaced the broken `tunix.google.stubs...` import in the DeepScaler eval path with the real in-repo `tunix.generate.sglang_jax_sampler` module.

### Changed files

1. `examples/deepscaler/math_eval_nb.py`
2. `develop.md`

### Validation

- `python -m py_compile examples/deepscaler/math_eval_nb.py`
- `source .venv_sglang312/bin/activate && unset PYTHONPATH && python - <<'PY'`
  `from tunix.generate import sglang_jax_sampler`
  `print(sglang_jax_sampler.__file__)`
  `PY`

### Validation results

- Python syntax check passed.
- Direct import of `tunix.generate.sglang_jax_sampler` succeeded without relying on `/tmp/tunix_eval_shim`.
- This fixes the specific missing-module issue caused by `from tunix.google.stubs import sglang_jax_sampler_stub`.

### Known risks / TODO

- I did not rerun a full end-to-end eval after this one-line import cleanup; the fix specifically addresses the previously missing module path.

## 2026-03-08 - DeepScaler README add avg16 eval result

### Scope

- Added the local `sglang-jax` `pass@1` averaged-over-16-runs eval command and the observed AIME 2024 result to the DeepScaler README.

### Changed files

1. `examples/deepscaler/README.md`
2. `develop.md`

### Validation

- `rg -n 'pass@1 averaged over 16|Average Accuracy: 18.9594|run_eval_pass1_avg16.sh' examples/deepscaler/README.md`
- `git diff -- examples/deepscaler/README.md`

### Validation results

- README now includes the `run_eval_pass1_avg16.sh` repro command.
- README now includes the recorded local summary:
  - `Runs: 16`
  - `Average Correct: 5.6875/30.0000`
  - `Average Accuracy: 18.9594%`

### Known risks / TODO

- The recorded result is environment-specific and reflects the local run logged at `/tmp/deepscaler_pass1_avg16_20260307_171010`.

## 2026-03-08 - DeepScaler avg16 command path clarification

### Scope

- No code changes.
- Confirmed the exact command written in the DeepScaler README for the recorded `avg16 pass@1` result and summarized the underlying code path.

### Changed files

1. `develop.md`

### Validation

- `nl -ba examples/deepscaler/README.md | sed -n '114,140p'`
- `nl -ba examples/deepscaler/run_eval_pass1_avg16.sh | sed -n '1,80p'`
- `nl -ba examples/deepscaler/run_eval.sh | sed -n '1,60p'`
- `nl -ba examples/deepscaler/math_eval_nb.py | sed -n '312,338p'`

### Validation results

- README includes the exact repro command for the recorded result.
- The code path is:
  - `examples/deepscaler/run_eval_pass1_avg16.sh`
  - `examples/deepscaler/run_eval.sh`
  - `examples/deepscaler/math_eval_nb.py`

### Known risks / TODO

- None beyond the existing environment dependence of the recorded local result.

## 2026-03-08 - DeepScaler README simplify avg16 command

### Scope

- Simplified the DeepScaler README `avg16 pass@1` command to rely on the existing default values for `EVAL_BATCH_SIZE=1` and `NUM_RUNS=16`.

### Changed files

1. `examples/deepscaler/README.md`
2. `develop.md`

### Validation

- `nl -ba examples/deepscaler/README.md | sed -n '117,124p'`
- `git diff -- examples/deepscaler/README.md`

### Validation results

- README now shows the shorter command:
  - `source .venv_sglang312/bin/activate`
  - `LOG_DIR=/tmp/deepscaler_pass1_avg16_$(date +%Y%m%d_%H%M%S) ./examples/deepscaler/run_eval_pass1_avg16.sh`
- The removed environment variables were redundant because:
  - `EVAL_BATCH_SIZE` already defaults to `1`
  - `NUM_RUNS` already defaults to `16`

### Known risks / TODO

- None beyond the existing environment dependence of the recorded local result.

## 2026-03-08 - DeepScaler DBC micro-batch analysis

### Scope

- No code changes.
- Analyzed whether DeepScaler GRPO training would apply dynamic batch curation over the outer `batch_size=128` or over the inner training micro-batch.
- Confirmed the effective DBC screening window is controlled by `train_micro_batch_size * num_generations`, not by the outer `batch_size`.

### Changed files

1. `develop.md`

### Validation

- `nl -ba examples/deepscaler/run_train.sh | sed -n '1,120p'`
- `nl -ba tunix/rl/rl_learner.py | sed -n '240,520p'`
- `nl -ba tunix/rl/robust_trainer.py | sed -n '1,180p'`
- `nl -ba tunix/rl/self_inf_trainer.py | sed -n '1,220p'`

### Validation results

- `examples/deepscaler/run_train.sh` defaults confirm:
  - `BATCH_SIZE=128`
  - `MINI_BATCH_SIZE=128`
  - `TRAIN_MICRO_BATCH_SIZE=1`
  - `NUM_GENERATIONS=2`
- `tunix/rl/rl_learner.py` confirms GRPO:
  - splits the outer batch into training micro-batches,
  - repeats each micro-batch by `num_generations`,
  - may merge for rollout/inference efficiency,
  - then splits back to original micro-batch boundaries before actor training.
- `tunix/rl/robust_trainer.py` and `tunix/rl/self_inf_trainer.py` both apply per-sample filtering inside a single `_train_step`, so they only see the post-split micro-batch.
- For the current DeepScaler defaults, the effective DBC screening window is `1 * 2 = 2` samples per actor train step, not `128`.

### Known risks / TODO

- With an effective screening window of `2`, outlier-L2 filtering is unlikely to be useful because the mean/std estimate is too small to robustly identify outliers.
- With `train_micro_batch_size=1`, self-influence `batch` and `group` scopes are expected to behave very similarly, because each actor step contains only one GRPO group.
- If stronger DBC behavior is desired, increase `train_micro_batch_size`; this will also increase per-step memory and compile cost because DBC computes per-sample gradients via `jax.vmap`.

## 2026-03-08 - DeepScaler normal gradient accumulation walkthrough

### Scope

- 无代码改动。
- Traced the standard DeepScaler GRPO actor training path to explain exactly how gradients are accumulated and when model weights are updated under the current defaults.

### Changed files

1. `develop.md`

### Validation

- `nl -ba examples/deepscaler/run_train.sh | sed -n '1,120p'`
- `nl -ba tunix/rl/rl_cluster.py | sed -n '100,150p'`
- `nl -ba tunix/rl/rl_learner.py | sed -n '550,760p'`
- `nl -ba tunix/sft/peft_trainer.py | sed -n '180,240p'`
- `nl -ba tunix/sft/peft_trainer.py | sed -n '300,340p'`
- `nl -ba tunix/sft/peft_trainer.py | sed -n '650,720p'`

### Validation results

- `run_train.sh` defaults confirm the active DeepScaler training shape is:
  - `batch_size=128`
  - `mini_batch_size=128`
  - `train_micro_batch_size=1`
  - `num_generations=2`
- `RLTrainingConfig` derives `gradient_accumulation_steps = mini_batch_size // train_micro_batch_size`, so the current setup accumulates for `128` micro-steps before counting one optimizer update.
- `PeftTrainer` wraps the optimizer with `optax.MultiSteps(...)`, which means `optimizer.update(...)` is called every micro-step but the real parameter update is deferred until the accumulation boundary.
- `RLLearner` splits the outer batch into training micro-batches, repeats each micro-batch by `num_generations`, and feeds those micro-batches one by one into actor training.
- With current defaults, each actor micro-step trains on `1 prompt * 2 generations = 2 trajectories`, and `128` such micro-steps make one actor optimizer step.

### Known risks / TODO

- The outer `batch_size=128` can be misleading: it is not the size of a single actor gradient computation under the current defaults.
- If future work changes `train_micro_batch_size`, it will change both the DBC screening window and the memory/compile behavior of each actor micro-step.

## 2026-03-08 - my_example DBC hyperparameter and activation analysis

### Scope

- 无代码改动。
- Inspected `my_example` DBC-related flags, defaults, wrapper scripts, and trainer selection path.
- Confirmed which knobs actually control screening behavior and which metrics verify that screening logic executed.

### Changed files

1. `develop.md`

### Validation

- `rg -n "dbc|dynamic batch curation|curation|self_inf|use_dynamic_batch_curation|use-dbc|skipped_samples|grad_norm_mean|self_inf_kept_fraction" my_example tunix/rl`
- `nl -ba my_example/config.py | sed -n '1,320p'`
- `nl -ba my_example/train.py | sed -n '1,260p'`
- `nl -ba my_example/run_grpo_gemma.sh | sed -n '1,220p'`
- `nl -ba my_example/run_dbc_outlier_l2.sh | sed -n '1,220p'`
- `nl -ba my_example/run_dbc_self_inf_batch.sh | sed -n '1,220p'`
- `nl -ba my_example/run_dbc_self_inf_group.sh | sed -n '1,220p'`
- `nl -ba my_example/main.py | sed -n '81,240p'`
- `nl -ba tunix/rl/grpo/grpo_learner.py | sed -n '160,260p'`

### Validation results

- `my_example` exposes three DBC variants:
  - outlier-L2: `--use-dbc-outlier-l2`
  - self-influence batch: `--use-dbc-self-inf-batch`
  - self-influence group: `--use-dbc-self-inf-group`
- The only exposed DBC numeric threshold is `--curation-threshold` with default `3.0`, and it is used by outlier-L2 only.
- Self-influence does not expose a CLI threshold in `my_example`; it relies on `SelfInfTrainer` default `dot_threshold=0.0`.
- `run_grpo_gemma.sh` defaults to:
  - `--train-micro-batch-size 4`
  - `--num-generations 4`
- `my_example/train.py` sets both `mini_batch_size` and `train_micro_batch_size` to the same value, so `gradient_accumulation_steps=1` and DBC runs on the full prompt micro-batch rather than on a smaller accumulated sub-batch.
- Under those defaults, the effective DBC screening window is `4 prompts * 4 generations = 16` trajectories per actor train step.
- `GRPOLearner` always registers DBC metrics (`skipped_samples`, `grad_norm_mean`, `grad_norm_std`, `self_inf_dot_mean`, `self_inf_dot_std`, `self_inf_kept_fraction`) so TensorBoard/exported logs can confirm whether filtering logic ran and whether any samples were actually dropped.

### Known risks / TODO

- Enabling DBC guarantees the filtering code path runs, but it does not guarantee that any sample will be removed on every step; that still depends on the observed gradient statistics and the chosen threshold.
- If `train_micro_batch_size` or `num_generations` is reduced, the effective DBC window shrinks and filtering becomes less informative.

## 2026-03-08 - my_example DBC screening window breakdown

### Scope

- 无代码改动。
- Broke down the exact screening window for each DBC variant in `my_example`, distinguishing the scoring/comparison window from the final gradient aggregation window.

### Changed files

1. `develop.md`

### Validation

- `nl -ba tunix/rl/robust_trainer.py | sed -n '39,110p'`
- `nl -ba tunix/rl/self_inf_trainer.py | sed -n '50,140p'`
- `nl -ba my_example/run_grpo_gemma.sh | sed -n '103,122p'`
- `nl -ba my_example/train.py | sed -n '101,121p'`
- `nl -ba tunix/rl/rl_cluster.py | sed -n '519,549p'`

### Validation results

- In `my_example`, the default actor-step batch entering DBC is:
  - `train_micro_batch_size=4`
  - `num_generations=4`
  - therefore `4 * 4 = 16` trajectory-level samples per actor step.
- Outlier-L2 (`RobustTrainer`) computes gradient norms, mean, std, and cutoff over all `16` trajectories in the actor step.
- Self-inf batch computes one mean gradient over all `16` trajectories, then scores each trajectory against that same batch mean.
- Self-inf group reshapes the `16` trajectories into `4` prompt groups of size `4`, then scores each trajectory only against its own group mean.
- Even in self-inf group mode, after masking, the final gradient is still averaged over all kept trajectories in the full actor step, not separately per group.

### Known risks / TODO

- The phrase “screening window” is ambiguous for self-inf group because its local scoring window is `4`, but its final update still aggregates across up to `16` kept trajectories from the whole actor step.
- If `batch_size` is not divisible by `num_generations`, self-inf group falls back to batch-scope scoring.

## 2026-03-08 - DeepScaler default-config DBC method recommendation

### Scope

- 无代码改动。
- Evaluated which DBC variants are meaningful under the current DeepScaler defaults (`train_micro_batch_size=1`, `num_generations=2`) and summarized the recommended usage for baseline, outlier-L2, self-inf-batch, and self-inf-group.

### Changed files

1. `develop.md`

### Validation

- `nl -ba examples/deepscaler/run_train.sh | sed -n '19,38p'`
- `nl -ba tunix/rl/robust_trainer.py | sed -n '65,91p'`
- `nl -ba tunix/rl/self_inf_trainer.py | sed -n '78,126p'`
- `nl -ba tunix/rl/rl_cluster.py | sed -n '519,549p'`

### Validation results

- DeepScaler defaults imply an actor-step DBC window of `1 * 2 = 2` trajectories.
- Under a 2-sample window, outlier-L2 with `curation_threshold=3.0` is effectively non-operative for filtering, because the cutoff is at least the larger of the two norms.
- Under the same defaults, self-inf batch and self-inf group are equivalent because there is only one GRPO group per actor step (`train_micro_batch_size=1`, `num_generations=2`).
- Therefore, under strict current defaults:
  - baseline remains the main control run,
  - outlier-L2 should not be prioritized,
  - only one self-inf variant needs to be tried because batch/group collapse to the same behavior.

### Known risks / TODO

- If future DeepScaler experiments increase `train_micro_batch_size`, these conclusions no longer hold: outlier-L2 becomes viable and self-inf batch/group diverge.
- If the user wants DBC to reflect its intended batch-level behavior rather than a 2-sample within-prompt filter, `train_micro_batch_size` must be increased.

## 2026-03-08 - DeepScaler DBC knob distinction: train_micro_batch_size vs num_generations

### Scope

- 无代码改动。
- Clarified which DBC windows are controlled by `train_micro_batch_size` versus `num_generations`, and when each knob should be preferred under DeepScaler defaults.

### Changed files

1. `develop.md`

### Validation

- `nl -ba tunix/rl/robust_trainer.py | sed -n '39,110p'`
- `nl -ba tunix/rl/self_inf_trainer.py | sed -n '50,140p'`
- `nl -ba examples/deepscaler/run_train.sh | sed -n '19,38p'`

### Validation results

- For outlier-L2 and self-inf-batch, the actor-step scoring window scales with `train_micro_batch_size * num_generations`.
- For self-inf-group, the local group-scoring window scales with `num_generations`, while the number of groups scales with `train_micro_batch_size`.
- With DeepScaler defaults (`train_micro_batch_size=1`, `num_generations=2`), increasing only `num_generations` enlarges the within-prompt window but does not create cross-prompt grouping; self-inf-group still collapses to self-inf-batch as long as `train_micro_batch_size=1`.
- Increasing `train_micro_batch_size` is therefore the necessary change when the goal is to recover batch-level behavior or to make self-inf batch/group differ.

### Known risks / TODO

- Increasing either knob raises per-step trajectory count and therefore DBC compute cost.
- Increasing `num_generations` also changes the GRPO algorithmic shape, not just the batching geometry, so it is a less isolated DBC-only intervention than increasing `train_micro_batch_size`.

## 2026-03-08 - DeepScaler focus recommendation for self-inf-group

### Scope

- 无代码改动。
- Clarified the recommended comparison setup when prioritizing only `baseline` and `self-inf-group` for DeepScaler, including the need for matched `num_generations`.

### Changed files

1. `develop.md`

### Validation

- `nl -ba my_example/run_grpo_gemma.sh | sed -n '103,122p'`
- `nl -ba tunix/rl/self_inf_trainer.py | sed -n '88,102p'`
- `nl -ba examples/deepscaler/run_train.sh | sed -n '19,38p'`

### Validation results

- `my_example`’s packaged training script uses `num_generations=4`.
- `self-inf-group` uses `num_generations` as its local group size.
- Therefore, if the goal is to transfer the best-performing `self-inf-group` setup into DeepScaler with minimal moving parts, raising DeepScaler `num_generations` from `2` to `4` is the most direct first knob.
- A fair DBC ablation requires matched GRPO geometry, so the baseline run must also use the same `num_generations=4`; otherwise the result confounds curation with a changed GRPO sampling configuration.

### Known risks / TODO

- With `train_micro_batch_size=1`, `self-inf-group` still remains equivalent to `self-inf-batch`; this is acceptable only if the experiment goal is baseline-vs-group, not group-vs-batch.
- If the matched `num_generations=4` pair shows promise, the next step is to increase `train_micro_batch_size` to make group-vs-batch behavior meaningfully diverge.

## 2026-03-08 - DeepScaler baseline num_generations=4 minimal run

### Scope

- 无代码改动。
- Ran a minimal DeepScaler baseline validation with `num_generations=4`, `num_batches=1`, `num_epochs=1`, and `max_steps=1` to check whether the matched baseline shape fits before trying self-inf-group.

### Changed files

1. `develop.md`

### Validation

- `source .venv_sglang312/bin/activate && RUN_TS=$(date +%Y%m%d_%H%M%S) && CHECKPOINT_DIR=/tmp/deepscaler_ckpt_${RUN_TS} METRICS_LOG_DIR=/tmp/deepscaler_tb_${RUN_TS} ./examples/deepscaler/run_train.sh --rollout-engine sglang_jax --rollout-tp 2 --num-generations 4 --num-batches 1 --num-epochs 1 --max-steps 1`
- `ps -ef | rg 'train_deepscaler_nb|run_train.sh|sglang|python examples/deepscaler'`
- `python - <<'PY' ... EventAccumulator('/tmp/deepscaler_tb_20260308_011741') ... PY`

### Validation results

- `sglang_jax` extend/decode precompile completed successfully.
- The run reached rollout generation, reward evaluation, and actor training startup.
- The run failed on the actor train-step compile path with:
  - `jax.errors.JaxRuntimeError: RESOURCE_EXHAUSTED`
  - `XLA:TPU compile permanent error`
  - `Ran out of memory in memory space sflag`
- The failure occurred in `partial_train_step(train_example)` after actor training began, not during rollout-engine precompile.
- TensorBoard output was created, but only compile-duration tags were present; no successful actor training scalar was committed before failure.

### Known risks / TODO

- This failure indicates the matched `num_generations=4` baseline is already too large for the current DeepScaler actor-step compile shape, even with only `1` batch and `1` optimizer step.
- The next levers to try should reduce actor-step compile pressure, e.g. lower `total_generation_steps`, lower `max_prompt_length`, or lower the actor-step trajectory count before comparing baseline and self-inf-group.

## 2026-03-08 - DeepScaler alternative sharding checks for num_generations=4

### Scope

- 无代码改动。
- Tested whether changing only the actor training mesh could preserve `num_generations=4` without changing `total_generation_steps`.

### Changed files

1. `develop.md`

### Validation

- `source .venv_sglang312/bin/activate && ... ./examples/deepscaler/run_train.sh --mesh-fsdp 1 --mesh-tp 4 --rollout-engine sglang_jax --rollout-tp 2 --num-generations 4 --num-batches 1 --num-epochs 1 --max-steps 1`
- `source .venv_sglang312/bin/activate && ... ./examples/deepscaler/run_train.sh --mesh-fsdp 4 --mesh-tp 1 --rollout-engine sglang_jax --rollout-tp 2 --num-generations 4 --num-batches 1 --num-epochs 1 --max-steps 1`

### Validation results

- `mesh=(1,4)` failed immediately during model loading with an invalid sharding error because one parameter had full shape `(1536, 2, 128)` and its dimension `2` is not divisible by `tp=4`.
- `mesh=(4,1)` was valid and progressed through rollout precompile and into actor training, but it failed at the same actor compile stage with a worse TPU `sflag` compile OOM:
  - previous `2x2` run: about `2.3K / 2.0K sflag`
  - `4x1` run: about `6.2K / 2.0K sflag`
- Conclusion: changing only the training mesh does not solve the matched `num_generations=4` baseline in this environment.

### Known risks / TODO

- The remaining viable levers, without changing `total_generation_steps`, are now mostly algorithmic or training-regime changes rather than simple sharding changes:
  - revert `num_generations`
  - change prompt count geometry
  - switch to LoRA / lighter trainable state
  - alter the comparison protocol rather than forcing the exact matched baseline shape

## 2026-03-08 - DeepScaler quantization / QLoRA feasibility review

### Scope

- 无代码改动。
- Reviewed whether the current `examples/deepscaler` training path can use quantization to mitigate the `num_generations=4` actor compile HBM/sflag issue without changing `total_generation_steps`.

### Changed files

1. `develop.md`

### Validation

- `rg -n "train-with-lora|lora-rank|lora-alpha|weight_qtype|tile_size|LoraProvider|qwix|quant|qlora|nf4|int8" examples/deepscaler tunix tests -S`
- `sed -n '470,520p' examples/deepscaler/train_deepscaler_nb.py`
- `sed -n '640,760p' examples/deepscaler/train_deepscaler_nb.py`
- `sed -n '840,930p' examples/deepscaler/train_deepscaler_nb.py`
- `sed -n '1,140p' tunix/cli/base_config.yaml`
- `sed -n '1,220p' tunix/cli/utils/model.py`
- `sed -n '55,95p' tests/cli/utils/model_test.py`

### Validation results

- `examples/deepscaler/train_deepscaler_nb.py` currently exposes only standard LoRA flags:
  - `--train-with-lora`
  - `--lora-rank`
  - `--lora-alpha`
- Its `get_lora_model(...)` helper constructs `qwix.LoraProvider` with only `module_path`, `rank`, and `alpha`; it does not pass quantization-related kwargs such as `weight_qtype` or `tile_size`.
- The repository does have a QLoRA-style path in the generic CLI stack:
  - `tunix/cli/base_config.yaml` defines `lora_config.weight_qtype: "nf4"` and `tile_size: 256`
  - `tunix/cli/utils/model.py` forwards `weight_qtype` and `tile_size` into `qwix.LoraProvider`
  - `tests/cli/utils/model_test.py` covers a quantized case using `weight_qtype: "int8"`
- Conclusion: quantized LoRA support exists in the repo in general, but it is not wired into the current DeepScaler example entrypoint.

### Known risks / TODO

- The only no-code-change lever already available in DeepScaler is `--train-with-lora`; true QLoRA for this path would require a new branch in the DeepScaler LoRA model creation path.
- Even with quantized LoRA, this may reduce trainable-state / weight representation pressure but does not guarantee the actor train-step compile issue disappears; the failure was in actor-step TPU compile (`sflag`), not rollout initialization.

## 2026-03-08 - DeepScaler LoRA sanity check under sglang_jax

### Scope

- 无代码改动。
- Tested the only currently exposed lightweight DeepScaler training path (`--train-with-lora`) to see whether it can serve as an immediate substitute for quantized training under `num_generations=4`.

### Changed files

1. `develop.md`

### Validation

- `source .venv_sglang312/bin/activate && ... ./examples/deepscaler/run_train.sh --rollout-engine sglang_jax --rollout-tp 2 --num-generations 4 --num-batches 1 --num-epochs 1 --max-steps 1 --train-with-lora`

### Validation results

- The run did not reach the previous actor compile OOM point.
- It failed earlier during `RLCluster` rollout initialization with:
  - `RuntimeError: sglang_jax mappings not available for Qwen2.`
- This indicates that the currently exposed DeepScaler LoRA path is not yet compatible with the `sglang_jax` rollout setup used by the DeepScaler example.

### Known risks / TODO

- As of this check, `--train-with-lora` is not an immediate no-code workaround for the `num_generations=4` DeepScaler configuration under `sglang_jax`.
- If quantized LoRA is desired here, the practical path is still code changes in the DeepScaler entrypoint, likely together with rollout/model-mapping compatibility work for the LoRA-wrapped actor.

## 2026-03-08 - DeepScaler built-in dtype / quant knob analysis

### Scope

- 无代码改动。
- Reviewed only the existing DeepScaler script knobs related to dtype / quantization-like settings, without using LoRA and without code changes.

### Changed files

1. `develop.md`

### Validation

- `rg -n "dtype|bf16|float16|fp8|auto|reward_advantage|train_model_dtype|rollout.*dtype|kv-cache" examples/deepscaler/train_deepscaler_nb.py examples/deepscaler/run_train.sh -S`
- `sed -n '600,730p' examples/deepscaler/train_deepscaler_nb.py`
- `sed -n '730,860p' examples/deepscaler/train_deepscaler_nb.py`
- `sed -n '1,140p' examples/deepscaler/run_train.sh`

### Validation results

- The current DeepScaler script exposes these precision knobs:
  - `--train-dtype fp32|bf16`
  - `--reward-advantage-dtype fp32|bf16`
  - `--rollout-sglang-jax-dtype auto|float32|bfloat16|float16`
  - `--rollout-sglang-jax-kv-cache-dtype auto|bf16|fp8_e5m2|fp8_e4m3`
- Only `rollout-sglang-jax-kv-cache-dtype=fp8_*` is an actual lower-precision / quantization-like setting in the current no-code DeepScaler path.
- The actor/reference training path does not expose int8/nf4/fp8 weight quantization; it is limited to `fp32` or `bf16`, and the shell default already uses `bf16`.
- Therefore, the current no-code dtype levers mostly help rollout memory, not the actor train-step compile path that previously failed.

### Known risks / TODO

- Because the observed failure was in the actor train-step TPU compile (`sflag`), changing only rollout dtype or rollout KV-cache dtype is unlikely to resolve the core issue.
- The only actor-side precision improvement already available without code changes is ensuring `--train-dtype bf16` and `--reward-advantage-dtype bf16`, which are already the shell defaults.

## 2026-03-08 - DeepScaler rollout vs actor resource-control knob review

### Scope

- 无代码改动。
- Reviewed which existing DeepScaler flags actually change rollout-vs-actor resource usage, versus those that only change rollout throughput.

### Changed files

1. `develop.md`

### Validation

- `rg -n "mesh-fsdp|mesh-tp|rollout-tp|rollout-dp|grpo-max-concurrency|rollout-prompt-batch-size|fast-path|offload-to-cpu|colocated|share" examples/deepscaler/train_deepscaler_nb.py tunix/rl tunix/generate -S`
- `rg -n "mem_fraction_static|rollout_sglang_jax_mem_fraction_static|hbm_utilization|swap_space|rollout_tp_override|create_device_mesh\\(|role_to_mesh" examples/deepscaler/train_deepscaler_nb.py tunix/rl tunix/generate -S`
- `sed -n '190,260p' examples/deepscaler/train_deepscaler_nb.py`
- `sed -n '360,460p' examples/deepscaler/train_deepscaler_nb.py`
- `sed -n '560,640p' examples/deepscaler/train_deepscaler_nb.py`
- `sed -n '770,810p' examples/deepscaler/train_deepscaler_nb.py`
- `sed -n '220,320p' tunix/rl/rl_cluster.py`

### Validation results

- The closest existing "rollout vs actor proportion" knobs for the current `sglang_jax` path are:
  - `--rollout-sglang-jax-mem-fraction-static` with default `0.2`
  - `--rollout-tp`
- `--rollout-sglang-jax-mem-fraction-static` controls how much static memory the `sglang_jax` rollout side reserves.
- `--rollout-tp` controls how many devices are used in the rollout mesh; DeepScaler builds the rollout mesh from a subset of the training-mesh devices.
- `--mesh-fsdp` and `--mesh-tp` change the actor/reference training mesh geometry, not a direct rollout/actor split ratio.
- `--rollout-prompt-batch-size` and `--grpo-max-concurrency` mainly affect rollout pressure / throughput, not the actor train-step compile shape.

### Known risks / TODO

- These rollout-side knobs can reduce rollout memory pressure, but the previously observed failure was in the actor train-step TPU compile (`sflag`), so they may not fix the core issue by themselves.
- If a minimal no-code experiment is desired, the lowest-risk rollout-side levers are lowering `--rollout-sglang-jax-mem-fraction-static` and possibly lowering `--rollout-prompt-batch-size`.

## 2026-03-08 - DeepScaler rollout memory-fraction / prompt-batch experiment

### Scope

- 无代码改动。
- Tested whether reducing rollout-side static memory reservation and rollout prompt batch size helps the `num_generations=4` DeepScaler actor compile failure.

### Changed files

1. `develop.md`

### Validation

- `source .venv_sglang312/bin/activate && ... ./examples/deepscaler/run_train.sh --rollout-engine sglang_jax --rollout-tp 2 --num-generations 4 --rollout-sglang-jax-mem-fraction-static 0.1 --rollout-prompt-batch-size 2 --num-batches 1 --num-epochs 1 --max-steps 1`

### Validation results

- The run completed `sglang_jax` extend/decode precompile and entered rollout/reward computation.
- It also reached `Actor Training: 0/1`, so the reduced rollout settings did not break the training pipeline.
- However, the run still failed in the same actor train-step compile location:
  - `partial_train_step(train_example)`
  - `jax.errors.JaxRuntimeError: RESOURCE_EXHAUSTED`
  - `Ran out of memory in memory space sflag`
- The reported compile pressure was effectively unchanged from the previous baseline:
  - `Used 2.3K of 2.0K sflag`
  - exceeded by `344B`

### Known risks / TODO

- Lowering `rollout_sglang_jax_mem_fraction_static` from `0.2` to `0.1` and lowering rollout prompt batch size from `4` to `2` did not change the actor compile bottleneck.
- This suggests the core issue is actor-step compile shape rather than rollout-side reserved memory.

## 2026-03-08 - DeepScaler rollout_tp=1 experiment

### Scope

- 无代码改动。
- Tested whether reducing the `sglang_jax` rollout mesh from two devices to one device changes the `num_generations=4` actor compile failure.

### Changed files

1. `develop.md`

### Validation

- `source .venv_sglang312/bin/activate && ... ./examples/deepscaler/run_train.sh --rollout-engine sglang_jax --rollout-tp 1 --num-generations 4 --rollout-sglang-jax-mem-fraction-static 0.1 --rollout-prompt-batch-size 2 --num-batches 1 --num-epochs 1 --max-steps 1`

### Validation results

- The run used `rollout mesh shape: (1, 1)` and completed `sglang_jax` extend/decode precompile successfully.
- It progressed through rollout/reward computation and reached `Actor Training: 0/1`.
- It then failed at the same actor train-step compile point with the same TPU `sflag` compile OOM:
  - `partial_train_step(train_example)`
  - `Used 2.3K of 2.0K sflag`
  - exceeded by `344B`
- Therefore, reducing rollout device count did not materially change the failure mode.

### Known risks / TODO

- The current evidence indicates that shrinking rollout-side resource usage is not enough to make `num_generations=4 + total_generation_steps=7680` fit in the current actor compile shape.
- The next viable levers are likely actor-side or algorithm-shape changes rather than further rollout-side resource tuning.

## 2026-03-08 - DeepScaler next-step recommendation after rollout-side experiments

### Scope

- 无代码改动。
- Summarized the practical next steps after confirming that rollout-side resource knobs do not change the `num_generations=4` actor compile failure.

### Changed files

1. `develop.md`

### Validation

- No new command was run in this step.
- Recommendation is based on the earlier `num_generations=4` DeepScaler runs, including:
  - baseline compile failure
  - alternative mesh checks
  - rollout memory-fraction / prompt-batch reduction
  - `rollout_tp=1`

### Validation results

- All tested rollout-side reductions preserved rollout precompile and training-pipeline progress, but none changed the actor train-step compile error.
- The compile failure remained at the same location with the same TPU `sflag` pressure (`2.3K / 2.0K`, exceeded by `344B`).
- Therefore, further rollout-side tuning is unlikely to solve the problem.

### Known risks / TODO

- The remaining promising no-code lever is actor-shape reduction that does not change `total_generation_steps`, e.g. reducing `max_prompt_length`.
- If `num_generations=4` must be kept and actor-shape reduction still fails, the likely conclusion is that this setup is not feasible in the current full-finetune DeepScaler path without changing the training regime or adding new code support.

## 2026-03-08 - DeepScaler official-8k constraint assessment

### Scope

- 无代码改动。
- Re-assessed the remaining options under the stricter user constraint:
  - keep official 8k-aligned sequence setting
  - keep full finetune
  - keep `num_generations=4`
  - no code changes

### Changed files

1. `develop.md`

### Validation

- No new command was run in this step.
- Recommendation is based on all earlier DeepScaler runs and on the current script defaults / argument semantics.

### Validation results

- Under these constraints, the actor-side single-step shape is already near its minimum:
  - `train_micro_batch_size=1` cannot be reduced further
  - `num_generations=4` is fixed by experiment design
  - the official 8k-aligned prompt+generation length is fixed by user requirement
- The previously tested no-code levers have all failed to change the actor compile bottleneck:
  - rollout-side memory fraction
  - rollout prompt batch size
  - rollout TP
  - training mesh reshaping
  - existing dtype knobs
- Therefore, there is no credible remaining no-code path in the current DeepScaler full-finetune script to make this exact setup fit.

### Known risks / TODO

- If the exact `official-8k + full-finetune + num_generations=4` setup must be preserved, the next step necessarily moves into code or regime changes rather than shell-level tuning.
- The most practical fallback without code changes remains reverting the comparison to `num_generations=2`.

## 2026-03-08 - DeepScaler DBC choice under num_generations=2

### Scope

- 无代码改动。
- Re-evaluated which DBC variant is worth testing after reverting DeepScaler back to `num_generations=2`.

### Changed files

1. `develop.md`

### Validation

- `sed -n '500,560p' tunix/rl/rl_cluster.py`
- `sed -n '1,180p' tunix/rl/self_inf_trainer.py`
- `sed -n '1,140p' tunix/rl/robust_trainer.py`

### Validation results

- `rl_cluster.py` selects:
  - `SelfInfTrainer` only when `use_dynamic_batch_curation` is enabled and `TUNIX_DBC_VARIANT=self_inf`
  - otherwise `RobustTrainer` for standard DBC
- Under the current DeepScaler default geometry:
  - `train_micro_batch_size=1`
  - `num_generations=2`
  - actor-step DBC window size is `2`
- In this geometry:
  - `outlier-l2` has very weak filtering power because it computes `cutoff = mean + threshold * std` over only two samples
  - `self-inf-batch` and `self-inf-group` collapse to the same behavior, because group scope reshapes the two trajectories into exactly one group of size `2`
- Therefore, the only meaningful experiment pair is:
  - `baseline`
  - one self-influence variant (preferably labeled `self-inf-group` for continuity with prior experiments)

### Known risks / TODO

- With only two trajectories per actor step, even self-influence curation is testing a very local signal: agreement between the two generations from the same prompt.
- Running both `self-inf-batch` and `self-inf-group` would be redundant in the current geometry.

## 2026-03-08 - Self-inf-group filtering behavior at group size 2

### Scope

- 无代码改动。
- Clarified whether `self-inf-group` can actually filter samples when `num_generations=2`, i.e. each GRPO group contains only two trajectories.

### Changed files

1. `develop.md`

### Validation

- No new command was run in this step.
- Analysis is based on the existing `SelfInfTrainer` implementation already inspected in `tunix/rl/self_inf_trainer.py`.

### Validation results

- `self-inf-group` computes each sample score as the dot product between that sample gradient and its group-mean gradient.
- With group size `2`, if the two per-sample gradients are `g1` and `g2`, then the group mean is:
  - `m = (g1 + g2) / 2`
- The two keep/drop scores become:
  - `score1 = g1 · m = (||g1||^2 + g1·g2) / 2`
  - `score2 = g2 · m = (||g2||^2 + g1·g2) / 2`
- Because the default threshold is `0.0`, a sample is dropped only when its score is negative.
- Therefore, filtering is still possible with group size `2`, but it requires strong anti-alignment between the two gradients, especially when their norms are similar.
- If the two gradients have equal norm, both scores are always non-negative, so no filtering happens.
- In practice, with group size `2`, `self-inf-group` behaves more like a detector for highly contradictory generation pairs than a broad batch-curation mechanism.

### Known risks / TODO

- Under the current DeepScaler geometry, `self-inf-group` can filter, but the skip rate may be low unless the two generations for a prompt produce sharply conflicting gradients.
- This reinforces the recommendation to compare only `baseline` vs one self-influence variant, and to inspect `skipped_samples` / `self_inf_kept_fraction` rather than assuming the curation is active.

## 2026-03-08 - DeepScaler self-inf-group command feasibility check

### Scope

- 无代码改动。
- Verified whether the current `examples/deepscaler` entrypoint can enable `self-inf-group` purely via command-line arguments or environment variables.

### Changed files

1. `develop.md`

### Validation

- `rg -n "use_dynamic_batch_curation|curation_threshold|TUNIX_DBC_VARIANT|TUNIX_DBC_SELF_INF_SCOPE|TUNIX_GRPO_NUM_GENERATIONS|SelfInfTrainer|RobustTrainer" examples/deepscaler/train_deepscaler_nb.py my_example/train.py my_example/config.py tunix/rl/rl_cluster.py -S`
- `sed -n '900,980p' examples/deepscaler/train_deepscaler_nb.py`
- `sed -n '100,140p' my_example/train.py`
- `sed -n '150,180p' my_example/config.py`

### Validation results

- `examples/deepscaler/train_deepscaler_nb.py` currently does not expose DBC CLI flags.
- Its `RLTrainingConfig(...)` construction does not pass:
  - `use_dynamic_batch_curation`
  - `curation_threshold`
- `rl_cluster.py` only selects `SelfInfTrainer` when both conditions are true:
  - `use_dynamic_batch_curation=True`
  - `TUNIX_DBC_VARIANT=self_inf`
- Therefore, setting only environment variables is insufficient for DeepScaler today; the entrypoint never turns on `use_dynamic_batch_curation`.

### Known risks / TODO

- The current DeepScaler example cannot run `self-inf-group` by command alone.
- To make the comparison runnable, the DeepScaler entrypoint needs additional wiring similar to `my_example`, but this requires code changes.

## 2026-03-08 - DeepScaler DBC CLI wiring and agentic GRPO compatibility fixes

### Scope

- 代码改动。
- Implemented `self-inf-group` CLI wiring for `examples/deepscaler`.
- Added the minimum agentic GRPO compatibility fixes required for DeepScaler DBC to run end-to-end.
- Added a DeepScaler README example for the new DBC command.

### Changed files

1. `examples/deepscaler/train_deepscaler_nb.py`
2. `tunix/rl/experimental/agentic_grpo_learner.py`
3. `examples/deepscaler/README.md`
4. `develop.md`

### Validation

- `source .venv_sglang312/bin/activate && python -m py_compile examples/deepscaler/train_deepscaler_nb.py tunix/rl/experimental/agentic_grpo_learner.py`
- `source .venv_sglang312/bin/activate && python examples/deepscaler/train_deepscaler_nb.py --help | rg "use-dynamic-batch-curation|use-dbc-outlier-l2|use-dbc-self-inf-batch|use-dbc-self-inf-group|curation-threshold" -n`
- `source .venv_sglang312/bin/activate && python examples/deepscaler/train_deepscaler_nb.py --use-dbc-self-inf-batch --use-dbc-self-inf-group`
- `source .venv_sglang312/bin/activate && python examples/deepscaler/train_deepscaler_nb.py --model-path <local model> --train-dataset-path <local train data> --test-dataset-path <local test data> --checkpoint-dir /tmp/deepscaler_ckpt_20260308_035419 --metrics-log-dir /tmp/deepscaler_tb_20260308_035419 --mesh-fsdp 2 --mesh-tp 2 --rollout-engine vanilla --smoke-test --use-dynamic-batch-curation --use-dbc-self-inf-group`
- `source .venv_sglang312/bin/activate && python - <<'PY' ... EventAccumulator('/tmp/deepscaler_tb_20260308_035419') ... PY`
- `source .venv_sglang312/bin/activate && python examples/deepscaler/train_deepscaler_nb.py --model-path <local model> --train-dataset-path <local train data> --test-dataset-path <local test data> --checkpoint-dir /tmp/deepscaler_ckpt_20260308_035838 --metrics-log-dir /tmp/deepscaler_tb_20260308_035838 --mesh-fsdp 2 --mesh-tp 2 --rollout-engine vanilla --smoke-test`

### Validation results

- `examples/deepscaler/train_deepscaler_nb.py` now exposes DBC flags and enforces expected mutual exclusion for self-inf variants.
- DeepScaler now forwards:
  - `use_dynamic_batch_curation`
  - `curation_threshold`
  into `RLTrainingConfig`.
- DeepScaler now sets and clears the self-inf environment variables needed by `rl_cluster.py`:
  - `TUNIX_DBC_VARIANT`
  - `TUNIX_DBC_SELF_INF_SCOPE`
  - `TUNIX_GRPO_NUM_GENERATIONS`
- `agentic_grpo_learner.py` was aligned with standard GRPO behavior by:
  - passing only `train_example` into the actor trainer input dict
  - normalizing single-sample tensors with `jnp.atleast_2d/1d` in agentic GRPO loss
  - registering DBC-related metrics in `with_rl_metrics_to_log(...)`
- The DeepScaler DBC smoke run completed successfully with exit code `0`.
- The resulting event file contained the expected self-inf metrics:
  - `actor/train/self_inf_dot_mean`
  - `actor/train/self_inf_dot_std`
  - `actor/train/self_inf_kept_fraction`
  - `actor/train/skipped_samples`
- A matching vanilla baseline smoke run also completed successfully with exit code `0`, confirming the non-DBC path still works after the compatibility fixes.

### Known risks / TODO

- `examples/deepscaler/run_train.sh` still unconditionally passes `--enable-rollout-fast-path`, so using that wrapper with `--rollout-engine vanilla` remains incompatible; validation therefore used direct `train_deepscaler_nb.py` invocations for vanilla smoke.
- The new DeepScaler CLI also exposes outlier-L2 flags, but this turn only fully validated the `self-inf-group` path that the user requested.

## 2026-03-08 - DeepScaler standard wrapper self-inf-group sanity check

### Scope

- 无代码改动。
- Performed an additional sanity check using the actual user-facing wrapper command shape (`run_train.sh` with `sglang_jax`) after the DBC fixes landed.

### Changed files

1. `develop.md`

### Validation

- `source .venv_sglang312/bin/activate && RUN_TS=$(date +%Y%m%d_%H%M%S) && CHECKPOINT_DIR=/tmp/deepscaler_ckpt_${RUN_TS} METRICS_LOG_DIR=/tmp/deepscaler_tb_${RUN_TS} ./examples/deepscaler/run_train.sh --smoke-test --use-dynamic-batch-curation --use-dbc-self-inf-group`

### Validation results

- The wrapper path successfully passed:
  - argument parsing
  - model / dataset loading
  - `sglang_jax` extend precompile
  - `sglang_jax` decode precompile
  - rollout / reward computation
  - entry into actor training
- The run was then manually interrupted to avoid executing the full `315` steps currently implied by the wrapper defaults.
- This interruption was intentional; it does not indicate a DBC regression.

### Known risks / TODO

- `run_train.sh --smoke-test` still inherits `MAX_STEPS=315` from the wrapper defaults, so it is not currently a true one-step smoke through the wrapper path.
- The strongest completion proof remains the successful direct `train_deepscaler_nb.py --rollout-engine vanilla --smoke-test` runs, which verified both:
  - `self-inf-group` end-to-end completion
  - baseline end-to-end completion

## 2026-03-09 - GitHub sync status check

### Scope

- 无代码改动。
- Checked whether the current working tree contents are fully reflected on GitHub for the active branch.

### Changed files

1. `develop.md`

### Validation

- `git fetch origin`
- `git rev-list --left-right --count origin/my-changes...HEAD`
- `git status --short`
- `git log --oneline --decorate -n 5 HEAD`

### Validation results

- `HEAD` and `origin/my-changes` are at the same commit: `1a357f7c15a1a6ad3582a97dc983698d414a6405`.
- The working tree is not clean, so the current local contents are not fully on GitHub.
- Modified tracked files currently not pushed as committed content:
  - `develop.md`
  - `examples/deepscaler/README.md`
  - `examples/deepscaler/train_deepscaler_nb.py`
  - `tunix/rl/experimental/agentic_grpo_learner.py`
- Untracked paths also exist locally and are not on GitHub unless added and pushed later.

### Known risks / TODO

- Any conclusion about "already synced to GitHub" only applies to committed history on `origin/my-changes`; local uncommitted and untracked content remains outside GitHub.

## 2026-03-09 - DeepScaler max prompt length behavior analysis

### Scope

- 无代码改动。
- Analyzed what happens in `examples/deepscaler` training when a prompt exceeds `--max-prompt-length`, and whether skipping such samples is feasible.

### Changed files

1. `develop.md`

### Validation

- `rg -n "max-prompt-length|max_prompt_length|prompt length|prompt_length" examples/deepscaler tunix -S`
- `sed -n '458,490p' examples/deepscaler/train_deepscaler_nb.py`
- `sed -n '742,800p' examples/deepscaler/train_deepscaler_nb.py`
- `sed -n '896,910p' examples/deepscaler/train_deepscaler_nb.py`
- `sed -n '695,718p' tunix/generate/sampler.py`
- `sed -n '25,55p' tunix/rl/agentic/utils.py`

### Validation results

- The DeepScaler training entrypoint does not currently filter overlong prompts before batching.
- Overlong prompts can reach rollout, where sampler/cache constraints may fail first.
- If execution proceeds, the training-side agentic padding path truncates prompts from the left to `max_prompt_length`.
- Skipping such samples is feasible by adding a DeepScaler-specific filtering branch before batching, without changing baseline CLI structure.

### Known risks / TODO

- Any future fix should preserve the existing baseline command behavior and only add a branch for the new filtering behavior, per repo instructions.

## 2026-03-09 - DeepScaler skip overlong prompts

### Scope

- Added a DeepScaler-specific data filtering branch so prompts longer than `--max-prompt-length` are skipped before batching and rollout.
- Kept the existing CLI shape and did not touch `tunix/rl/robust_trainer.py` or `RLTrainingConfig`.

### Changed files

1. `examples/deepscaler/train_deepscaler_nb.py`
2. `develop.md`

### Validation

- `python -m py_compile examples/deepscaler/train_deepscaler_nb.py`
- `git diff -- examples/deepscaler/train_deepscaler_nb.py`
- `nl -ba examples/deepscaler/train_deepscaler_nb.py | sed -n '458,525p'`

### Validation results

- Syntax check passed.
- `create_datasets()` now computes each prompt's token length after chat templating, filters out rows whose `prompt_length` exceeds `max_prompt_length`, prints skip counts, removes the temporary `prompt_length` column, and only then converts the data to `grain.MapDataset`.
- `run_training()` now passes `runtime["max_prompt_length"]` into `create_datasets()`, so the filter follows the effective runtime value, including smoke-test clamping.

### Known risks / TODO

- I did not run a full DeepScaler training smoke after this change; only syntax and local diff validation were completed.
- If a dataset split is fully filtered out by a very small `max_prompt_length`, downstream training/eval may still fail due to empty batches.

## 2026-03-09 - DeepScaler prompt filter scope clarification

### Scope

- 无代码改动。
- Clarified when the DeepScaler overlong-prompt filter is active and which runtime knobs affect it.

### Changed files

1. `develop.md`

### Validation

- `nl -ba examples/deepscaler/train_deepscaler_nb.py | sed -n '458,518p'`
- `nl -ba examples/deepscaler/train_deepscaler_nb.py | sed -n '742,777p'`
- `nl -ba examples/deepscaler/train_deepscaler_nb.py | sed -n '922,927p'`

### Validation results

- The filter is active in the standard `run_training()` path whenever `max_prompt_length` is set to a positive value.
- In the current CLI, that means it applies for normal runs and smoke runs; smoke mode only changes the effective threshold by clamping it to at most `512`.
- The filter is independent of DBC flags, rollout engine choice, and most other training hyperparameters.

### Known risks / TODO

- A custom caller that bypasses `run_training()` or passes `max_prompt_length=None` / `<=0` into `create_datasets()` would bypass the filter.

## 2026-03-09 - DeepScaler overlong-prompt smoke test

### Scope

- 无代码改动。
- Ran a smoke test to validate that the new overlong-prompt filtering branch executes in the real DeepScaler training path.

### Changed files

1. `develop.md`

### Validation

- Prompt-length distribution probe:
  - `source .venv_sglang312/bin/activate && python - <<'PY' ... PY`
- Direct CPU smoke command:
  - `source .venv_jax081/bin/activate && export JAX_PLATFORMS=cpu && export TOKENIZERS_PARALLELISM=false && python -u examples/deepscaler/train_deepscaler_nb.py --model-path /home/lhf_hongfu_gmail_com/.cache/huggingface/hub/models--deepseek-ai--DeepSeek-R1-Distill-Qwen-1.5B/snapshots/ad9f0ae0864d7fbcd1cd905e3c6c5b069cc8b562 --train-dataset-path /home/lhf_hongfu_gmail_com/.cache/huggingface/hub/datasets--agentica-org--DeepScaleR-Preview-Dataset/snapshots/b6ae8c60f5c1f2b594e2140b91c49c9ad0949e29/deepscaler.json --test-dataset-path /home/lhf_hongfu_gmail_com/.cache/huggingface/hub/datasets--HuggingFaceH4--aime_2024/snapshots/2fe88a2f1091d5048c0f36abc874fb997b3dd99a/data/train-00000-of-00001.parquet --checkpoint-dir /tmp/deepscaler_ckpt_filter_smoke_$(date +%Y%m%d_%H%M%S) --metrics-log-dir /tmp/deepscaler_tb_filter_smoke_$(date +%Y%m%d_%H%M%S) --mesh-fsdp 1 --mesh-tp 1 --rollout-engine vanilla --batch-size 1 --mini-batch-size 1 --train-micro-batch-size 1 --num-batches 1 --num-test-batches 1 --num-epochs 1 --max-steps 1 --eval-every-n-steps 1 --num-generations 2 --max-prompt-length 128 --total-generation-steps 8 --top-p 1.0 --top-k 50 --smoke-test`

### Validation results

- TPU-backed smoke could not be used in this session because TPU initialization failed in both local environments:
  - one path reported `libtpu` multi-process lockfile initialization failure
  - another path reported `/dev/vfio/0` busy
- CPU fallback smoke completed successfully with exit code `0`.
- The new filter branch executed in the real training path and printed:
  - `Filtered overlong prompts (max_prompt_length=128): train skipped 7907/40315, test skipped 10/30.`
- The run progressed through:
  - dataset preprocessing
  - overlong prompt filtering
  - model loading
  - rollout / actor training initialization
  - one actor training step
  - normal process exit
- An earlier CPU smoke attempt failed before completion because `--num-generations 1` violates the GRPO config requirement (`num_generations > 1`).
- Another earlier CPU smoke attempt reached rollout and exposed an unrelated vanilla sampling issue with `top_k=-1`; switching to `--top-k 50` resolved that for the smoke path.

### Known risks / TODO

- This validation used a CPU fallback and a deliberately reduced geometry (`mesh 1x1`, `batch-size 1`, `total-generation-steps 8`, `max_prompt_length 128`), so it proves the filter branch and end-to-end control flow, not TPU performance characteristics.
- `run_train.sh` still defaults `TOP_K=-1`; for direct vanilla rollout smoke in the current code, that value is not accepted by the vanilla sampler.

## 2026-03-09 - Pending push status check

### Scope

- 无代码改动。
- Checked which local changes are currently pending commit/push.

### Changed files

1. `develop.md`

### Validation

- `git status --short --branch`
- `git diff --name-only`
- `git ls-files --others --exclude-standard`

### Validation results

- Modified tracked files pending commit/push:
  - `develop.md`
  - `examples/deepscaler/README.md`
  - `examples/deepscaler/train_deepscaler_nb.py`
  - `tunix/rl/experimental/agentic_grpo_learner.py`
- Untracked content also exists locally, including virtual environments, local model/data directories, and test files.

### Known risks / TODO

- The untracked virtual environment and local artifact directories are large and should usually not be committed.

## 2026-03-09 - DeepScaler wrapper total generation steps default

### Scope

- Updated the `examples/deepscaler/run_train.sh` wrapper default `TOTAL_GENERATION_STEPS` from `7680` to `8192` to match the Python entrypoint default.

### Changed files

1. `examples/deepscaler/run_train.sh`
2. `develop.md`

### Validation

- `nl -ba examples/deepscaler/run_train.sh | sed -n '20,30p'`

### Validation results

- `run_train.sh` now defaults `TOTAL_GENERATION_STEPS` to `8192`.

### Known risks / TODO

- This change updates the wrapper default only; callers that explicitly export `TOTAL_GENERATION_STEPS` or pass `--total-generation-steps` still override it.

## 2026-03-10 - DeepScaler G=2/4/8 training-time scaling estimate

### Scope

- 无代码改动。
- Estimated wall-clock training-time multipliers for DeepScaler when only `NUM_GENERATIONS` changes and other parameters stay fixed.

### Changed files

1. `develop.md`

### Validation

- `nl -ba examples/deepscaler/run_train.sh | sed -n '19,30p'`
- `nl -ba tunix/rl/experimental/agentic_rl_learner.py | sed -n '302,392p'`
- `nl -ba tunix/rl/experimental/agentic_rl_learner.py | sed -n '844,912p'`

### Validation results

- Wrapper defaults remain:
  - `ROLLOUT_PROMPT_BATCH_SIZE=4`
  - `NUM_GENERATIONS=2`
  - `TRAIN_MICRO_BATCH_SIZE=1`
  - `NUM_BATCHES=315`
- Fast-path rollout expands each prompt into `rollout_prompt_batch_size * num_generations` requests.
- Actor training consumes `train_micro_batch_size * num_generations` sequences per logical micro-batch, with optional chunking only reducing peak memory, not total sequence count.
- Therefore, with prompt/completion lengths held roughly constant, total training compute scales approximately linearly with `NUM_GENERATIONS`.

### Known risks / TODO

- This is an engineering estimate based on code-path work scaling, not a completed timing benchmark for full `G=4` or `G=8` runs.
- Real wall time can exceed linear scaling if memory pressure lowers throughput or triggers rollout-side instability.

## 2026-03-10 - DeepScaler DBC command clarification

### Scope

- 无代码改动。
- Confirmed which Dynamic Batch Curation flags are wired into the DeepScaler entrypoint and recorded a default command that keeps `ROLLOUT_PROMPT_BATCH_SIZE` at its wrapper default.

### Changed files

1. `develop.md`

### Validation

- `rg -n "use_dynamic_batch_curation|use-dbc|curation_threshold" -S examples/deepscaler tunix/rl`
- `nl -ba examples/deepscaler/README.md | sed -n '117,144p'`
- `nl -ba examples/deepscaler/train_deepscaler_nb.py | sed -n '729,766p'`

### Validation results

- DeepScaler entrypoint supports:
  - `--use-dynamic-batch-curation`
  - `--use-dbc-outlier-l2`
  - `--use-dbc-self-inf-batch`
  - `--use-dbc-self-inf-group`
- Self-influence variants are mutually exclusive, and they cannot be combined with `--use-dbc-outlier-l2`.
- The DeepScaler README currently documents `--use-dbc-self-inf-group` as the DBC command on the default geometry.
- Omitting `ROLLOUT_PROMPT_BATCH_SIZE` keeps the wrapper default at `4`.

### Known risks / TODO

- No end-to-end DBC smoke was run in this step; this entry only confirms the supported CLI and default wrapper behavior.

## 2026-03-10 - DeepScaler G=8 command note

### Scope

- 无代码改动。
- Recorded the recommended `NUM_GENERATIONS=8` launch command for the DeepScaler path.

### Changed files

1. `develop.md`

### Validation

- `nl -ba examples/deepscaler/run_train.sh | sed -n '19,30p'`
- `nl -ba examples/deepscaler/README.md | sed -n '131,150p'`

### Validation results

- `run_train.sh` still defaults `ROLLOUT_PROMPT_BATCH_SIZE=4` when the env var is omitted.
- The actor-side chunking flag remains optional and can be enabled via `ACTOR_GENERATION_CHUNK_SIZE`.
- For `NUM_GENERATIONS=8`, using actor-side chunking is the least invasive way to reduce actor-side peak memory without changing rollout geometry.

### Known risks / TODO

- This note does not prove `NUM_GENERATIONS=8` will fit with default rollout geometry; rollout-side memory pressure can still be the limiting factor.

## 2026-03-10 - DeepScaler wrapper defaults changed to G=8

### Scope

- Updated the DeepScaler shell wrapper so the user no longer needs to prefix the command with `NUM_GENERATIONS=8` and `ACTOR_GENERATION_CHUNK_SIZE=2`.
- Adjusted the README so the documented default geometry matches the wrapper.

### Changed files

1. `examples/deepscaler/run_train.sh`
2. `examples/deepscaler/README.md`
3. `develop.md`

### Validation

- `nl -ba examples/deepscaler/run_train.sh | sed -n '19,26p'`
- `bash -n examples/deepscaler/run_train.sh`
- `nl -ba examples/deepscaler/README.md | sed -n '108,152p'`

### Validation results

- `run_train.sh` now defaults to:
  - `NUM_GENERATIONS=8`
  - `ACTOR_GENERATION_CHUNK_SIZE=2`
  - `ROLLOUT_PROMPT_BATCH_SIZE=4` unchanged
- The wrapper still allows external env vars to override those defaults.
- README references to the wrapper default geometry were updated accordingly.

### Known risks / TODO

- This changes the behavior of invoking `./examples/deepscaler/run_train.sh` with no extra env vars; runs that previously defaulted to `G=2` will now default to `G=8`.
- The wrapper default rollout work profile is now much heavier than before, so rollout-side OOM remains possible.

## 2026-03-10 - DeepScaler wrapper defaults confirmation

### Scope

- 无代码改动。
- Confirmed whether `--rollout-engine sglang_jax` and `--rollout-tp 2` are already covered by wrapper defaults.

### Changed files

1. `develop.md`

### Validation

- `nl -ba examples/deepscaler/run_train.sh | sed -n '19,24p'`

### Validation results

- `run_train.sh` already defaults:
  - `ROLLOUT_ENGINE=sglang_jax`
  - `ROLLOUT_TP=2`
- Those CLI flags can be omitted unless the user wants to override the defaults.

### Known risks / TODO

- None for this clarification step.

## 2026-03-10 - DeepScaler DBC wrapper default confirmation

### Scope

- 无代码改动。
- Confirmed whether the DBC flags are baked into `examples/deepscaler/run_train.sh`.

### Changed files

1. `develop.md`

### Validation

- `nl -ba examples/deepscaler/run_train.sh | sed -n '75,117p'`

### Validation results

- `run_train.sh` always forwards rollout and training geometry flags from wrapper defaults.
- DBC flags such as `--use-dynamic-batch-curation` and `--use-dbc-self-inf-group` are not injected by the wrapper.
- Those DBC flags only reach the Python entrypoint if passed explicitly via the shell command tail (`"$@"`).

### Known risks / TODO

- If the user wants DBC to become the wrapper default, the shell wrapper needs an explicit branch or env-controlled passthrough for those flags.

## 2026-03-10 - Added dedicated DeepScaler DBC wrapper

### Scope

- Added a new `examples/deepscaler/run_train_dbc.sh` wrapper.
- Kept `examples/deepscaler/run_train.sh` untouched in this step.
- The new wrapper hardcodes `--use-dynamic-batch-curation` and `--use-dbc-self-inf-group` so those flags are always forwarded.

### Changed files

1. `examples/deepscaler/run_train_dbc.sh`
2. `develop.md`

### Validation

- `bash -n examples/deepscaler/run_train_dbc.sh`
- `diff -u examples/deepscaler/run_train.sh examples/deepscaler/run_train_dbc.sh`

### Validation results

- New wrapper syntax is valid.
- The new wrapper inherits the same geometry defaults as the current `run_train.sh`.
- The only functional addition is a fixed DBC arg bundle:
  - `--use-dynamic-batch-curation`
  - `--use-dbc-self-inf-group`

### Known risks / TODO

- If callers append a conflicting DBC variant via extra CLI args, the Python entrypoint will reject the combination.
- The new wrapper inherits the current default heavy geometry (`NUM_GENERATIONS=8`, `ROLLOUT_PROMPT_BATCH_SIZE=4`), so rollout-side memory pressure still applies.

## 2026-03-10 - Pushed-contents summary request

### Scope

- 无代码改动。
- Confirmed the exact contents of pushed commit `24e3cf79dbbdb7193ba2d22c8e099e8bca06510a`.

### Changed files

1. `develop.md`

### Validation

- `git show --stat --summary --format=fuller 24e3cf79`
- `git show --name-only --format=oneline --no-renames 24e3cf79`

### Validation results

- The pushed commit contains 7 tracked-file changes:
  - `develop.md`
  - `examples/deepscaler/README.md`
  - `examples/deepscaler/run_train.sh`
  - `examples/deepscaler/run_train_dbc.sh`
  - `examples/deepscaler/train_deepscaler_nb.py`
  - `tunix/rl/experimental/agentic_rl_learner.py`
  - `tunix/rl/rl_cluster.py`
- Commit summary:
  - added actor-side generation chunking support
  - added a dedicated DeepScaler DBC wrapper
  - changed current `run_train.sh` defaults to `NUM_GENERATIONS=8` and `ACTOR_GENERATION_CHUNK_SIZE=2`
  - updated docs and development log

### Known risks / TODO

- This summary step does not include a fresh end-to-end training run after push.

## 2026-03-14 - DPO environment README check

### Scope

- 无代码改动。
- Checked what runtime environment `examples/dpo` expects and whether the README already documents it.

### Changed files

1. `develop.md`

### Validation

- `sed -n '1,140p' examples/dpo/README.md`
- `sed -n '1,220p' examples/dpo/run_qwen3_4b_ultrafeedback.sh`
- `sed -n '1,220p' pyproject.toml`

### Validation results

- `examples/dpo/README.md` already documents the dedicated DPO environment, Python version, install commands, required `HF_TOKEN`, and TPU assumptions.
- `examples/dpo/run_qwen3_4b_ultrafeedback.sh` matches the documented virtualenv path `/home/lhf_hongfu_gmail_com/.venvs/DPO`.
- `pyproject.toml` confirms the project requires Python `>=3.11`.

### Known risks / TODO

- README documents the intended environment, but this check did not perform a live training run or dependency import test in `/home/lhf_hongfu_gmail_com/.venvs/DPO`.

## 2026-03-14 - DPO environment setup

### Scope

- 无代码改动。
- Reused the existing `/home/lhf_hongfu_gmail_com/.venvs/DPO` virtualenv and aligned it with the `examples/dpo/README.md` setup instructions.

### Changed files

1. `develop.md`

### Validation

- `bash -lc 'source /home/lhf_hongfu_gmail_com/.venvs/DPO/bin/activate && python -m pip install -U pip'`
- `bash -lc 'source /home/lhf_hongfu_gmail_com/.venvs/DPO/bin/activate && python -m pip install -e ".[dev]"'`
- `bash -lc 'source /home/lhf_hongfu_gmail_com/.venvs/DPO/bin/activate && python -m pip install "jax[tpu]==0.8.1"'`
- `bash -lc 'source /home/lhf_hongfu_gmail_com/.venvs/DPO/bin/activate && python - <<\"PY\"\nimport jax\nimport tunix\nprint(\"jax\", jax.__version__)\nprint(\"backend\", jax.default_backend())\nprint(\"devices\", jax.device_count())\nprint(\"tunix_import\", tunix.__file__)\nPY'`
- `bash -lc 'source /home/lhf_hongfu_gmail_com/.venvs/DPO/bin/activate && python -m pip show jax jaxlib libtpu google-tunix | sed -n "1,120p"'`

### Validation results

- The existing `DPO` virtualenv is active and uses Python `3.11.13`.
- Tunix is installed in editable mode from `/home/lhf_hongfu_gmail_com/tunix`.
- JAX stack is aligned to the documented TPU setup:
  - `jax==0.8.1`
  - `jaxlib==0.8.1`
  - `libtpu==0.0.30`
- Runtime sanity check succeeded with:
  - `backend tpu`
  - `devices 4`

### Known risks / TODO

- This step did not execute `./examples/dpo/run_qwen3_4b_ultrafeedback.sh smoke`; running the trainer still requires a valid `HF_TOKEN` in `.env` or the shell environment.

## 2026-03-14 - DPO smoke run check

### Scope

- 无代码改动。
- Ran the DPO smoke command to verify environment, token loading, model download, trainer startup, and first eval/training transition.

### Changed files

1. `develop.md`

### Validation

- `bash -lc 'source /home/lhf_hongfu_gmail_com/.venvs/DPO/bin/activate && ./examples/dpo/run_qwen3_4b_ultrafeedback.sh smoke'`
- `find runs/dpo_qwen3_4b_ultrafeedback_smoke -maxdepth 3 -type f | sort | tail -n 40`
- `du -sh runs/dpo_qwen3_4b_ultrafeedback_smoke`

### Validation results

- Smoke run successfully:
  - loaded `HF_TOKEN` from `my_example/.env`
  - downloaded `Qwen/Qwen3-4B-Instruct-2507`
  - initialized the DPO trainer and checkpoint manager
  - skipped WandB backend cleanly because `wandb` is not installed
  - completed initial eval with `Train step 0 eval loss: 0.691406 - eval perplexity: 2.000000`
  - entered the training loop and created TensorBoard event files under `runs/dpo_qwen3_4b_ultrafeedback_smoke/tensorboard`
- The smoke process was manually stopped after confirming the run had passed initialization and started training, to avoid holding TPU resources for the rest of the compile/train cycle.

### Known risks / TODO

- This verification did not wait for all `20` smoke steps to complete, so it does not yet prove end-of-run cleanup or LoRA merge/export behavior.

## 2026-03-14 - DPO DBC integration assessment

### Scope

- 无代码改动。
- Assessed whether Dynamic Batch Curation should be wired into `examples/dpo` and where it would need to land in the DPO stack.

### Changed files

1. `develop.md`

### Validation

- `sed -n '1,260p' tunix/sft/dpo/dpo_trainer.py`
- `sed -n '1,340p' tunix/sft/peft_trainer.py`
- `sed -n '1,260p' tunix/rl/robust_trainer.py`
- `sed -n '520,610p' tunix/rl/rl_cluster.py`
- `sed -n '1,220p' examples/dpo/qwen3_4b_ultrafeedback.yaml`

### Validation results

- Existing DBC wiring is RL-only:
  - `tunix/rl/robust_trainer.py` subclasses `tunix.rl.trainer.Trainer`
  - `tunix/rl/rl_cluster.py` selects `RobustTrainer` only for RL actor training
- DPO uses `tunix/sft/dpo/dpo_trainer.py`, which subclasses `tunix/sft/peft_trainer.PeftTrainer`, so it does not pass through the RL trainer selection path.
- The current DPO baseline config uses `batch_size: 1` with `gradient_accumulation_steps: 8`, so per-sample DBC on the current micro-batch would have no real filtering effect because each train step sees only one sample before accumulation.
- If DBC is ever added to DPO, the correct landing point is a DPO/SFT-side trainer branch, not the existing RL `RobustTrainer`.

### Known risks / TODO

- A useful DPO DBC design likely needs either:
  - larger per-step micro-batches (`batch_size > 1`), or
  - a new accumulation-aware curation design that filters across multiple micro-steps before optimizer update.

## 2026-03-14 - DPO cross-accumulation DBC implementation

### Scope

- Implemented DPO-side Dynamic Batch Curation that filters per-sample gradient outliers across a full gradient-accumulation window before one optimizer update.
- Switched the `examples/dpo` baseline from `batch_size=1, gradient_accumulation_steps=8` to `batch_size=2, gradient_accumulation_steps=4`, preserving the effective batch size of `8`.
- Added DPO example/docs coverage for enabling DBC via config overrides.

### Changed files

1. `develop.md`
2. `examples/dpo/README.md`
3. `examples/dpo/qwen3_4b_ultrafeedback.yaml`
4. `examples/dpo/run_qwen3_4b_ultrafeedback.sh`
5. `tests/cli/dpo_main_test.py`
6. `tests/sft/dpo/dpo_trainer_test.py`
7. `tunix/__init__.py`
8. `tunix/cli/dpo_main.py`
9. `tunix/sft/dpo/dpo_trainer.py`

### Validation

- `bash -lc 'source /home/lhf_hongfu_gmail_com/.venvs/DPO/bin/activate && python -m py_compile tunix/cli/dpo_main.py tunix/sft/dpo/dpo_trainer.py tests/cli/dpo_main_test.py tests/sft/dpo/dpo_trainer_test.py'`
- `bash -lc 'source /home/lhf_hongfu_gmail_com/.venvs/DPO/bin/activate && python tests/cli/dpo_main_test.py'`
- `bash -lc 'source /home/lhf_hongfu_gmail_com/.venvs/DPO/bin/activate && python tests/sft/dpo/dpo_trainer_test.py'`
- `bash -lc 'source /home/lhf_hongfu_gmail_com/.venvs/DPO/bin/activate && RUN_TS=$(date +%Y%m%d_%H%M%S) && ./examples/dpo/run_qwen3_4b_ultrafeedback.sh smoke dpo_config.use_dynamic_batch_curation=true dpo_config.curation_threshold=3.0 training_config.max_steps=2 training_config.eval_every_n_steps=1 training_config.checkpoint_root_directory=/tmp/dpo_dbc_smoke_${RUN_TS}/checkpoints training_config.metrics_logging_options.log_dir=/tmp/dpo_dbc_smoke_${RUN_TS}/tensorboard merged_model_output_dir=/tmp/dpo_dbc_smoke_${RUN_TS}/merged_lora'`

### Validation results

- `tunix/sft/dpo/dpo_trainer.py` now contains:
  - per-sample DPO/ORPO loss helpers
  - accumulation-window curation aggregation
  - `CuratedDPOTrainer` with manual cross-micro-step gradient curation
- `tunix/cli/dpo_main.py` now selects `CuratedDPOTrainer` when `dpo_config.use_dynamic_batch_curation=true`.
- `examples/dpo` baseline now uses `batch_size=2` and `gradient_accumulation_steps=4`; smoke overrides match those values.
- `tests/cli/dpo_main_test.py`: passed.
- `tests/sft/dpo/dpo_trainer_test.py`: passed, including:
  - outlier-filter aggregation math
  - equivalence to standard grad accumulation when threshold is effectively disabled
- End-to-end DBC smoke validation:
  - command reached `CuratedDPOTrainer`
  - passed step-0 eval without the earlier DBC/eval metric crash
  - created TensorBoard output under `/tmp/dpo_dbc_smoke_20260314_191658/tensorboard`
  - the temporary smoke process was then terminated manually to release TPU resources

### Known risks / TODO

- The curated DPO path currently skips TFLOPs measurement because the existing utility assumes a single `train_step(model, optimizer, batch)` signature.
- End-to-end validation confirmed startup, eval, and active metric output for the DBC example path, but it did not wait for the temporary `max_steps=2` smoke run to fully finish and merge/export LoRA outputs.

## 2026-03-15 - DPO baseline command and hyperparameter check

### Scope

- 无代码改动。
- Confirmed the current non-DBC `examples/dpo` full training command and baseline hyperparameters from the launcher, README, and YAML config.

### Changed files

1. `develop.md`

### Validation

- `sed -n '1,220p' examples/dpo/README.md`
- `sed -n '1,220p' examples/dpo/qwen3_4b_ultrafeedback.yaml`
- `sed -n '1,220p' examples/dpo/run_qwen3_4b_ultrafeedback.sh`

### Validation results

- The normal training command remains `./examples/dpo/run_qwen3_4b_ultrafeedback.sh full`.
- The current baseline keeps effective batch size `8` via `batch_size=2` and `gradient_accumulation_steps=4`.
- The recipe still targets `Qwen/Qwen3-4B-Instruct-2507` on `HuggingFaceH4/ultrafeedback_binarized` with LoRA DPO.

### Known risks / TODO

- None for this verification-only task.

## 2026-03-15 - DPO README outlier_l2 full command

### Scope

- Added the missing `full` training example for DPO `outlier_l2` curation to the example README.

### Changed files

1. `develop.md`
2. `examples/dpo/README.md`

### Validation

- `sed -n '1,200p' examples/dpo/README.md`

### Validation results

- `examples/dpo/README.md` now documents three `full` launcher patterns:
  - baseline `full`
  - `full` with `outlier_l2`
  - `full` with `self_inf_batch`

### Known risks / TODO

- None for this documentation-only update.

## 2026-03-15 - DPO README command presence check

### Scope

- 无代码改动。
- Confirmed which DPO training and smoke commands are already documented in the example README.

### Changed files

1. `develop.md`

### Validation

- `sed -n '1,140p' examples/dpo/README.md`

### Validation results

- `examples/dpo/README.md` already documents:
  - normal `full` training
  - normal `smoke`
  - DBC `smoke` with `outlier_l2`
  - DBC `smoke` with `self_inf_batch`
- The README does not currently include a dedicated `full` example for `self_inf_batch`; that path is still run by passing overrides to the existing `full` launcher command.

### Known risks / TODO

- If needed later, the README can add a separate `full + self_inf_batch` example block for discoverability, but it is not required for correctness.

## 2026-03-15 - DPO README self-inf-batch full command

### Scope

- Added the missing `full` training example for DPO `self_inf_batch` curation to the example README.

### Changed files

1. `develop.md`
2. `examples/dpo/README.md`

### Validation

- `sed -n '1,160p' examples/dpo/README.md`

### Validation results

- `examples/dpo/README.md` now documents all four main launcher patterns:
  - normal `full`
  - normal `smoke`
  - DBC `smoke`
  - DBC `full` for `self_inf_batch`

### Known risks / TODO

- None for this documentation-only update.

## 2026-03-15 - DPO README full command inventory

### Scope

- 无代码改动。
- Checked which `full` commands are currently documented in the DPO example README.

### Changed files

1. `develop.md`

### Validation

- `sed -n '1,180p' examples/dpo/README.md`

### Validation results

- `examples/dpo/README.md` currently documents two `full` commands:
  - baseline `full`
  - `full` with `self_inf_batch` DBC
- The README does not currently include a separate `full` example for `outlier_l2`; that path can still be run by appending the corresponding overrides to the baseline `full` command.

### Known risks / TODO

- None for this verification-only task.

## 2026-03-15 - DPO DBC variant scope clarification

### Scope

- 无代码改动。
- Clarified the difference between the DBC variants already present in the RL/GRPO stack and the single DBC variant currently implemented for DPO.

### Changed files

1. `develop.md`

### Validation

- `rg -n "dynamic batch curation|DBC|dbc|use_dynamic_batch_curation|curation_threshold|self_inf|outlier|grad_norm" tunix my_example examples tests`
- `sed -n '1,260p' tunix/rl/robust_trainer.py`
- `sed -n '1,260p' tunix/rl/self_inf_trainer.py`
- `sed -n '150,220p' my_example/config.py`
- `sed -n '540,590p' tunix/rl/rl_cluster.py`

### Validation results

- The RL/GRPO stack exposes multiple DBC variants:
  - outlier-L2 via `RobustTrainer`
  - self-influence batch scope via `SelfInfTrainer(scope="batch")`
  - self-influence group scope via `SelfInfTrainer(scope="group")`
- The DPO stack currently exposes only one DBC variant:
  - gradient-norm outlier filtering with cutoff `mean + threshold * std`
  - applied once per full accumulation window in `CuratedDPOTrainer`
- DPO currently has no `self_inf` variant selector and no environment-variable-based DBC variant switch like RL.

### Known risks / TODO

- If multiple DPO DBC variants are desired later, the clean extension point is the DPO trainer selection path in `tunix/cli/dpo_main.py`, not the existing RL variant wiring.

## 2026-03-15 - DPO self-influence variant design judgment

### Scope

- 无代码改动。
- Assessed whether DPO should expose both `self-inf-batch` and `self-inf-group`, or only one self-influence-style curation variant.

### Changed files

1. `develop.md`

### Validation

- Reused the already inspected DPO trainer implementation in `tunix/sft/dpo/dpo_trainer.py`.
- Reused the already inspected RL self-influence implementation in `tunix/rl/self_inf_trainer.py`.
- Reused the already inspected DPO example recipe in `examples/dpo/qwen3_4b_ultrafeedback.yaml`.

### Validation results

- For the current DPO recipe, `self-inf-group` is not naturally defined because samples are independent preference pairs, not GRPO-style grouped rollouts.
- `self-inf-batch` could be defined for DPO by comparing each pair gradient against the mean gradient of the current curation window.
- `self-inf-group` would only make sense if the DPO dataset loader and batching logic preserved true per-prompt groups with multiple preference pairs per prompt.
- Recommendation: keep one DPO DBC variant for now, or add `self-inf-batch` first; do not add `self-inf-group` unless grouped DPO data is introduced explicitly.

### Known risks / TODO

- If grouped DPO is introduced later, the grouping semantics must be made explicit in the dataset and batching contract before adding a `self-inf-group` variant.

## 2026-03-15 - DPO self-inf-batch variant implementation

### Scope

- Added a second DPO Dynamic Batch Curation variant, `self_inf_batch`, alongside the existing `outlier_l2` path.
- Kept the default DPO DBC behavior unchanged by preserving `outlier_l2` as the default `curation_variant`.
- Added config/docs/tests so DPO can switch between the two DBC variants without touching the RL DBC stack.

### Changed files

1. `develop.md`
2. `examples/dpo/README.md`
3. `examples/dpo/qwen3_4b_ultrafeedback.yaml`
4. `tests/cli/dpo_main_test.py`
5. `tests/sft/dpo/dpo_trainer_test.py`
6. `tunix/cli/dpo_main.py`
7. `tunix/sft/dpo/dpo_trainer.py`

### Validation

- `bash -lc 'source /home/lhf_hongfu_gmail_com/.venvs/DPO/bin/activate && python -m py_compile tunix/cli/dpo_main.py tunix/sft/dpo/dpo_trainer.py tests/cli/dpo_main_test.py tests/sft/dpo/dpo_trainer_test.py'`
- `bash -lc 'source /home/lhf_hongfu_gmail_com/.venvs/DPO/bin/activate && python tests/cli/dpo_main_test.py'`
- `bash -lc 'source /home/lhf_hongfu_gmail_com/.venvs/DPO/bin/activate && JAX_PLATFORMS=cpu python tests/sft/dpo/dpo_trainer_test.py'`
- `bash -lc 'source /home/lhf_hongfu_gmail_com/.venvs/DPO/bin/activate && RUN_TS=$(date +%Y%m%d_%H%M%S) && ./examples/dpo/run_qwen3_4b_ultrafeedback.sh smoke dpo_config.use_dynamic_batch_curation=true dpo_config.curation_variant=self_inf_batch dpo_config.self_influence_dot_threshold=0.0 training_config.max_steps=2 training_config.eval_every_n_steps=1 training_config.checkpoint_root_directory=/tmp/dpo_self_inf_smoke_${RUN_TS}/checkpoints training_config.metrics_logging_options.log_dir=/tmp/dpo_self_inf_smoke_${RUN_TS}/tensorboard merged_model_output_dir=/tmp/dpo_self_inf_smoke_${RUN_TS}/merged_lora'`

### Validation results

- `tunix/sft/dpo/dpo_trainer.py` now supports:
  - `curation_variant="outlier_l2"` using the existing grad-norm cutoff
  - `curation_variant="self_inf_batch"` using per-sample gradient dot products against the full accumulation-window mean gradient
- `DPOTrainingConfig` now normalizes DPO DBC variant aliases like `self-inf-batch` to the canonical `self_inf_batch`.
- `CuratedDPOTrainer` now logs variant-specific DBC metrics without polluting eval metrics:
  - common train-side DBC counts and grad-norm stats
  - `dbc/grad_norm_cutoff` for `outlier_l2`
  - `dbc/self_inf_dot_mean`, `dbc/self_inf_dot_std`, and `dbc/self_inf_dot_threshold` for `self_inf_batch`
- `tests/cli/dpo_main_test.py`: passed.
- `tests/sft/dpo/dpo_trainer_test.py`: passed on CPU, including:
  - direct self-influence filtering math
  - normalization of the `self-inf-batch` alias
  - equivalence to standard gradient accumulation when `self_inf_batch` is configured to keep all samples
- The attempted TPU smoke run confirmed that the `self_inf_batch` config overrides were accepted and reached the real DPO launcher/config merge path, but the process stalled in JAX TPU metadata probing before trainer startup and was terminated manually to release resources.

### Known risks / TODO

- The new `self_inf_batch` DPO variant is validated by unit/integration tests on CPU, but not yet by a completed TPU smoke run because this environment stalled during TPU backend metadata probing before trainer startup.

## 2026-03-15 - DPO self-inf-batch smoke rerun and validation

### Scope

- 无代码改动。
- Reran the DPO `self_inf_batch` smoke test, debugged the earlier startup stall, and confirmed the smoke path completes end-to-end when run outside sandbox restrictions.

### Changed files

1. `develop.md`

### Validation

- Sandboxed smoke attempt:
  - `bash -lc 'source /home/lhf_hongfu_gmail_com/.venvs/DPO/bin/activate && RUN_TS=$(date +%Y%m%d_%H%M%S) && ./examples/dpo/run_qwen3_4b_ultrafeedback.sh smoke dpo_config.use_dynamic_batch_curation=true dpo_config.curation_variant=self_inf_batch dpo_config.self_influence_dot_threshold=0.0 training_config.max_steps=2 training_config.eval_every_n_steps=1 training_config.checkpoint_root_directory=/tmp/dpo_self_inf_smoke_${RUN_TS}/checkpoints training_config.metrics_logging_options.log_dir=/tmp/dpo_self_inf_smoke_${RUN_TS}/tensorboard merged_model_output_dir=/tmp/dpo_self_inf_smoke_${RUN_TS}/merged_lora'`
- Unsandboxed rerun of the same smoke command:
  - `bash -lc 'source /home/lhf_hongfu_gmail_com/.venvs/DPO/bin/activate && RUN_TS=$(date +%Y%m%d_%H%M%S) && ./examples/dpo/run_qwen3_4b_ultrafeedback.sh smoke dpo_config.use_dynamic_batch_curation=true dpo_config.curation_variant=self_inf_batch dpo_config.self_influence_dot_threshold=0.0 training_config.max_steps=2 training_config.eval_every_n_steps=1 training_config.checkpoint_root_directory=/tmp/dpo_self_inf_smoke_${RUN_TS}/checkpoints training_config.metrics_logging_options.log_dir=/tmp/dpo_self_inf_smoke_${RUN_TS}/tensorboard merged_model_output_dir=/tmp/dpo_self_inf_smoke_${RUN_TS}/merged_lora'`
- Post-run artifact checks:
  - `find /tmp/dpo_self_inf_smoke_20260315_030834/checkpoints -maxdepth 2 -mindepth 1 -type d | sort`
  - `find /tmp/dpo_self_inf_smoke_20260315_030834/merged_lora -maxdepth 2 -type f | sort`
  - `find /tmp/dpo_self_inf_smoke_20260315_030834/tensorboard -maxdepth 1 -type f | sort`

### Validation results

- The sandboxed smoke reproduced the earlier issue:
  - repeated `Failed to get TPU metadata (tpu-env)` during startup
  - no progress into model/trainer initialization
- The same smoke command succeeded once rerun outside sandbox restrictions.
- Confirmed runtime milestones on the successful unsandboxed run:
  - model download/init completed
  - overlong train/eval DPO filtering ran
  - `CuratedDPOTrainer` selected with `curation_variant=self_inf_batch`
  - step-0 eval completed
  - train step 1 completed and checkpoint step `1` saved
  - eval at train step `2` completed
  - train step 2 completed and checkpoint step `2` saved
  - merged LoRA output was written successfully
- Successful run outputs:
  - checkpoints under `/tmp/dpo_self_inf_smoke_20260315_030834/checkpoints/1` and `/tmp/dpo_self_inf_smoke_20260315_030834/checkpoints/2`
  - merged model under `/tmp/dpo_self_inf_smoke_20260315_030834/merged_lora`
  - TensorBoard events under `/tmp/dpo_self_inf_smoke_20260315_030834/tensorboard`
- Observed runtime characteristic:
  - the 2-step smoke completed successfully but took about 8 minutes because the first eval/train compilation on TPU was very slow in this environment

### Known risks / TODO

- For TPU-backed smoke/debug in this environment, sandboxed execution is not reliable because TPU metadata probing can stall before trainer startup; prefer unsandboxed execution for real TPU validation.

## 2026-03-15 - DPO DBC parameter and filtering scope check

### Scope

- 无代码改动。
- Confirmed which DPO Dynamic Batch Curation knobs are exposed in config and the exact sample window over which filtering is applied.

### Changed files

1. `develop.md`

### Validation

- `rg -n "use_dynamic_batch_curation|curation_threshold|aggregate_curated_step|CuratedDPOTrainer|gradient_accumulation_steps|batch_size" tunix/sft/dpo/dpo_trainer.py tunix/cli/dpo_main.py examples/dpo/qwen3_4b_ultrafeedback.yaml examples/dpo/run_qwen3_4b_ultrafeedback.sh`
- `sed -n '1,260p' tunix/sft/dpo/dpo_trainer.py`
- `sed -n '260,620p' tunix/sft/dpo/dpo_trainer.py`
- `sed -n '620,820p' tunix/sft/dpo/dpo_trainer.py`
- `sed -n '220,280p' tunix/cli/dpo_main.py`

### Validation results

- DPO DBC is enabled by `dpo_config.use_dynamic_batch_curation=true`.
- The only explicit DBC threshold knob is `dpo_config.curation_threshold`, used as `mean_norm + threshold * std_norm`.
- Filtering is applied once per full accumulation window, not per micro-step:
  - each micro-step computes per-sample gradients and norms
  - those samples are concatenated across `training_config.gradient_accumulation_steps`
  - curation runs over the concatenated window before one optimizer update
- The sample count inside one curation window is determined by `batch_size * gradient_accumulation_steps`.

### Known risks / TODO

- None for this verification-only task.

## 2026-03-16 - Tunix supported base model inventory check

### Scope

- 无代码改动。
- 核对当前仓库中 Tunix 正式支持的 base model 家族与具体变体，基于 `naming` 映射、`ModelConfig` 注册和覆盖测试给出结论。

### Changed files

1. `develop.md`

### Validation

- `rg -n "def (gemma|gemma1p1|gemma2|gemma3|llama3|llama3p1|llama3p2|qwen2p5|deepseek_r1_distill_qwen|qwen3)_" tunix/models/gemma/model.py tunix/models/gemma3/model.py tunix/models/llama3/model.py tunix/models/qwen2/model.py tunix/models/qwen3/model.py`
- `nl -ba tunix/models/naming.py | sed -n '60,110p'`
- `nl -ba tests/models/naming_test.py | sed -n '30,420p'`

### Validation results

- 当前 `naming` 层支持的 model family / category 为：
  - `gemma`, `gemma1p1`, `gemma2`, `gemma3`
  - `llama3`, `llama3p1`, `llama3p2`
  - `qwen2p5`, `deepseek_r1_distill_qwen`
  - `qwen3`
- `tests/models/naming_test.py` 会校验 `_TEST_MODEL_INFOS` 与各家族 `ModelConfig` 方法是双向全覆盖，因此这份清单可视为当前仓库正式支持集合。
- 当前支持的具体 base model 变体共 40 个：
  - Gemma: `gemma-2b`, `gemma-2b-it`, `gemma-1.1-2b-it`, `gemma-7b`, `gemma-7b-it`, `gemma-1.1-7b-it`, `gemma-2-2b`, `gemma-2-2b-it`, `gemma-2-9b`, `gemma-2-9b-it`
  - Gemma 3: `gemma-3-270m`, `gemma-3-270m-it`, `gemma-3-1b-pt`, `gemma-3-1b-it`, `gemma-3-4b-pt`, `gemma-3-4b-it`, `gemma-3-12b-pt`, `gemma-3-12b-it`, `gemma-3-27b-pt`, `gemma-3-27b-it`
  - Llama 3: `llama-3-70b`, `llama-3.1-405b`, `llama-3.1-8b`, `llama-3.1-70b`, `llama-3.2-1b`, `llama-3.2-3b`
  - Qwen 2.5 family: `qwen2.5-0.5b`, `qwen2.5-1.5b`, `qwen2.5-3b`, `qwen2.5-7b`, `qwen2.5-math-1.5b`, `deepseek-r1-distill-qwen-1.5b`
  - Qwen 3: `qwen3-0.6b`, `qwen3-1.7b`, `qwen3-4b`, `qwen3-4b-instruct-2507`, `qwen3-4b-thinking-2507`, `qwen3-8b`, `qwen3-14b`, `qwen3-30b-a3b`

### Known risks / TODO

- 仓库里目前还没有单独的“模型目录/catalog”源文件；结论依赖 `naming.py`、各家族 `ModelConfig` 和 `tests/models/naming_test.py` 的一致性。

## 2026-03-16 - Qwen base model subset clarification

### Scope

- 无代码改动。
- 针对用户追问，明确区分当前 Tunix 支持的 Qwen 3 / Qwen 2.5 变体中，哪些属于 base model，哪些属于 instruct / thinking / math / distill 变体。

### Changed files

1. `develop.md`

### Validation

- `nl -ba tunix/models/qwen2/model.py | sed -n '100,210p'`
- `nl -ba tunix/models/qwen3/model.py | sed -n '100,215p'`
- `rg -n "Qwen/Qwen2.5|Qwen/Qwen3|DeepSeek-R1-Distill-Qwen" tests/models/naming_test.py`

### Validation results

- Qwen 2.5 family 中当前支持且可视为 plain base model 的是：
  - `qwen2.5-0.5b`
  - `qwen2.5-1.5b`
  - `qwen2.5-3b`
  - `qwen2.5-7b`
- 下列不应归为 plain base model：
  - `qwen2.5-math-1.5b`：math-specialized 变体
  - `deepseek-r1-distill-qwen-1.5b`：distill 变体
- Qwen 3 中当前支持且可视为 plain base model 的是：
  - `qwen3-0.6b`
  - `qwen3-1.7b`
  - `qwen3-4b`
  - `qwen3-8b`
  - `qwen3-14b`
  - `qwen3-30b-a3b`
- 下列不应归为 plain base model：
  - `qwen3-4b-instruct-2507`
  - `qwen3-4b-thinking-2507`

### Known risks / TODO

- 仓库没有单独的 `is_base_model` 标记；本次结论按命名语义与注册名称区分，等价于“非 instruct / 非 thinking / 非 math / 非 distill”的 plain base model。

## 2026-03-16 - Qwen3-4B pretraining-only status clarification

### Scope

- 无代码改动。
- 纠正并澄清 `qwen3-4b` 在 Tunix 本地命名分类与 Qwen 官方训练阶段定义之间的差异。

### Changed files

1. `develop.md`

### Validation

- `nl -ba tests/models/naming_test.py | sed -n '300,330p'`
- 官方来源：
  - `https://huggingface.co/Qwen/Qwen3-4B`
  - `https://huggingface.co/Qwen/Qwen3-4B-Base`

### Validation results

- Tunix 当前注册的 `qwen3-4b` 对应的是官方仓库 `Qwen/Qwen3-4B`，不是 `Qwen/Qwen3-4B-Base`。
- Qwen 官方模型卡标注：
  - `Qwen/Qwen3-4B` 的 `Training Stage` 为 `Pretraining & Post-training`
  - `Qwen/Qwen3-4B-Base` 的 `Training Stage` 为 `Pretraining`
- 因此，若按“只经历 pretrain 的 base model”这个严格定义，`qwen3-4b` 不能算；对应名称应是 `Qwen/Qwen3-4B-Base`。

### Known risks / TODO

- 之前把 `qwen3-4b` 按“非 instruct / 非 thinking”归进 plain base，这个分类只适用于本仓库的命名语义，不等同于官方的“pretrain-only base”定义。

## 2026-03-16 - Pretrain-only base model re-check for Tunix Qwen registrations

### Scope

- 无代码改动。
- 按官方模型卡中的 `Training Stage` 重新核对当前 Tunix 支持的 Qwen 2.5 / Qwen 3 相关模型里，哪些可被严格确认是“只经历过 pretraining”的 base model。

### Changed files

1. `develop.md`

### Validation

- 本地注册清单：
  - `nl -ba tests/models/naming_test.py | sed -n '252,360p'`
- 官方模型卡：
  - `https://huggingface.co/Qwen/Qwen2.5-0.5B`
  - `https://huggingface.co/Qwen/Qwen2.5-1.5B`
  - `https://huggingface.co/Qwen/Qwen2.5-3B`
  - `https://huggingface.co/Qwen/Qwen2.5-7B`
  - `https://huggingface.co/Qwen/Qwen3-0.6B`
  - `https://huggingface.co/Qwen/Qwen3-1.7B`
  - `https://huggingface.co/Qwen/Qwen3-4B`
  - `https://huggingface.co/Qwen/Qwen3-8B`
  - `https://huggingface.co/Qwen/Qwen3-14B`
  - `https://huggingface.co/Qwen/Qwen3-30B-A3B`
  - `https://huggingface.co/Qwen/Qwen3-0.6B-Base`
  - `https://huggingface.co/Qwen/Qwen3-1.7B-Base`
  - `https://huggingface.co/Qwen/Qwen3-4B-Base`
  - `https://huggingface.co/Qwen/Qwen3-8B-Base`
  - `https://huggingface.co/Qwen/Qwen3-14B-Base`
  - `https://huggingface.co/Qwen/Qwen3-30B-A3B-Base`
  - `https://huggingface.co/Qwen/Qwen2.5-Math-1.5B`
  - `https://huggingface.co/deepseek-ai/DeepSeek-R1-Distill-Qwen-1.5B`

### Validation results

- 当前 Tunix 已支持并能被官方模型卡明确确认 `Training Stage: Pretraining` 的 Qwen 系 base model 是：
  - `qwen2.5-0.5b`
  - `qwen2.5-1.5b`
  - `qwen2.5-3b`
  - `qwen2.5-7b`
- 当前 Tunix 注册的 `qwen3-*` 名称都不是 pretrain-only；它们对应的官方模型卡均为 `Training Stage: Pretraining & Post-training`。
- 若按“只经历 pretrain”的严格定义，Qwen 3 对应的官方 base 名称应是：
  - `Qwen/Qwen3-0.6B-Base`
  - `Qwen/Qwen3-1.7B-Base`
  - `Qwen/Qwen3-4B-Base`
  - `Qwen/Qwen3-8B-Base`
  - `Qwen/Qwen3-14B-Base`
  - `Qwen/Qwen3-30B-A3B-Base`
- 但这些 `*-Base` 名称当前不在 Tunix 现有注册清单里。
- `qwen2.5-math-1.5b` 虽然模型卡中被归入 Qwen2.5-Math 的 “base models” 组，但没有像通用 Qwen2.5 / Qwen3 那样给出同样明确的 `Training Stage: Pretraining` 字段；本次未把它放进“已明确确认只经历 pretrain”的严格清单。
- `deepseek-r1-distill-qwen-1.5b` 明确属于 distill 模型，不应归入 pretrain-only base model。

### Known risks / TODO

- 对 `qwen2.5-math-1.5b` 的排除是出于“严格按官方 `Training Stage` 明确字段确认”的保守口径，不代表它一定经历了 post-training；只是当前已查到的官方卡片没有给出同等级别的显式确认。

## 2026-03-16 - UltraFeedback split SFT then DPO feasibility check for qwen2.5-1.5b

### Scope

- 无代码改动。
- 评估基于当前 Tunix 代码，是否适合使用 `qwen2.5-1.5b` 将 `UltraFeedback` 拆分为一部分先做 SFT、另一部分再做 DPO。

### Changed files

1. `develop.md`

### Validation

- `sed -n '1,240p' examples/dpo/README.md`
- `sed -n '1,260p' examples/dpo/qwen3_4b_ultrafeedback.yaml`
- `sed -n '1,260p' tunix/examples/data/ultrafeedback_dpo.py`
- `nl -ba tunix/cli/peft_main.py | sed -n '20,90p'`
- `nl -ba tunix/examples/data/translation_dataset.py | sed -n '35,90p'`
- `nl -ba tunix/cli/dpo_main.py | sed -n '80,155p'`
- `nl -ba tunix/cli/utils/data.py | sed -n '12,80p'`
- `nl -ba tunix/models/qwen2/params.py | sed -n '1,120p'`
- `nl -ba tunix/models/qwen3/params.py | sed -n '140,170p'`

### Validation results

- 从训练方法上看，`qwen2.5-1.5b` 先做 SFT、再做 DPO 是合理路线，尤其因为该模型是 pretrain-only base，而 `UltraFeedback` 是偏 chat/preference 的指令数据。
- 当前 DPO 路径已经支持通过 `train_data_module` / `eval_data_module` 直接读取 `UltraFeedback` preference pairs，并在数据入口统一套 chat template。
- 当前 SFT CLI 入口 `tunix/cli/peft_main.py` 仍然硬编码走 `translation_dataset.create_datasets(...)`，没有像 DPO 那样的通用 `train_data_module` 接口；直接拿 `UltraFeedback` 做 SFT 还不能无改动复用。
- 当前 DPO pipeline 要求 actor/reference 共享同一 base model 标识，并通过“先加载 reference，再在 actor 上额外 apply LoRA”的方式构造模型；这更适合“从一个已定型的 base/full model 再挂一层 DPO LoRA”。
- `qwen3` 已有 `save_lora_merged_model_as_safetensors`，但 `qwen2` 目前没有对应 merge saver；因此若用 `qwen2.5-1.5b` 做 LoRA SFT，SFT 产物不能像 `qwen3` 一样顺滑地 merge 成一个新的 full model 再喂给 DPO。

### Known risks / TODO

- 结论是“方法上可行，但按当前代码不是开箱即用”。
- 若要把这条链路做顺，优先需要两类补充能力：
  - SFT 侧支持通用数据模块或单独的 UltraFeedback SFT 入口；
  - `qwen2` 支持 LoRA merge 导出，或 DPO 侧支持从 SFT checkpoint 正确初始化 actor/reference。

## 2026-03-16 - DBC-on-DPO paper setting discussion

### Scope

- 无代码改动。
- 评估“使用 `qwen2.5-1.5b`，将 UltraFeedback 划分为 SFT 子集和 DPO 子集，用于验证 DBC 在 DPO 上有效性”的实验设定是否适合作为顶会投稿主 setting。

### Changed files

1. `develop.md`

### Validation

- 基于当前仓库中已检查过的：
  - `examples/dpo/qwen3_4b_ultrafeedback.yaml`
  - `tunix/cli/dpo_main.py`
  - `tunix/cli/peft_main.py`
  - `tunix/examples/data/ultrafeedback_dpo.py`
- 以及本轮讨论中已确认的模型口径：
  - `qwen2.5-1.5b` 为 pretrain-only base
  - 当前 Tunix DPO baseline 使用的是 post-trained instruct model

### Validation results

- 该设定作为“辅助实验”是合理的，因为它能测试 DBC 在更弱初始化条件下是否仍有收益。
- 但若把它作为“主实验 setting”去支撑顶会级别的 DBC-on-DPO 核心结论，风险较高，因为 DBC 效果会与以下因素强耦合：
  - pretrain-only base 自身缺乏 instruction tuning
  - SFT 数据切分策略
  - SFT 质量和训练配方
  - 两阶段训练带来的额外超参和初始化差异
- 更强的主实验应优先使用已经 post-trained / instruct 的标准公开模型，在完全相同的 DPO 配方下仅比较“是否启用 DBC”。
- `pretrain-only base -> SFT -> DPO` 更适合作为补充实验，用来回答“DBC 是否也能帮助更弱或更早期的 policy 初始化”。

### Known risks / TODO

- 若只做这一种 setting，审稿人很容易质疑：DBC 的收益是否只是来自于修补一个本来就不够标准的起点，而不是对 DPO 本身更普适的改进。

## 2026-03-16 - Overfitting risk discussion for aligned-model DPO setting

### Scope

- 无代码改动。
- 讨论“instruct/post-trained model + standard DPO + with/without DBC”作为主实验时，是否会因为模型已对齐而在 UltraFeedback 上过拟合，以及这对论文设定的影响。

### Changed files

1. `develop.md`

### Validation

- 基于本轮讨论，不涉及新增脚本或代码执行。
- 参考对象仍为当前仓库中的 DPO baseline recipe：
  - `examples/dpo/qwen3_4b_ultrafeedback.yaml`
  - `examples/dpo/README.md`

### Validation results

- 已对齐模型在 preference 数据上更容易出现“增益空间变小”或“训练后期过拟合”的现象，这个担心是合理的。
- 但这不构成放弃 aligned-model 主 setting 的充分理由；更好的做法是：
  - 把 aligned-model setting 作为主实验，回答 DBC 在标准 DPO 条件下是否有效；
  - 再增加 weaker-initialization setting 作为补充实验，回答 DBC 在更不稳定 regime 下是否更有帮助。
- 若 aligned-model setting 的头部空间较小，反而更能说明 DBC 是否带来稳健且非偶然的改进。

### Known risks / TODO

- 如果 aligned-model setting 完全没有提升，而 weaker-initialization setting 提升明显，则论文主张应收缩为“DBC 对高不稳定 DPO regime 更有效”，而不应宣称普适增益。

## 2026-03-16 - Worker-side DPO artifact inspection for aligned-model setting

### Scope

- 无代码改动。
- 检查当前 worker 上与 `aligned instruct model + standard DPO + with/without DBC` 相关的本地结果文件，确认哪些 full/smoke 结果仍然存在，哪些已经被覆盖。

### Changed files

1. `develop.md`

### Validation

- `find /home/lhf_hongfu_gmail_com -type f -name 'events.out.tfevents.*' 2>/dev/null | rg 'dpo|ultrafeedback|tensorboard'`
- `python - <<'PY' ... EventAccumulator(...) ... PY` on:
  - `runs/dpo_qwen3_4b_ultrafeedback/tensorboard/events.out.tfevents.1773548250.t1v-n-21f197d2-w-0`
  - `runs/dpo_qwen3_4b_ultrafeedback/tensorboard/events.out.tfevents.1773564268.t1v-n-21f197d2-w-0`
  - `runs/dpo_qwen3_4b_ultrafeedback_smoke/tensorboard/events.out.tfevents.*`
  - `/tmp/dpo_self_inf_smoke_20260315_030834/tensorboard/events.out.tfevents.*`
- `sed -n '1,240p' /tmp/dpo_outlier_l2.log`
- `tail -n 120 /tmp/dpo_outlier_l2.log`
- `rg -n "use_dynamic_batch_curation|curation_variant|qwen3-4b-ultrafeedback-dpo-baseline" /tmp/dpo_outlier_l2.log`

### Validation results

- 当前 worker 上仍能明确定位到的 full DPO event 只有：
  - `runs/dpo_qwen3_4b_ultrafeedback/tensorboard/events.out.tfevents.1773548250.t1v-n-21f197d2-w-0`
  - 一个很小的 companion event 文件 `1773564268...`，仅含 JAX compile 指标
- 该 full event 文件包含完整 `dpo/train/dbc/*` 指标，覆盖 `1 -> 5464` 步，说明它是一次启用了 DBC 的 full run，而不是 baseline run。
- `/tmp/dpo_outlier_l2.log` 也明确记录：
  - `dpo_config.use_dynamic_batch_curation=True`
  - `curation_variant='outlier_l2'`
  - 训练完整跑到 `5464` 步并成功保存 checkpoint 与 merged LoRA
- 这次 full DBC run 复用了 baseline 名称和目录：
  - `run_name='qwen3-4b-ultrafeedback-dpo-baseline'`
  - `log_dir=/home/lhf_hongfu_gmail_com/tunix/runs/dpo_qwen3_4b_ultrafeedback/tensorboard`
  - `checkpoint_root_directory=/home/lhf_hongfu_gmail_com/tunix/runs/dpo_qwen3_4b_ultrafeedback/checkpoints`
- 因此，当前 worker 上没有找到可直接与之配对的 full non-DBC baseline TensorBoard 留档；现有 full 目录已被 DBC run 占用/覆盖。
- 仍然存在的 baseline 证据只有 smoke 级别：
  - `runs/dpo_qwen3_4b_ultrafeedback_smoke/tensorboard/events.out.tfevents.1773513895...`
  - 其 tags 不含 `dbc/*`
- 仍然存在的 DBC smoke 证据：
  - `self_inf_batch` smoke 在 `/tmp/dpo_self_inf_smoke_20260315_030834/tensorboard` 下，含 `dbc/*` 指标
  - 两个早期 outlier smoke 目录存在，但 event 文件中没有可读标量输出

### Known risks / TODO

- 当前 worker 上的本地数据足以支持“full DBC run 的行为分析”，但不足以支持“full baseline vs full DBC”的严格对照结论，因为 full baseline artifact 目前缺失。
- 后续若要做论文级比较，必须将 baseline / outlier_l2 / self_inf_batch 分别写到独立的 `run_name`、`log_dir`、`checkpoint_root_directory`。

## 2026-03-16 - Interpreting overfitting in aligned-model DPO artifacts

### Scope

- 无代码改动。
- 结合当前 worker 上保留下来的 full DPO artifact，解释“训练 metrics 明显过拟合”对 DBC-on-DPO 论文设定意味着什么。

### Changed files

1. `develop.md`

### Validation

- 基于已解析的 full event 文件：
  - `runs/dpo_qwen3_4b_ultrafeedback/tensorboard/events.out.tfevents.1773548250.t1v-n-21f197d2-w-0`
- 基于已检查的 full 日志：
  - `/tmp/dpo_outlier_l2.log`

### Validation results

- 当前 full run 确实存在明确的 train/eval 分叉：
  - `train/loss`: `0.6934 -> 0.4415`
  - `eval/loss`: `0.3594 -> 0.4004`
  - `train/rewards/accuracy`: `0.375 -> 0.857`
  - `eval/rewards/accuracy`: `0.374 -> 0.712`
- 因此，“明显过拟合”的更强证据不是单独的训练指标，而是 held-out eval 已经随着训练推进而变差。
- 但这条 full run 同时满足：
  - `train/dbc/keep_ratio = 1.0` 全程不变
  - `use_dynamic_batch_curation=True`
  - `curation_variant='outlier_l2'`
- 所以这次 full run 更准确的解释是：
  - aligned-model DPO 确实过拟合
  - 但当前 DBC 配置没有真正介入优化过程
  - 因而这条结果不能用来证明“DBC 无效”，只能说明“当前 `outlier_l2, threshold=3.0, window=8` 这组配置没有起作用”

### Known risks / TODO

- 若论文继续采用 aligned-model setting，核心比较指标不应只看最终点，而应至少加入：
  - best eval checkpoint
  - final-vs-best degradation
  - keep ratio / filtered count
  - train-eval gap

## 2026-03-16 - Qwen2.5-1.5B UltraFeedback SFT -> DPO + DBC implementation

### Scope

- 为 `qwen2.5-1.5b` 落地 `pretrain-only base -> SFT -> DPO` 的最小可运行链路。
- 新增 UltraFeedback 的 prompt-disjoint `sft/dpo` 切分逻辑。
- 给 SFT CLI 增加通用 `train_data_module` / `eval_data_module` 分支，并补齐 `qwen2` 的 merged LoRA safetensors 导出。
- 新增对应的 SFT/DPO recipe、脚本和测试。

### Changed files

1. `develop.md`
2. `examples/data/ultrafeedback_sft.py`
3. `examples/dpo/README.md`
4. `examples/dpo/qwen2p5_1p5b_ultrafeedback_from_sft.yaml`
5. `examples/dpo/run_qwen2p5_1p5b_ultrafeedback_from_sft.sh`
6. `examples/sft/ultrafeedback/README.md`
7. `examples/sft/ultrafeedback/qwen2p5_1p5b_ultrafeedback.yaml`
8. `examples/sft/ultrafeedback/run_qwen2p5_1p5b_ultrafeedback.sh`
9. `tests/cli/peft_main_test.py`
10. `tests/examples/data/ultrafeedback_dpo_test.py`
11. `tests/examples/data/ultrafeedback_sft_test.py`
12. `tests/models/qwen2/qwen_params_test.py`
13. `tunix/cli/README.md`
14. `tunix/cli/peft_main.py`
15. `tunix/cli/utils/data.py`
16. `tunix/examples/data/ultrafeedback_dpo.py`
17. `tunix/examples/data/ultrafeedback_sft.py`
18. `tunix/models/qwen2/params.py`

### Validation

- `python -m py_compile tunix/cli/utils/data.py tunix/cli/peft_main.py tunix/models/qwen2/params.py tunix/examples/data/ultrafeedback_dpo.py tunix/examples/data/ultrafeedback_sft.py tests/cli/peft_main_test.py tests/examples/data/ultrafeedback_dpo_test.py tests/examples/data/ultrafeedback_sft_test.py tests/models/qwen2/qwen_params_test.py`
- `source /home/lhf_hongfu_gmail_com/.venvs/DPO/bin/activate && PYTHONPATH=/home/lhf_hongfu_gmail_com/tunix python tests/cli/dpo_main_test.py`
- `source /home/lhf_hongfu_gmail_com/.venvs/DPO/bin/activate && PYTHONPATH=/home/lhf_hongfu_gmail_com/tunix python tests/cli/peft_main_test.py`
- `source /home/lhf_hongfu_gmail_com/.venvs/DPO/bin/activate && PYTHONPATH=/home/lhf_hongfu_gmail_com/tunix python tests/examples/data/ultrafeedback_dpo_test.py`
- `source /home/lhf_hongfu_gmail_com/.venvs/DPO/bin/activate && PYTHONPATH=/home/lhf_hongfu_gmail_com/tunix python tests/examples/data/ultrafeedback_sft_test.py`
- `source /home/lhf_hongfu_gmail_com/.venvs/DPO/bin/activate && PYTHONPATH=/home/lhf_hongfu_gmail_com/tunix JAX_PLATFORMS=cpu python tests/models/qwen2/qwen_params_test.py`
- `source /home/lhf_hongfu_gmail_com/.venvs/DPO/bin/activate && PYTHONPATH=/home/lhf_hongfu_gmail_com/tunix JAX_PLATFORMS=cpu python tests/models/qwen3/qwen_params_test.py`

### Validation results

- `py_compile` 通过，新增和修改的 Python 文件无语法错误。
- `tests/cli/dpo_main_test.py` 通过。
- `tests/cli/peft_main_test.py` 退出码为 `0`。
- `tests/examples/data/ultrafeedback_dpo_test.py` 通过。
- `tests/examples/data/ultrafeedback_sft_test.py` 退出码为 `0`。
- `tests/models/qwen2/qwen_params_test.py` 在 `JAX_PLATFORMS=cpu` 下通过，说明新增的 `qwen2` merged saver 可以完成保存、重载和 forward equivalence 校验。
- `tests/models/qwen3/qwen_params_test.py` 在 `JAX_PLATFORMS=cpu` 下通过，作为对现有 merge 路径的回归验证。
- 新增 recipe 支持：
  - `examples/sft/ultrafeedback/run_qwen2p5_1p5b_ultrafeedback.sh [full|smoke]`
  - `examples/dpo/run_qwen2p5_1p5b_ultrafeedback_from_sft.sh [full|smoke] [baseline|outlier_l2|self_inf_batch] /path/to/sft_merged_model`
- DPO 脚本默认按 `variant/profile/timestamp` 写独立输出目录，避免 baseline 和 DBC 相互覆盖。

### Known risks / TODO

- 本次只验证了静态检查和单测，没有实际执行需要下载 Hugging Face 权重的 SFT/DPO smoke run；端到端训练仍依赖 `HF_TOKEN`、TPU/JAX 环境和真实模型下载权限。
- `tests/cli/peft_main_test.py` 与 `tests/examples/data/ultrafeedback_sft_test.py` 在当前环境中无标准输出，但退出码为 `0`；后续若要统一测试日志风格，可再切到项目统一的 test runner。
- 模型参数测试在默认 TPU backend 下会碰到已有的 `libtpu_lockfile` 环境问题，因此本次显式使用了 `JAX_PLATFORMS=cpu` 进行验证。

## 2026-03-16 - README availability check for SFT -> DPO flow

### Scope

- 无代码改动。
- 确认当前仓库里是否已经有一份把 `qwen2.5-1.5b` 的 `SFT -> DPO -> baseline/DBC` 全流程串起来的 README。

### Changed files

1. `develop.md`

### Validation

- 检查现有文档入口：
  - `examples/sft/ultrafeedback/README.md`
  - `examples/dpo/README.md`
  - `tunix/cli/README.md`

### Validation results

- 当前仓库没有“一份完整串起来的端到端 README”。
- 现有说明是拆开的：
  - `examples/sft/ultrafeedback/README.md` 说明 SFT 部分
  - `examples/dpo/README.md` 说明 DPO 与 DPO-from-SFT 部分
  - `tunix/cli/README.md` 只更新了入口级说明

### Known risks / TODO

- 如果后续需要降低实验复现门槛，建议再补一份单独的端到端 README，把：
  - 数据切分约定
  - SFT 命令
  - SFT 产物路径
  - DPO baseline / `outlier_l2` / `self_inf_batch` 命令
  - 结果目录结构
  串成一条完整流程。

## 2026-03-17 - Qwen2.5-1.5B UltraFeedback full SFT run

### Scope

- 调整 `qwen2.5-1.5b` 的 UltraFeedback full-SFT 配置，确保 full-weight 训练在当前 4-chip TPU worker 上可稳定跑通。
- 修复 SFT launcher 对 `training_config` 的覆盖方式，避免 `peft_main` 因 replace 语义丢失必填字段。
- 完成一轮正式 full-SFT，产出最终 `exported_model`、checkpoint 和训练指标。

### Changed files

1. `develop.md`
2. `examples/dpo/qwen2p5_1p5b_ultrafeedback_from_sft.yaml`
3. `examples/dpo/qwen2p5_1p5b_ultrafeedback_from_sft_lora.yaml`
4. `examples/sft/ultrafeedback/qwen2p5_1p5b_ultrafeedback.yaml`
5. `examples/sft/ultrafeedback/qwen2p5_1p5b_ultrafeedback_lora.yaml`
6. `examples/sft/ultrafeedback/run_qwen2p5_1p5b_ultrafeedback.sh`

### Validation

- TPU 可用性确认：
  - `source /home/lhf_hongfu_gmail_com/.venvs/DPO/bin/activate && python -c "import jax; print(jax.default_backend(), jax.device_count())"`
- 数据规模与长度校准：
  - 统计 `sft_fraction=0.25` / `eval_fraction=0.1` 下的 SFT/DPO prompt-disjoint 切分样本数
  - 统计 SFT 子集在 chat template 后的 token 长度分布与 `<=512/768/1024` keep-rate
- launcher 语法检查：
  - `bash -n examples/sft/ultrafeedback/run_qwen2p5_1p5b_ultrafeedback.sh`
- SFT 小预跑：
  - `python -m tunix.cli.peft_main examples/sft/ultrafeedback/qwen2p5_1p5b_ultrafeedback.yaml train_data_module="examples/data/ultrafeedback_sft.py:create_dataset(split='train_prefs', partition='sft', subset='train', sft_fraction=0.25, eval_fraction=0.1, seed=42, limit=128)" eval_data_module="examples/data/ultrafeedback_sft.py:create_dataset(split='train_prefs', partition='sft', subset='eval', sft_fraction=0.25, eval_fraction=0.1, seed=42, limit=32)" training_config.max_steps=2 training_config.eval_every_n_steps=1 training_config.checkpoint_root_directory=/tmp/sft_qwen2p5_preflight3_20260317_003140/checkpoints training_config.metrics_logging_options.run_name=qwen2p5-sft-preflight3-20260317_003140 training_config.metrics_logging_options.log_dir=/tmp/sft_qwen2p5_preflight3_20260317_003140/tensorboard exported_model_output_dir=/tmp/sft_qwen2p5_preflight3_20260317_003140/exported_model`
- 正式 full-SFT：
  - `source /home/lhf_hongfu_gmail_com/.venvs/DPO/bin/activate && set -a && source my_example/.env && set +a && RUN_TS=20260317_003657 RUN_ROOT=/home/lhf_hongfu_gmail_com/tunix/runs/sft_qwen2p5_1p5b_ultrafeedback_full_full_20260317_003657 ./examples/sft/ultrafeedback/run_qwen2p5_1p5b_ultrafeedback.sh full --ft-mode full`
- TensorBoard / artifact 检查：
  - 用 `tensorboard.backend.event_processing.event_accumulator` 读取 full run 的 `sft/train/*` 和 `sft/eval/*` 指标
  - `find /home/lhf_hongfu_gmail_com/tunix/runs/sft_qwen2p5_1p5b_ultrafeedback_full_full_20260317_003657/exported_model -maxdepth 1 -type f | sort`
- chat-template sanity check：
  - `source /home/lhf_hongfu_gmail_com/.venvs/DPO/bin/activate && python - <<'PY' ... AutoTokenizer.from_pretrained(exported_model).apply_chat_template(...) ... PY`

### Validation results

- TPU backend 可用，设备数为 `4`。
- SFT/DPO 切分下的样本数为：
  - `sft_train=13810`
  - `sft_eval=1475`
  - `dpo_train=41327`
  - `dpo_eval=4523`
- SFT 子集经 chat template 后的长度统计显示：
  - `p50=400`
  - `p75=626`
  - `p90=872`
  - `p95=1050`
  - `p99=1466`
  - `<=768` keep-rate `= 11947 / 13810 = 0.8651`
- 由此将 full-SFT 主配置定为：
  - `mesh.shape="(2,2)"`
  - `max_target_length=768`
  - `peak_value=1e-5`
  - `warmup_steps=100`
  - `decay_steps=1500`
  - `weight_decay=0.05`
  - `max_grad_norm=1.0`
  - `gradient_accumulation_steps=4`
  - `eval_every_n_steps=100`
  - `save_interval_steps=100`
  - `max_steps=1500`
- 正式 full-SFT 成功跑完，训练在数据耗尽时结束于 `step 1493`，总训练时间约 `26m15s`。
- 正式 full run 输出目录：
  - `/home/lhf_hongfu_gmail_com/tunix/runs/sft_qwen2p5_1p5b_ultrafeedback_full_full_20260317_003657`
- 最终导出模型目录：
  - `/home/lhf_hongfu_gmail_com/tunix/runs/sft_qwen2p5_1p5b_ultrafeedback_full_full_20260317_003657/exported_model`
- 最终保留 checkpoint：
  - `1200`
  - `1300`
  - `1400`
  - `1493`
- 关键指标：
  - 初始 `eval/loss=1.2246857`
  - 初始 `eval/perplexity=3.4030962`
  - 最后一次 eval（`step 1400`）`loss=1.0714879`
  - 最后一次 eval（`step 1400`）`perplexity=2.9197206`
  - 最佳 eval（`step 1200`）`loss=1.0713655`
  - 最佳 eval（`step 1200`）`perplexity=2.9193630`
  - 最终 train step（`1493`）`loss=1.2489289`
  - 训练过程中记录到的最小 train loss 在 `step 569`，为 `0.5949118`
- 导出的 tokenizer 可以正常应用 chat template，输出格式为 Qwen chat 模板：
  - `<|im_start|>system ... <|im_start|>user ... <|im_start|>assistant`

### Known risks / TODO

- 当前环境缺少 `torch`，因此没有对最终导出模型做一条真实生成的 CPU 推理；本次只验证了 tokenizer/chat template 和导出产物完整性。
- 最优验证点在 `step 1200`，而最终导出模型来自 `step 1493`。如果后续 DPO 更重视验证集最优初始化，而不是“最终一轮训练后权重”，建议直接从 checkpoint `1200` 再导出一份 best-model artifact。
- event file 显示 `step 1200 -> 1400` 基本处于平台区：
  - `1200: 1.0713655`
  - `1300: 1.0713979`
  - `1400: 1.0714879`
  如果后续要把 SFT 当论文主实验，建议再补一个基于 validation loss 的 best-checkpoint export。

## 2026-03-17 - Exported SFT model generation sanity check

### Scope

- 无代码改动。
- 使用 Tunix JAX sampler 对 `/home/lhf_hongfu_gmail_com/tunix/runs/sft_qwen2p5_1p5b_ultrafeedback_full_full_20260317_003657/exported_model` 做实际生成验证，确认模型能按 chat 模板进行对话。

### Changed files

1. `develop.md`

### Validation

- 读取 TensorBoard event file，复核 full-SFT 的 `train/eval` 指标序列是否完整、是否存在后段异常反弹。
- 使用 Tunix 的 `automodel.create_model_from_safe_tensors` + `generate.sampler.Sampler` 在 `(2,2)` TPU mesh 上加载导出的 Qwen2.5-1.5B 模型。
- 实际生成测试 1：
  - 中文自我介绍
  - `SFT/DPO` 缩写问答
  - 简单英文算术
- 实际生成测试 2：
  - 中文翻译
  - 中文三条项目符号总结
  - Python 小函数
  - 两轮上下文记忆

### Validation results

- event file 指标完整，`eval/loss` 序列为：
  - `0: 1.2246857`
  - `100: 1.1186268`
  - `200: 1.0916263`
  - `300: 1.0864414`
  - `400: 1.0810978`
  - `500: 1.0770451`
  - `600: 1.0762211`
  - `700: 1.0749636`
  - `800: 1.0735710`
  - `900: 1.0722202`
  - `1000: 1.0718851`
  - `1100: 1.0714262`
  - `1200: 1.0713655`
  - `1300: 1.0713979`
  - `1400: 1.0714879`
- 生成 sanity check 结论：
  - 模型可以正常按 Qwen chat template 回答。
  - 基础对话、翻译、简单代码生成、简单多轮记忆均可用。
  - 专有缩写消歧与严格格式服从仍偏弱，说明这是一份“已能聊天”的 SFT 模型，但还不是强 instruction model。
- 代表性生成结果：
  - 自我介绍：`你好，我是一名AI助手，致力于为用户提供最优质的服务。`
  - 翻译：`Today's weather is nice, let's go for a walk in the park.`
  - Python 函数：能正确给出 `def reverse_string(s): return s[::-1]`
  - 多轮记忆：能记住“最喜欢的颜色是蓝色”，但回答成完整句 `我最喜欢的颜色是蓝色。`，没有完全遵守“只回答颜色”
  - 失败样例：对 `SFT 和 DPO 的区别` 这个 acronym-heavy 提问，模型把缩写错误展开成了无关组织名

### Known risks / TODO

- 这份模型已经具备可用 chat 能力，适合作为后续 DPO 初始化。
- 但如果论文或下游任务特别依赖强 instruction adherence，仍建议通过后续 DPO 进一步强化格式服从和术语理解。

## 2026-03-17 - SFT checkpoint cleanup

### Scope

- 无代码改动。
- 按用户要求，仅保留 `qwen2.5-1.5b` 这轮 full-SFT run 的最后一个 checkpoint，删除更早的中间 checkpoint。

### Changed files

1. `develop.md`

### Validation

- 清理前检查：
  - `find /home/lhf_hongfu_gmail_com/tunix/runs/sft_qwen2p5_1p5b_ultrafeedback_full_full_20260317_003657/checkpoints -maxdepth 1 -mindepth 1 | sort`
- 删除中间 checkpoint：
  - 通过 Python `shutil.rmtree(...)` 删除 `1200`、`1300`、`1400`
- 清理后检查：
  - `find /home/lhf_hongfu_gmail_com/tunix/runs/sft_qwen2p5_1p5b_ultrafeedback_full_full_20260317_003657/checkpoints -maxdepth 1 -mindepth 1 | sort`

### Validation results

- 清理前 checkpoint 为：
  - `1200`
  - `1300`
  - `1400`
  - `1493`
- 清理后仅保留：
  - `1493`
- `exported_model` 与 TensorBoard 目录未删除，后续仍可直接用于 DPO 初始化与结果回查。

### Known risks / TODO

- 无代码风险。

## 2026-03-17 - Add reproducibility note for Qwen2.5-1.5B SFT experiment

### Scope

- 新增一份独立的实验记录文档，说明这次 `qwen2.5-1.5b` UltraFeedback full-SFT 是如何实现的，以及哪条命令可以直接复现。

### Changed files

1. `develop.md`
2. `examples/ultrafeedback/paper_experiment.md`

### Validation

- 检查新增文档内容是否覆盖：
  - 实现文件
  - 数据切分
  - 超参数
  - 精确复现命令
  - 输出目录
  - 后续 DPO 应使用的模型路径
  - 基本 sanity check 命令

### Validation results

- 已新增独立文档：
  - `examples/ultrafeedback/paper_experiment.md`
- 文档中包含本次实际 full-SFT run 的实现说明与可复制命令。

### Known risks / TODO

- 文档里的固定输出路径引用的是当前已完成的这次 run；若用户重新训练，实际 `RUN_ROOT` 会随新的 `RUN_TS` 改变。

## 2026-03-17 - Rename experiment note to paper_experiment.md

### Scope

- 无逻辑改动。
- 将 `examples/ultrafeedback` 下的实验记录文档重命名为 `paper_experiment.md`。

### Changed files

1. `develop.md`
2. `examples/ultrafeedback/paper_experiment.md`

### Validation

- 检查原文件名引用：
  - `rg -n "qwen2p5_1p5b_sft_experiment\\.md|paper_experiment\\.md" -S .`
- 重命名后检查目录：
  - `ls -l examples/ultrafeedback`

### Validation results

- 实验说明文档现位于：
  - `examples/ultrafeedback/paper_experiment.md`
- `develop.md` 中相关引用已同步更新。

### Known risks / TODO

- 无代码风险。

## 2026-03-17 - DPO-from-SFT smoke validation and local INTERNAL model loading fix

### Scope

- 修复 `qwen2.5-1.5b` 的 DPO-from-SFT launcher，使其像 SFT launcher 一样通过临时 YAML 注入嵌套配置，避免 CLI 覆盖把整段 `training_config` / `dpo_config` 替换坏。
- 为 OSS 模式补充 `ModelSource.INTERNAL` 的本地路径加载分支，使 DPO 可以直接从本地 `exported_model` 目录加载 actor/reference base。
- 运行 DPO smoke 验证：
  - `baseline` 完整通过
  - `outlier_l2` 的 DBC 训练路径通过，但最终导出因磁盘写满失败

### Changed files

1. `develop.md`
2. `examples/dpo/run_qwen2p5_1p5b_ultrafeedback_from_sft.sh`
3. `tunix/models/automodel.py`
4. `tests/models/automodel_test.py`

### Validation

- `bash -n examples/dpo/run_qwen2p5_1p5b_ultrafeedback_from_sft.sh`
- `source /home/lhf_hongfu_gmail_com/.venvs/DPO/bin/activate && PYTHONPATH=/home/lhf_hongfu_gmail_com/tunix python tests/models/automodel_test.py`
- `source /home/lhf_hongfu_gmail_com/.venvs/DPO/bin/activate && PYTHONPATH=/home/lhf_hongfu_gmail_com/tunix python tests/cli/dpo_main_test.py`
- `source /home/lhf_hongfu_gmail_com/.venvs/DPO/bin/activate && set -a && source my_example/.env && set +a && RUN_TS=$(date +%Y%m%d_%H%M%S) && export RUN_TS && export RUN_ROOT=/home/lhf_hongfu_gmail_com/tunix/runs/dpo_qwen2p5_1p5b_ultrafeedback_from_sft_baseline_full_smoke_${RUN_TS} && ./examples/dpo/run_qwen2p5_1p5b_ultrafeedback_from_sft.sh smoke baseline /home/lhf_hongfu_gmail_com/tunix/runs/sft_qwen2p5_1p5b_ultrafeedback_full_full_20260317_003657/exported_model`
- `source /home/lhf_hongfu_gmail_com/.venvs/DPO/bin/activate && set -a && source my_example/.env && set +a && RUN_TS=$(date +%Y%m%d_%H%M%S) && export RUN_TS && export RUN_ROOT=/home/lhf_hongfu_gmail_com/tunix/runs/dpo_qwen2p5_1p5b_ultrafeedback_from_sft_outlier_l2_full_smoke_${RUN_TS} && ./examples/dpo/run_qwen2p5_1p5b_ultrafeedback_from_sft.sh smoke outlier_l2 /home/lhf_hongfu_gmail_com/tunix/runs/sft_qwen2p5_1p5b_ultrafeedback_full_full_20260317_003657/exported_model`
- `source /home/lhf_hongfu_gmail_com/.venvs/DPO/bin/activate && set -a && source my_example/.env && set +a && RUN_TS=$(date +%Y%m%d_%H%M%S) && export RUN_TS && export RUN_ROOT=/home/lhf_hongfu_gmail_com/tunix/runs/dpo_qwen2p5_1p5b_ultrafeedback_from_sft_self_inf_batch_full_smoke_${RUN_TS} && ./examples/dpo/run_qwen2p5_1p5b_ultrafeedback_from_sft.sh smoke self_inf_batch /home/lhf_hongfu_gmail_com/tunix/runs/sft_qwen2p5_1p5b_ultrafeedback_full_full_20260317_003657/exported_model`
- `df -h /home/lhf_hongfu_gmail_com/tunix /tmp`

### Validation results

- DPO launcher shell syntax 检查通过。
- `tests/models/automodel_test.py` 通过，新增 `INTERNAL` 本地路径分支测试。
- `tests/cli/dpo_main_test.py` 通过，说明现有 DPO CLI 回归未破坏。
- `baseline` smoke run 成功完成训练、评估、checkpoint 保存与最终导出：
  - run 目录：`/home/lhf_hongfu_gmail_com/tunix/runs/dpo_qwen2p5_1p5b_ultrafeedback_from_sft_baseline_full_smoke_20260317_032140`
  - exported model：`/home/lhf_hongfu_gmail_com/tunix/runs/dpo_qwen2p5_1p5b_ultrafeedback_from_sft_baseline_full_smoke_20260317_032140/exported_model`
  - 最后一步 `dpo/eval/loss=0.69140625`
  - 最后一步 `dpo/eval/rewards/accuracy=0.27083334`
  - 最后一步 `dpo/train/loss=0.69140625`
  - 最后一步 `dpo/train/rewards/accuracy=0.5`
- `outlier_l2` smoke run 已进入 `CuratedDPOTrainer`，说明 DBC 代码路径生效：
  - run 目录：`/home/lhf_hongfu_gmail_com/tunix/runs/dpo_qwen2p5_1p5b_ultrafeedback_from_sft_outlier_l2_full_smoke_20260317_032730`
  - 日志确认：`Dynamic batch curation enabled for DPO: using CuratedDPOTrainer (curation_variant=outlier_l2, curation_threshold=2.0, self_influence_dot_threshold=0.0, gradient_accumulation_steps=2).`
  - 训练与 checkpoint 保存通过，失败点仅在最终 `exported_model` safetensors 序列化
  - 失败原因为：`No space left on device (os error 28)`
- `self_inf_batch` smoke run 已进入 `CuratedDPOTrainer`，并完成实际训练步与 checkpoint 写入，说明另一条 DBC variant 也能跑通：
  - run 目录：`/home/lhf_hongfu_gmail_com/tunix/runs/dpo_qwen2p5_1p5b_ultrafeedback_from_sft_self_inf_batch_full_smoke_20260317_034030`
  - 日志确认：`Dynamic batch curation enabled for DPO: using CuratedDPOTrainer (curation_variant=self_inf_batch, curation_threshold=2.0, self_influence_dot_threshold=0.0, gradient_accumulation_steps=2).`
  - 已完成 `step 0` eval、`checkpoint step 1` 保存，以及 `train step 1-4`
  - 该 variant 单步明显更慢；本轮 smoke 在确认训练路径正常后手动停止，并清理了临时目录以回收磁盘空间
- 当前根分区磁盘已满：
  - `df -h` 显示 `/dev/root` 可用空间仅 `76K`，使用率 `100%`

### Known risks / TODO

- 目前 baseline smoke 已确认可用，但在释放磁盘空间前，任何新的 full run 或 DBC smoke/final export 都有较高概率因磁盘空间不足失败。
- 本次验证已证明 `DBC` 训练分支本身可进入并执行；剩余问题是环境存储空间，而不是 DPO/DBC 逻辑错误。
- 为继续工作，本轮已清理 baseline/outlier/self-inf 的临时 smoke 目录，当前磁盘空间比验证当时宽裕，但 full DPO 仍建议在运行前确认根分区有充足余量。

## 2026-03-17 - DPO smoke re-validation under sandbox restrictions

### Scope

- 在当前 worker 上重新复跑 `qwen2.5-1.5b` 的 DPO smoke，确认最新代码和最新 SFT 导出模型在真实环境下的可用性。
- 记录 baseline 与 `outlier_l2` DBC 的真实 run 目录、指标和失败点。
- 回收本轮生成的 smoke 产物，为后续 full DPO 释放磁盘空间。
- 本轮无新的代码改动；仅做运行验证、磁盘清理和开发日志补录。

### Changed files

1. `develop.md`

### Validation

- `source /home/lhf_hongfu_gmail_com/.venvs/DPO/bin/activate && set -a && source /home/lhf_hongfu_gmail_com/tunix/my_example/.env && set +a && RUN_TS=$(date +%Y%m%d_%H%M%S) && export RUN_TS && export RUN_ROOT=/home/lhf_hongfu_gmail_com/tunix/runs/dpo_qwen2p5_1p5b_ultrafeedback_from_sft_baseline_full_smoke_${RUN_TS} && ./examples/dpo/run_qwen2p5_1p5b_ultrafeedback_from_sft.sh smoke baseline /home/lhf_hongfu_gmail_com/tunix/runs/sft_qwen2p5_1p5b_ultrafeedback_full_full_20260317_003657/exported_model`
- `source /home/lhf_hongfu_gmail_com/.venvs/DPO/bin/activate && set -a && source /home/lhf_hongfu_gmail_com/tunix/my_example/.env && set +a && RUN_TS=$(date +%Y%m%d_%H%M%S) && export RUN_TS && export RUN_ROOT=/home/lhf_hongfu_gmail_com/tunix/runs/dpo_qwen2p5_1p5b_ultrafeedback_from_sft_outlier_l2_full_smoke_${RUN_TS} && ./examples/dpo/run_qwen2p5_1p5b_ultrafeedback_from_sft.sh smoke outlier_l2 /home/lhf_hongfu_gmail_com/tunix/runs/sft_qwen2p5_1p5b_ultrafeedback_full_full_20260317_003657/exported_model`
- `python - <<'PY' ... event_accumulator ... PY`
- `df -h /home/lhf_hongfu_gmail_com/tunix /tmp`
- `du -sh /home/lhf_hongfu_gmail_com/tunix/runs/dpo_qwen2p5_1p5b_ultrafeedback_from_sft_baseline_full_smoke_20260317_141006 /home/lhf_hongfu_gmail_com/tunix/runs/dpo_qwen2p5_1p5b_ultrafeedback_from_sft_outlier_l2_full_smoke_20260317_141540 /home/lhf_hongfu_gmail_com/tunix/runs/sft_qwen2p5_1p5b_ultrafeedback_full_full_20260317_003657`
- `rm -rf /home/lhf_hongfu_gmail_com/tunix/runs/dpo_qwen2p5_1p5b_ultrafeedback_from_sft_baseline_full_smoke_20260317_141006 /home/lhf_hongfu_gmail_com/tunix/runs/dpo_qwen2p5_1p5b_ultrafeedback_from_sft_outlier_l2_full_smoke_20260317_141540`

### Validation results

- `baseline` smoke 在真实 TPU 环境下完整通过：
  - run 目录：`/home/lhf_hongfu_gmail_com/tunix/runs/dpo_qwen2p5_1p5b_ultrafeedback_from_sft_baseline_full_smoke_20260317_141006`
  - 已写出 checkpoint：`1`、`20`
  - 已成功导出完整模型到 `exported_model`
  - event file：`tensorboard/events.out.tfevents.1773756620.t1v-n-21f197d2-w-0`
  - 最后一步 `dpo/eval/loss=0.69140625`
  - 最后一步 `dpo/eval/rewards/accuracy=0.27083334`
  - 最后一步 `dpo/eval/rewards/margin=-0.00072797`
  - 最后一步 `dpo/train/loss=0.69140625`
  - 最后一步 `dpo/train/rewards/accuracy=0.5`
- `outlier_l2` DBC smoke 在真实 TPU 环境下完成了训练与 checkpoint：
  - run 目录：`/home/lhf_hongfu_gmail_com/tunix/runs/dpo_qwen2p5_1p5b_ultrafeedback_from_sft_outlier_l2_full_smoke_20260317_141540`
  - 日志确认进入 `CuratedDPOTrainer`
  - 已写出 checkpoint：`1`、`20`
  - event file：`tensorboard/events.out.tfevents.1773756955.t1v-n-21f197d2-w-0`
  - 最后一步 `dpo/eval/loss=0.6875`
  - 最后一步 `dpo/eval/rewards/accuracy=0.375`
  - 最后一步 `dpo/eval/rewards/margin=-0.00099945`
  - 最后一步 `dpo/train/loss=0.6904296875`
  - 最后一步 `dpo/train/rewards/accuracy=0.5`
  - 最后一步 `dpo/train/dbc/keep_ratio=1.0`
- `outlier_l2` smoke 的失败点仅在最终导出：
  - `safetensors_rust.SafetensorError: No space left on device (os error 28)`
  - `exported_model` 当时只留下了不完整产物，不能当作成功导出。
- 本轮已删除这两个 smoke run 目录，当前磁盘空间回升到：
  - `/dev/root` 已用 `85G / 97G`
  - 可用空间约 `13G`

### Known risks / TODO

- 当前可以确认：
  - baseline full 命令可直接跑
  - DBC 训练分支可直接跑
- 当前不能确认：
  - 在当前磁盘余量下，长时间 full DPO 加最终导出是否始终稳定
- 若继续 full DPO，建议随时监控根分区空间，避免再次在导出阶段失败。

## 2026-03-17 - README pointers for DPO commands

### Scope

- 核对当前仓库里是否已经有写明 `qwen2.5-1.5b` 的 SFT -> DPO 命令位置。
- 本轮无代码改动，仅确认文档入口。

### Changed files

1. `develop.md`

### Validation

- `rg -n "run_qwen2p5_1p5b_ultrafeedback_from_sft\\.sh|outlier_l2|self_inf_batch|SFT_MODEL|full baseline" examples/ultrafeedback examples/dpo examples/sft -S`
- `sed -n '1,260p' examples/ultrafeedback/README.md`
- `sed -n '1,260p' examples/ultrafeedback/paper_experiment.md`

### Validation results

- `examples/ultrafeedback/README.md` 已写明端到端 workflow，包括：
  - SFT 命令
  - DPO smoke 命令
  - DPO full 命令
  - `baseline` / `outlier_l2` / `self_inf_batch`
- `examples/ultrafeedback/paper_experiment.md` 已写明：
  - 这次实际 SFT 实验的完整复现命令
  - 实际 `SFT_MODEL` 路径
  - 说明后续应把该 `SFT_MODEL` 传给 DPO launcher
- `examples/dpo/README.md` 也保留了 DPO launcher 的单独说明。

### Known risks / TODO

- 当前 `paper_experiment.md` 还没有把这台 worker 上的“带真实 `SFT_MODEL` 路径的 DPO full 命令”逐条写死；如果需要，可以后续补进去。

## 2026-03-17 - DPO hyperparameter summary review

### Scope

- 核对 `qwen2.5-1.5b` 这条 DPO-from-SFT recipe 的当前默认超参数。
- 本轮无代码改动，仅做配置解读。

### Changed files

1. `develop.md`

### Validation

- `sed -n '1,220p' examples/dpo/qwen2p5_1p5b_ultrafeedback_from_sft.yaml`
- `sed -n '1,220p' examples/dpo/qwen2p5_1p5b_ultrafeedback_from_sft_lora.yaml`
- `sed -n '1,240p' examples/dpo/run_qwen2p5_1p5b_ultrafeedback_from_sft.sh`
- `nl -ba examples/dpo/qwen2p5_1p5b_ultrafeedback_from_sft.yaml | sed -n '1,220p'`
- `nl -ba examples/dpo/qwen2p5_1p5b_ultrafeedback_from_sft_lora.yaml | sed -n '1,220p'`
- `nl -ba examples/dpo/run_qwen2p5_1p5b_ultrafeedback_from_sft.sh | sed -n '1,220p'`

### Validation results

- 当前 full DPO 默认配置已确认：
  - `batch_size=2`
  - `eval_batch_size=2`
  - `gradient_accumulation_steps=4`
  - `max_steps=2000`
  - `eval_every_n_steps=200`
  - `optimizer=adamw`
  - `peak_value=5e-6`
  - `warmup_steps=200`
  - `decay_steps=2000`
  - `weight_decay=0.1`
  - `max_grad_norm=0.1`
  - `beta=0.01`
  - `max_prompt_length=512`
  - `max_response_length=512`
- 当前 DBC 默认配置已确认：
  - `outlier_l2`: `curation_threshold=2.0`
  - `self_inf_batch`: `self_influence_dot_threshold=0.0`
- launcher 的 smoke profile 会覆盖为：
  - `max_steps=20`
  - `eval_every_n_steps=10`
  - `gradient_accumulation_steps=2`
  - `warmup_steps=2`
  - `decay_steps=20`
- LoRA DPO recipe 与 full DPO 的训练超参数相同，仅额外增加：
  - `rank=64`
  - `alpha=64`
  - `module_path=.*q_proj|.*k_proj|.*v_proj|.*o_proj|.*gate_proj|.*up_proj|.*down_proj`

### Known risks / TODO

- 当前这些 DPO 参数属于偏保守的 full-finetuning 设定；后续若 DBC 触发率仍偏低，可以优先从 `curation_threshold` 而不是整体学习率开始调。

## 2026-03-17 - Runtime environment clarification

### Scope

- 说明当前 `qwen2.5-1.5b` SFT/DPO workflow 相比之前的运行环境是否发生变化。
- 本轮无代码改动，仅记录结论。

### Changed files

1. `develop.md`

### Validation

- 核对当前 launcher 与文档中的环境入口：
  - `examples/sft/ultrafeedback/run_qwen2p5_1p5b_ultrafeedback.sh`
  - `examples/dpo/run_qwen2p5_1p5b_ultrafeedback_from_sft.sh`
  - `examples/ultrafeedback/README.md`
  - `examples/ultrafeedback/paper_experiment.md`

### Validation results

- 运行环境本身没有本质变化：
  - 仍然使用 `/home/lhf_hongfu_gmail_com/.venvs/DPO`
  - 仍然在同一台 TPU worker 上运行
  - 仍然需要先加载 `my_example/.env` 或 `.env`
  - 仍然依赖 `HF_TOKEN`
- 相比之前变化的是 workflow 和代码路径，而不是基础环境：
  - 默认改成了 `qwen2.5-1.5b` 的 `SFT -> DPO`
  - DPO 会从本地 `SFT exported_model` 读取 actor/reference base
  - DPO 默认 `ft-mode` 现在是 `full`
- 运行时需要额外注意的环境问题：
  - 当前根分区空间需要在 full DPO 前留出足够余量
  - 在 Codex 沙箱里跑 TPU 任务会被 metadata/network 限制，因此真实训练需要在沙箱外执行

### Known risks / TODO

- 如果后续更换 worker、TPU 拓扑或 venv，再单独补记录。

---

## 2026-07-17 - GSM8K GRPO reproduction guide review

### Scope

- Read `GSM8K_GRPO_Reproduction_Guide.md` and checked the documented GSM8K GRPO reproduction workflow against the current repository.
- No code changes; this entry only records the review.

### Changed files

1. `develop.md`

### Validation

- `git branch --show-current`
- `git rev-parse HEAD`
- `git status --short`
- `sed -n '1,240p' GSM8K_GRPO_Reproduction_Guide.md`
- `sed -n '1,240p' ENV_SETUP.md`
- Reviewed `my_example/run_baseline.sh`, `my_example/run_dbc_self_inf_batch.sh`, `my_example/run_dbc_self_inf_group.sh`, and `my_example/run_dbc_outlier_l2.sh`.

### Validation results

- Current commit is the guide's reference commit: `a448e1f72cd7eafd6e490d66ec1066b10c5a5906`.
- Current local branch is `for_GRPO`, rather than the guide's branch name `my-changes`; the commit identity matches.
- All four documented experiment launchers exist and consistently invoke `my_example/run_grpo_gemma.sh`.
- The workflow expects `.venv_jax081`, JAX 0.8.1, and a TPU backend with four visible JAX devices for `--mesh-counts 4,1`.
- No training was launched during this documentation review.

### Known risks / TODO

- Before running, verify TPU visibility, dependency versions, model/data credentials, and sufficient disk space.
- Use unique checkpoint and metrics directories for every run; do not reuse a completed checkpoint when checking whether training starts normally.
- Run a short smoke test before committing TPU time to all four full experiments.

---

## 2026-07-17 - GSM8K server JAX import failure diagnosis

### Scope

- Diagnosed `ModuleNotFoundError: No module named 'jax'` after activating `.venv_jax081` on the TPU worker.
- Clarified that the `for_GRPO` branch is a user-owned copy of the collaborator's reference commit and is suitable for reproduction.
- No experiment code changes; this entry only records the diagnosis.

### Changed files

1. `develop.md`

### Validation

- Reviewed the dependency declarations in `pyproject.toml`.
- Reviewed the virtual-environment and JAX installation instructions in `ENV_SETUP.md`.
- Reviewed `.gitignore` rules for virtual environments.

### Validation results

- Git branches and clones carry repository files, but do not carry packages installed in a Python virtual environment.
- `jax[tpu]>=0.6.0,!=0.7.2,<=0.8.1` is declared in the `prod` optional dependency group.
- The `dev` optional dependency group is empty, so `pip install -e ".[dev]"` alone does not install JAX.
- The exception occurs before TPU discovery; it proves only that JAX is absent from the active interpreter.
- The previously used DTV-PPO environment is separate unless that exact environment is activated or deliberately reused.

### Known risks / TODO

- Confirm that `python` and `pip` both resolve inside `.venv_jax081` before installing.
- Install the TPU-compatible JAX 0.8.1 build and the project dependencies, then verify `backend=tpu` and four visible devices.
- If TPU detection fails after JAX imports successfully, separately inspect `/dev/accel*`, libtpu initialization, and TPU VM configuration.

---

## 2026-07-17 - TPU device discovery hang diagnosis

### Scope

- Interpreted the server output after JAX 0.8.1 installation: `/dev/accel*` is absent and JAX TPU client initialization hangs until interrupted.
- Accounted for the previously working DTV-PPO environment at `/home/jason_chia925_gmail_com/.venvs/PPO311` as a control environment.
- No experiment code changes; this entry only records the diagnosis.

### Changed files

1. `develop.md`

### Validation

- Compared the reported traceback with JAX TPU backend initialization behavior.
- Consulted the current Google Cloud TPU JAX troubleshooting, TPU FAQ, TPU runtime, and JAX slice documentation.

### Validation results

- JAX 0.8.1 imports successfully, so Python package installation is no longer the blocker.
- `ls: cannot access '/dev/accel*': No such file or directory` is not a Unix permission-denied result; `sudo` alone is therefore not the likely fix.
- The traceback ends in TPU client creation only because the user interrupted a hanging initialization; it does not establish a Python-code failure.
- A TPU slice can also make `jax.device_count()` wait for other hosts, so the resource topology and whether all workers must participate need to be confirmed.
- Testing the same bounded JAX probe in `PPO311` will distinguish a machine/resource problem from a new-environment compatibility problem.

### Known risks / TODO

- Confirm whether `PPO311` can still see TPU devices on this exact worker.
- Check `tpu-info`, PCI/device nodes, TPU-related environment variables, active TPU processes, TPU logs, and the Cloud resource READY/topology state.
- Do not restart TPU services or the VM until the read-only checks identify the resource type and likely failure mode.

---

## 2026-07-17 - TPU topology confirmed with PPO311 control environment

### Scope

- Reviewed the attached server diagnostics from the known-good `PPO311` environment.
- Determined the TPU topology and narrowed the new environment failure to its JAX/libtpu software stack.
- No experiment code changes; this entry only records the diagnosis.

### Changed files

1. `develop.md`

### Validation

- Reviewed the attached output for JAX device discovery, package versions, PCI devices, `/dev/vfio`, TPU agents, and running processes.
- Cross-checked current Google Cloud TPU and libtpu compatibility documentation.

### Validation results

- The worker is a single-host `v5p-8` resource (`ACCELERATOR_TYPE=v5p-8`, `WORKER_ID=0`) with four local TPU devices.
- `PPO311` successfully initializes the TPU with `jax==0.10.2`, `jaxlib==0.10.2`, and `libtpu==0.0.42.1`.
- Four Google accelerator PCI functions and `/dev/vfio` are present; absence of `/dev/accel*` is not evidence of failure on this VM.
- The TPU hardware, runtime, user permissions, and single-host topology are therefore not the blocker.
- The remaining likely difference is the exact `jax`, `jaxlib`, and `libtpu` package set in `.venv_jax081`.

### Known risks / TODO

- Capture `pip show` and `pip check` output from `.venv_jax081` before changing packages.
- Avoid switching the Tunix experiment directly to JAX 0.10.2 because the repository declares JAX `<=0.8.1` and compatibility has not been validated.
- If testing a newer libtpu with JAX 0.8.1, do so only in `.venv_jax081` and retain the known-good PPO311 environment unchanged.

---

## 2026-07-17 - GSM8K JAX 0.8.1 TPU environment validated

### Scope

- Reviewed the final dependency and TPU discovery output from `.venv_jax081`.
- Confirmed that no libtpu replacement is needed before beginning the GSM8K smoke test.
- No experiment code changes; this entry only records the environment validation.

### Changed files

1. `develop.md`

### Validation

- `python -m pip show jax jaxlib libtpu`
- `python -m pip check`
- Bounded JAX TPU probe using `timeout 30s`.

### Validation results

- `.venv_jax081` contains `jax==0.8.1`, `jaxlib==0.8.1`, and `libtpu==0.0.30`.
- `pip check` reports no broken requirements.
- JAX initializes the `tpu` backend and reports four local `TpuDevice` instances on process 0.
- The environment now satisfies the launcher's `--mesh-counts 4,1` device requirement.
- No package change is warranted; the proposed libtpu 0.0.42.1 experiment was not performed.

### Known risks / TODO

- The earlier one-off TPU initialization hang may have been transient startup latency or temporary runtime contention; retain bounded probes if it recurs.
- Before a full experiment, validate imports, credentials, disk capacity, and launch a short baseline smoke test with fresh metrics and checkpoint directories.
- Do not run PPO and GSM8K GRPO concurrently because both workloads may attempt to claim the same four TPU devices.

---

## 2026-07-17 - GSM8K credential-file check interpretation

### Scope

- Explained the meaning and impact of a missing `my_example/.env` file for the default GSM8K launcher.
- Checked the launcher's actual data source and authentication-variable usage.
- No experiment code changes; this entry only records the review.

### Changed files

1. `develop.md`

### Validation

- Reviewed `my_example/run_grpo_gemma.sh`, `my_example/auth.py`, `my_example/data.py`, and `my_example/model.py`.

### Validation results

- `my_example/.env missing` means only that the optional local shell environment file does not exist.
- The default launcher uses TFDS (`--source tfds`), not Kaggle, so `KAGGLE_USERNAME` and `KAGGLE_KEY` are not required for this default command.
- The launcher downloads `google/gemma-3-1b-it` from Hugging Face and reads `HF_TOKEN` or `HUGGINGFACE_TOKEN`; a token or an existing authenticated/cache state may therefore be required.
- WandB is disabled by the default launcher, so `WANDB_API_KEY` is not required.
- The environment and TPU import checks passed; the root filesystem currently has approximately 25 GB free.

### Known risks / TODO

- Verify Hugging Face authentication and acceptance of the gated Gemma model terms without printing the token.
- Verify that the GCS tokenizer path is readable and that enough disk remains for the model, dataset, checkpoints, and logs.
- Keep secrets out of Git, terminal transcripts, and chat messages; `my_example/.env` is intended to remain local.

---

## 2026-07-17 - Hugging Face token permission guidance

### Scope

- Clarified token recovery and minimum permissions needed to download the gated Gemma model for GSM8K reproduction.
- No experiment code changes; this entry only records credential guidance.

### Changed files

1. `develop.md`

### Validation

- Consulted the current official Hugging Face user-token, authentication, and gated-model documentation.

### Validation results

- If the full secret value of an existing token was not retained and the UI exposes only its name, a new token should be created rather than attempting to recover the old secret.
- Downloading `google/gemma-3-1b-it` requires only read access; write permission is unnecessary.
- A fine-grained token restricted to `google/gemma-3-1b-it` is the least-privilege option; a general read token is the simpler acceptable alternative.
- Gated-model access is granted to the individual Hugging Face account, so that same account must first accept/request access to the Gemma repository in the browser.

### Known risks / TODO

- Store the newly displayed `hf_...` secret immediately and do not expose it in chat, screenshots, shell history, or Git.
- Verify authentication with `hf auth whoami` and a small authorized model-file download before launching training.

---

## 2026-07-17 - Local `.env` loading clarification

### Scope

- Explained why `HF_TOKEN` is absent from the current shell even though `my_example/.env` exists.
- No experiment code changes; this entry only records credential-loading guidance.

### Changed files

1. `develop.md`

### Validation

- Rechecked the environment-loading block at the beginning of `my_example/run_grpo_gemma.sh`.

### Validation results

- Creating `my_example/.env` does not automatically export its variables into an already-running interactive shell.
- `run_grpo_gemma.sh` sources the file with `set -a`, so a correctly formatted `HF_TOKEN=hf_...` entry will be exported for the Python process when the launcher runs.
- A pre-source interactive-shell check is therefore expected to report that `HF_TOKEN` is unset.

### Known risks / TODO

- Validate `.env` shell syntax and variable presence without printing the secret.
- Test authenticated access to `google/gemma-3-1b-it/config.json` before starting the full training run.

---

## 2026-07-17 - Gemma gated-repository 403 diagnosis

### Scope

- Interpreted the Hugging Face `GatedRepoError` returned for `google/gemma-3-1b-it/config.json`.
- Clarified that model authorization is account-scoped rather than server-scoped.
- No experiment code changes; this entry only records access guidance.

### Changed files

1. `develop.md`

### Validation

- Reviewed the reported Hugging Face HTTP 403 traceback and its explicit authorization message.
- Rechecked the official Hugging Face gated-model access workflow.

### Validation results

- Network connectivity and the download code path reached Hugging Face successfully.
- Hugging Face rejected the authenticated account because it is not in the authorized list for `google/gemma-3-1b-it`.
- Moving to a colleague's server is not required; the user must request/accept access in the browser using the same account that issued the token.
- Once access is granted, the existing token may work if it has general read access; a repository-scoped fine-grained token may need its resource scope updated or a new token created.

### Known risks / TODO

- Do not use or request a colleague's personal token; gated-model authorization and license acceptance are individual-account matters.
- Repeat the small `config.json` download test after approval before starting training.

---

## 2026-07-17 - Gemma gated access validated

### Scope

- Recorded successful authenticated access to `google/gemma-3-1b-it` from the TPU worker.
- No experiment code changes; this entry only records the validation result.

### Changed files

1. `develop.md`

### Validation

- Loaded `my_example/.env` into the shell.
- Downloaded `google/gemma-3-1b-it/config.json` with `huggingface_hub.hf_hub_download` and `HF_TOKEN`.

### Validation results

- The request completed successfully and cached `config.json` under the user's Hugging Face cache.
- The token is valid, the account has accepted/received Gemma gated access, and the worker can reach Hugging Face.
- Hugging Face model authorization is no longer a blocker for the GSM8K experiment.

### Known risks / TODO

- A successful small-file test does not yet prove that the full model download will fit in the approximately 25 GB of remaining root-disk space.
- Proceed with a short baseline smoke run using fresh checkpoint and metrics directories before launching the complete experiment matrix.

---

## 2026-07-17 - GSM8K baseline smoke command review

### Scope

- Reviewed the guide, baseline wrapper, launcher argument ordering, dataset splitting, max-step calculation, checkpoint configuration, and post-train restore path.
- Derived a one-step baseline smoke command without changing experiment code or scripts.
- No experiment code changes; this entry only records the review.

### Changed files

1. `develop.md`

### Validation

- Reviewed `GSM8K_GRPO_Reproduction_Guide.md`.
- Reviewed `my_example/run_baseline.sh`, `my_example/run_grpo_gemma.sh`, `my_example/config.py`, `my_example/main.py`, and `my_example/train.py`.
- Confirmed the CLI help output supplied from the TPU worker.

### Validation results

- The existing scripts are the intended entrypoints; no new launcher is necessary.
- User arguments occur after launcher defaults, so duplicate argparse options are safely overridden by the final user-provided values.
- With `train_micro_batch_size=4`, `max_train_examples=8`, `train_fraction=0.9`, and one epoch, the effective training split contains one batch and produces `max_steps=1`.
- `save_interval_steps=1` exercises checkpoint save, and retaining post-train evaluation exercises the explicit Orbax restore path that previously failed around WandB monitoring.
- `--num-test-batches 1` assumes a default test micro-batch size of 32 in the compatibility layer; explicitly passing `--test-micro-batch-size 1` makes this smoke evaluate one example.
- The Grain jaxlib-extension warning concerns optional multiprocess worker profiling and is non-fatal for this launcher.

### Known risks / TODO

- The first smoke run still needs to download the full model, tokenizer, and TFDS data, so initialization may be much longer than the single training step.
- Monitor disk usage because only about 25 GB was free before the model/checkpoint download.
- Treat the smoke as successful only if training completes, checkpoint restore completes, post-train evaluation completes, and the wrapper exits with status 0.

---

## 2026-07-17 - First GSM8K baseline smoke failure diagnosis

### Scope

- Reviewed the attached output from the one-step baseline smoke run.
- Identified a missing environment dependency during TFDS GSM8K preparation.
- No experiment code changes; this entry only records the diagnosis.

### Changed files

1. `develop.md`

### Validation

- Read the complete attached traceback from `run_baseline.sh` through `tfds.data_source`.
- Mapped the failure to TFDS/etils importing the backport module `importlib_resources`.

### Validation results

- The run failed before model loading, TPU compilation, training, checkpoint save, or checkpoint restore.
- The fatal error is `ModuleNotFoundError: No module named 'importlib_resources'`.
- The Grain profiling warning is unrelated and non-fatal.
- The `data/train/gsm8k/1.0.0 has no dataset_info.json` warning indicates an absent or incomplete prepared TFDS dataset, which is expected around a failed first preparation attempt.
- Installing the missing `importlib_resources` package in `.venv_jax081` is the minimal next action; no repository code change is warranted.

### Known risks / TODO

- After installing the package, retry with fresh metrics/checkpoint directories while reusing the dataset directory.
- If TFDS then reports corruption or refuses to prepare the incomplete directory, move that specific GSM8K version directory aside before retrying rather than deleting broad data paths.

---

## 2026-07-17 - GSM8K run and log output-path review

### Scope

- Mapped the existing launcher's model, checkpoint, TensorBoard, stdout, and exported-result output controls.
- Derived a command layout that stores run artifacts under repository-root `runs/` and logs under repository-root `logs/` without modifying scripts.
- No experiment code changes; this entry only records the review.

### Changed files

1. `develop.md`

### Validation

- Reviewed the post-train save section in `my_example/main.py`.
- Reviewed output-path handling in `my_example/run_baseline.sh` and `my_example/run_grpo_gemma.sh`.
- Checked `.gitignore` coverage for root `runs/` and `logs/` directories.

### Validation results

- `--checkpoint-root` controls Orbax training checkpoints.
- `--output-dir` controls the final merged LoRA model directory and is destructively recreated by the program, so it must be unique per run.
- `--metrics-log-dir` controls TensorBoard event files.
- `TUNIX_MY_RESULT_DIR` controls wrapper stdout logs and exported summaries/plots.
- Root `runs/` and `logs/` are not currently ignored by Git.

### Known risks / TODO

- Do not stage or commit model/checkpoint/log artifacts from `runs/` or `logs/`.
- Keep timestamped unique run directories because an existing `--output-dir` is removed before saving the merged model.
- Continue monitoring the approximately 25 GB free root filesystem when storing artifacts inside the repository filesystem.

---

## 2026-07-17 - Second GSM8K baseline smoke failure diagnosis

### Scope

- Reviewed the next smoke-run traceback after TFDS dependency repair.
- Identified a missing GCS filesystem plugin while loading the tokenizer.
- No experiment code changes; this entry only records the diagnosis.

### Changed files

1. `develop.md`

### Validation

- Traced the reported failure from `Tokenizer` through `etils.epath`, `fsspec`, and the `gcs` filesystem registry.
- Rechecked the repository's `ENV_SETUP.md` GCS tokenizer dependency note.

### Validation results

- The Gemma model download completed successfully and is now cached locally.
- Mesh creation reported `(4, 1)` successfully.
- The fatal error is `ImportError: Please install gcsfs to access Google Storage` while reading `gs://gemma-data/tokenizers/tokenizer_gemma3.model`.
- `pip check` can still pass because `gcsfs` is an optional runtime plugin not represented as a broken installed-package requirement.
- The Qwix `rngs` message is a warning and did not cause this process termination.

### Known risks / TODO

- Prefer a `gcsfs` version matching the installed `fsspec` version to minimize dependency churn and avoid a `datasets`/`fsspec` conflict.
- Run `pip check` again after installation and perform a direct tokenizer-path read test before rerunning training.
- Reuse the cached model but use fresh run/log paths for the next smoke attempt.

---

## 2026-07-17 - Third GSM8K baseline smoke failure diagnosis

### Scope

- Reviewed the tokenizer initialization failure after GCS access was repaired.
- Identified an installed SentencePiece Python API incompatibility with the reference commit.
- No experiment code changes; this entry only records the diagnosis.

### Changed files

1. `develop.md`

### Validation

- Reviewed `tunix/generate/tokenizer_adapter.py` around tokenizer construction.
- Compared the repository call to the current SentencePiece package/release API information.

### Validation results

- TFDS configuration is correct for the one-step smoke (`max_steps=1`, one train batch, one validation batch, one test example).
- Model cache lookup, GCS tokenizer byte loading, and mesh creation succeeded.
- The fatal call is `SentencePieceProcessor.SetEncodeExtraOptions`, which is absent from the installed processor object.
- The repository has an unpinned `sentencepiece` dependency and expects the legacy CamelCase API.
- Pinning `sentencepiece==0.2.0` in the virtual environment is the minimal compatibility experiment; changing baseline tokenizer code is not yet warranted.

### Known risks / TODO

- Record the currently installed SentencePiece version and exposed method names before changing it.
- After pinning, directly instantiate the repository Tokenizer and encode a short string before restarting training.
- Continue treating the Qwix LoRA RNG message as a warning unless a later failure demonstrates that it affects initialization or training.

---

## 2026-07-17 - Post-train smoke evaluation cache-size diagnosis

### Scope

- Reviewed the smoke failure after one training step completed.
- Traced the post-train sampling length and cache-size calculations.
- No experiment code changes; this entry only records the diagnosis.

### Changed files

1. `develop.md`

### Validation

- Reviewed `my_example/main.py`, `my_example/eval.py`, `my_example/generate.py`, and `tunix/generate/sampler.py`.
- Compared the smoke overrides with launcher/parser defaults.

### Validation results

- The one-step baseline training completed successfully.
- Execution reached `main.py:290`, which is after the explicit checkpoint restore at lines 252-276; checkpoint save and post-train restore therefore completed without the prior WandB/Orbax failure.
- `SamplerWrapper.generate` defaults `max_generation_steps` to 768 and `evaluate` does not override it.
- The smoke's `--total-generation-steps 64` built a cache of `256 + 64 + 256 = 576`, while post-train sampling required a power-of-two padded prompt of 128 plus 768 generation steps, totaling 896.
- The formal launcher default uses 768 generation steps and creates a larger cache, so this specific error is caused by the shortened smoke override rather than the documented baseline command.

### Known risks / TODO

- For a fast clean-exit smoke, skip post-train evaluation while retaining the checkpoint restore and merged-model save path.
- For an end-to-end evaluation smoke, do not reduce `--total-generation-steps` below the standalone evaluator's fixed 768-step request unless the sampler/evaluator interface is changed in a separate branch.
- Do not modify the baseline command or shared sampler behavior solely to accommodate the artificial 64-token smoke override.

---

## 2026-07-17 - Merged LoRA safetensors export failure diagnosis

### Scope

- Reviewed the failure after training, checkpoint restore, and the start of merged-model export.
- Confirmed a JAX-to-NumPy type conversion defect in the shared safetensors saver.
- No experiment code changes; this entry only records the diagnosis.

### Changed files

1. `develop.md`

### Validation

- Reviewed `my_example/model.py`, `tunix/models/gemma3/params.py`, and `tunix/models/safetensors_saver.py`.
- Searched saver implementations and tests for `np.asarray`, `jax.device_get`, and safetensors NumPy serialization.

### Validation results

- Training completed and execution entered final merged-LoRA export.
- `safe_np.load_file` produces NumPy arrays, but `_apply_lora_delta` creates the LoRA delta with `jax.numpy` and augmented assignment can replace a state-dict value with `jaxlib._jax.ArrayImpl`.
- `safetensors.numpy.save_file` requires NumPy-compatible arrays and accesses `.ctypes`; JAX arrays do not expose that NumPy attribute.
- The failure is therefore a repository code compatibility defect, not a missing dependency, TPU problem, or smoke-only length setting.
- The Orbax training checkpoint remains the authoritative successful training artifact even though final merged-model export failed.

### Known risks / TODO

- The documented full baseline will likely encounter the same final export failure unless the saver conversion is fixed or merged export is bypassed.
- Any fix should explicitly transfer updated tensors to host NumPy arrays before `safe_np.save_file` and should include a regression test for JAX LoRA deltas.
- Respect the project constraint against altering protected baseline behavior; implement only after the user authorizes an appropriately scoped branch/fix.

---

## 2026-07-17 - Dependency-only workaround assessment for safetensors export

### Scope

- Assessed whether dependency pinning alone is a sound solution for the JAX-array failure in the NumPy safetensors saver.
- No experiment code changes; this entry only records the assessment.

### Changed files

1. `develop.md`

### Validation

- Rechecked project JAX constraints and the shared saver implementation.
- Consulted the official safetensors NumPy API contract and JAX host-transfer documentation.

### Validation results

- `safetensors.numpy.save_file` explicitly requires a dictionary of `numpy.ndarray` values.
- JAX `jnp.asarray` and JAX `astype` produce JAX arrays, while `jax.device_get` is the supported explicit device-to-host transfer.
- No safetensors version can be relied on to make the NumPy backend accept arbitrary TPU-backed JAX arrays as NumPy arrays.
- Older JAX/NumPy combinations might accidentally change mixed-array dispatch behavior, but relying on that would be fragile and would undermine the validated JAX 0.8.1 reproduction environment.
- A small explicit conversion at the serialization boundary is the correct and version-stable solution.

### Known risks / TODO

- Do not downgrade JAX solely for export; it could invalidate TPU, Flax, Orbax, and Tunix compatibility already established by the smoke run.
- If dependency archaeology is desired for exact historical reproduction, compare the collaborator's complete lockfile or `pip freeze`; absent that evidence, avoid speculative version changes.

---

## 2026-07-17 - Safetensors export fix-scope search

### Scope

- Performed a read-only scope search before modifying the merged-LoRA exporter.
- Compared local call sites, model tests, and the current upstream Tunix implementation.
- No experiment code changes; this entry only records the findings.

### Changed files

1. `develop.md`

### Validation

- Searched all local callers of `save_lora_merged_model_as_safetensors`, `_apply_lora_delta`, and `safe_np.save_file`.
- Reviewed Gemma3, Qwen2, and Qwen3 LoRA merge tests and their shared test base.
- Inspected the current `google/tunix` upstream `tunix/models/safetensors_saver.py`.

### Validation results

- The minimal production fix location is `tunix/models/safetensors_saver.py`, specifically `_apply_lora_delta` around lines 105-117.
- `my_example/model.py` and `tunix/models/gemma3/params.py` only delegate to the shared saver and do not need modification.
- GRPO, trainer, checkpoint, CLI, reward, and launcher files do not need modification.
- The shared saver is also used by Gemma3, Qwen2, and Qwen3, so the conversion fix should be architecture-neutral.
- Existing `test_save_lora_merged_model` coverage in `tunix/tests/lora_params_test_base.py` exercises the save operation; Gemma3-specific coverage is wired through `tests/models/gemma_all/gemma_params_test.py`.
- Current upstream Tunix still performs the same JAX delta into a NumPy state followed by `safe_np.save_file`, so no upstream fix was found to cherry-pick.

### Known risks / TODO

- Keep the patch at the serialization boundary: explicitly transfer only the computed LoRA delta to host NumPy before updating `base_state`.
- Validate both numerical merge correctness and serialized array types; run at least the Gemma3 LoRA merge test before repeating the TPU smoke export.
- Do not touch protected `robust_trainer.py`, CLI structure, reward logic, or baseline launcher behavior.

---

## 2026-07-17 - Fix JAX LoRA delta conversion for safetensors export

### Scope

- Fixed merged-LoRA safetensors export by explicitly transferring the computed JAX delta to host NumPy before updating the NumPy state dictionary.
- Kept the change limited to the shared serialization boundary; training, GRPO, checkpoint, reward, CLI, and launcher logic are unchanged.

### Changed files

1. `tunix/models/safetensors_saver.py`
2. `develop.md`

### Validation

- `python3 -m py_compile tunix/models/safetensors_saver.py`
- `git diff --check`
- Attempted: `python3 -m pytest tests/models/gemma_all/gemma_params_test.py -q`

### Validation results

- Python syntax compilation passed.
- Git whitespace validation passed.
- The local Gemma3 test could not run because the host Python 3.13 environment does not have `pytest` installed (`No module named pytest`).
- The patch now converts `combined_lora` with `np.asarray(jax.device_get(...))` before NumPy in-place addition, preserving `numpy.ndarray` values for `safetensors.numpy.save_file`.

### Known risks / TODO

- Run the existing Gemma3 LoRA merge test in the server's `.venv_jax081` environment if its test dependencies are installed.
- Repeat the one-step TPU smoke export to confirm the merged model writes and reloads successfully with real sharded LoRA parameters.
- The existing Qwix RNG warning remains outside this narrowly scoped serialization fix.

---

## 2026-07-17 - Postprocessing dependency warning diagnosis

### Scope

- Reviewed the successful merged-model export followed by failures in optional result export and plotting helpers.
- No experiment code changes; this entry only records the diagnosis and recovery commands.

### Changed files

1. `develop.md`

### Validation

- Reviewed `my_example/save_results_to_my_result.py` and `my_example/my result/plot_global_eval_rewards_sum.py` imports and CLI arguments.
- Confirmed the reported command exit status and exported model file listing.

### Validation results

- The merged LoRA fix is validated on the TPU worker: `model.safetensors` was successfully written at approximately 1.9 GB with its support files.
- The wrapper exited with status 0 as designed.
- `tensorboard` is required only by the optional metrics-export helper, and Pillow (imported as `PIL`) is required by the optional overlay plot helper.
- Both helper calls are guarded with `|| echo [warn]`, so their failures do not invalidate training, checkpoint restore, or model export.
- Installing `tensorboard` and `Pillow` permits rerunning postprocessing without retraining.

### Known risks / TODO

- Run `pip check` after installing the two helper dependencies because TensorBoard may constrain protobuf-related packages.
- A one-step smoke with skipped evaluation may not contain `global/eval/rewards/sum`; result export can legitimately skip that tag, and plotting may have no eligible series.
- Add these helper packages to a reproducible environment specification later if the paper workflow depends on automatic CSV/plot generation.

---

## 2026-07-17 - Nohup end-to-end baseline smoke preparation

### Scope

- Interpreted the postprocessing output from a checkpoint-reuse/export-only run.
- Prepared a fresh one-step nohup baseline smoke command that includes training-time validation, post-train evaluation, checkpoint restore, merged export, and result postprocessing.
- No experiment code changes; this entry only records the run plan.

### Changed files

1. `develop.md`

### Validation

- Reviewed the reported TensorBoard scalar tags from the export-only run.
- Rechecked smoke parameter interactions with max steps, checkpoint reuse, evaluation cadence, and standalone sampler cache sizing.

### Validation results

- The export-only run reused a step-1 checkpoint and skipped both pre/post evaluation, so the absence of training and evaluation result tags is expected.
- `actor/train/skipped_samples` is DBC-specific and can legitimately be absent from a baseline run.
- A fresh checkpoint plus `--eval-every-n-steps 1` should create training/evaluation metrics during the single training step.
- Retaining post-train evaluation should produce parsable `post-train` accuracy text in stdout.
- Omitting the artificial 64-token override restores the formal 768-step generation/cache relationship and avoids the previous 896-versus-576 cache failure.

### Known risks / TODO

- The end-to-end smoke is materially slower than the export-only check because it performs fresh rollout compilation, one validation rollout, and one post-train generation.
- Confirm completion using the nohup exit-code file, process state, success markers, TensorBoard tags, and exported result files.

---

## 2026-07-17 - GSM8K baseline end-to-end smoke accepted

### Scope

- Reviewed the completed nohup end-to-end baseline smoke evidence and assessed readiness for the first formal GSM8K experiment.
- No experiment code changes; this entry only records acceptance and the transition to the formal baseline run.

### Changed files

1. `develop.md`

### Validation

- Reviewed the nohup exit code, success markers, post-train accuracy, TensorBoard scalar tags, exported result files, and merged-model file listing supplied from the TPU worker.

### Validation results

- Nohup process completed with exit code 0.
- One-step training, training-time validation, post-train evaluation, checkpoint save/restore, and merged safetensors export all completed.
- Post-train single-example result was `num_correct=1/1`, `accuracy=100%`, `partial_accuracy=100%`, and `format_accuracy=0%`; this is a plumbing smoke result, not a paper-quality metric.
- TensorBoard contains actor train/eval metrics plus global train/eval reward and completion metrics.
- CSV, metadata JSON, stdout log, overlay PNG, and an approximately 1.9 GB merged model were generated successfully.
- The environment and pipeline are ready for the documented formal GRPO baseline experiment.

### Known risks / TODO

- The formal baseline uses far more training data and the full evaluation set, so runtime and storage requirements are substantially larger than the smoke.
- Check free disk space and save a package/environment snapshot inside the run directory before launch.
- Run the formal baseline first and inspect its outputs before launching the three DBC variants, avoiding concurrent TPU jobs.

---

## 2026-07-18 - Formal GSM8K baseline completion-check procedure

### Scope

- Prepared a layered acceptance check for the completed formal baseline: process exit, configured/effective steps, errors, pre/post evaluation, checkpoint restore, merged model, TensorBoard metrics, and exported paper artifacts.
- No experiment code changes; this entry only records the verification procedure.

### Changed files

1. `develop.md`

### Validation

- Reused the established timestamped `runs/gsm8k_baseline_full_*` and `logs/gsm8k_baseline_full_*` layout and the launcher's known success markers.

### Validation results

- A valid run should have exit code 0, `max_steps=691`, `Training complete`, pre/post evaluation output, a final actor checkpoint, successful merged-model export, and non-empty TensorBoard/result artifacts.
- Error scanning must distinguish fatal tracebacks from expected warnings and DBC-only missing tags.

### Known risks / TODO

- Exit code 0 alone is insufficient if the wrong run directory is selected or an old completed checkpoint caused training to skip.
- Compare config summary, progress/step metrics, checkpoint step, and wall-time metadata to prove the formal run actually trained.
- Do not start the next DBC experiment until the baseline acceptance evidence is reviewed.

---

## 2026-07-18 - Formal GSM8K baseline accepted and terminology mapped

### Scope

- Reviewed the full formal baseline evidence and accepted the run for the GSM8K experiment series.
- Recorded the terminology mapping: paper name `DTV`, laboratory name `DRPO`, and existing implementation/script name `DBC`.
- No experiment code changes; this entry only records acceptance and naming conventions.

### Changed files

1. `develop.md`

### Validation

- Reviewed configuration/dataset summaries, pre/post evaluation, TensorBoard train/eval series, checkpoint steps and files, merged model readability, result artifacts, and reward CSV endpoints.

### Validation results

- Formal configuration was used: 3072 maximum training examples, 768 batches, 691 train batches, 77 validation batches, 1319 test examples, and 691 effective steps.
- All 691 actor train loss/KL points and all 691 global train reward points were recorded.
- Evaluation reward contains 22 points from step 0 through step 672, matching evaluation every 32 steps.
- Accuracy improved from `623/1319 = 47.232752%` to `638/1319 = 48.369977%`, a gain of 15 correct answers or 1.137225 percentage points.
- Partial accuracy improved from `49.962092%` to `51.250948%`; format accuracy improved from `4.169826%` to `79.681577%`.
- Global eval reward sum increased from `-0.963474` at step 0 to `2.886364` at step 672.
- Checkpoints exist at steps 500 and 691; the final step-691 checkpoint is populated.
- The merged model is approximately 1.9 GB, is readable by safetensors, and contains 340 tensors.
- Stdout, evaluation metadata, reward CSV/metadata, and overlay PNG were generated.
- Baseline is accepted as valid and the first DTV/DRPO variant may proceed.

### Terminology mapping

- Paper/reporting: `DTV`.
- Laboratory discussion: `DRPO`.
- Repository implementation, CLI flags, and launchers: retain `DBC` to avoid unnecessary code changes.

### Known risks / TODO

- The 1.137-point final accuracy gain is a single run and should not yet be presented as a statistically robust effect without the planned variant runs and, if required, multiple seeds.
- Preserve the complete baseline run/log directories and environment snapshot as the comparison reference.
- Keep DBC names in commands and raw artifact metadata, while documenting the DTV/DRPO alias in paper tables and experiment notes.

---

## 2026-07-18 - First DTV/DRPO variant launch preparation

### Scope

- Confirmed the documented GSM8K experiment matrix and prepared the next full run: batch-level self-influence curation.
- Retained the repository's DBC launcher/flag naming while using DTV terminology in run directories.
- No experiment code changes; this entry only records the launch plan.

### Changed files

1. `develop.md`

### Validation

- Rechecked `GSM8K_GRPO_Reproduction_Guide.md` and `my_example/run_dbc_self_inf_batch.sh`.

### Validation results

- The guide defines four runs total: baseline, self-influence batch-level, self-influence GRPO-group-level, and L2 outlier curation.
- Baseline is complete, leaving three DTV/DRPO variants.
- The next launcher is `my_example/run_dbc_self_inf_batch.sh` with `TUNIX_REWARD_MODE=accuracy`.
- Output-path arguments and `TUNIX_MY_RESULT_DIR` can be added without altering the launcher's algorithm defaults.

### Known risks / TODO

- Run variants sequentially because each claims all four TPU devices.
- Confirm free disk space before each run; every successful run exports another approximately 1.9 GB merged model plus checkpoints and logs.
- Apply the same acceptance checks used for baseline before moving to the group-level variant.

---

## 2026-07-18 - Self-influence batch result evaluation procedure

### Scope

- Prepared technical acceptance and baseline-comparison checks for the completed DTV/DRPO self-influence batch run.
- Included checks proving that the self-influence filter actually activated, not merely that training completed.
- No experiment code changes; this entry only records the evaluation procedure.

### Changed files

1. `develop.md`

### Validation

- Reviewed `tunix/rl/self_inf_trainer.py`, `tunix/rl/rl_cluster.py`, the batch launcher, and result-export conventions.

### Validation results

- The self-influence trainer exposes `skipped_samples`, `self_inf_dot_mean`, `self_inf_dot_std`, and `self_inf_kept_fraction` through training metrics.
- A valid variant must match the baseline data/step configuration, finish at step 691, save/restore checkpoints, export a readable model, and produce evaluation artifacts.
- Mechanism activation requires SelfInfTrainer batch scope plus nontrivial filtering metrics; a run with all-zero skipped samples and kept fraction always 1 would not demonstrate DTV curation.
- Outcome quality should compare pre/post accuracy, final evaluation reward, reward trajectory, KL/loss stability, and filtering intensity against the accepted baseline.

### Known risks / TODO

- A single run can rank below baseline due to stochasticity; it is evidence for this seed/run, not a statistically robust conclusion.
- Extreme filtering (kept fraction near zero) can make updates unstable even if a final metric happens to improve.
- Do not launch the group variant until the batch run's technical validity and mechanism activation are both confirmed.

---

## 2026-07-18 - Self-influence batch outcome accepted and group variant prepared

### Scope

- Compared the completed batch-level DTV/DRPO run against the accepted baseline using identical pre-train evaluation and 22-point eval reward series.
- Prepared the next documented comparison: GRPO-group-level self-influence curation.
- No experiment code changes; this entry only records the result and launch transition.

### Changed files

1. `develop.md`

### Validation

- Reviewed baseline and batch-level pre/post accuracy, correct counts, format accuracy, and reward CSV summary statistics supplied from the TPU worker.

### Validation results

- Both runs have the same pre-train result: `623/1319`, `47.232752%`, supporting a direct paired configuration comparison.
- Batch-level DTV reached `711/1319 = 53.904473%`, versus baseline `638/1319 = 48.369977%`.
- Batch-level DTV exceeds baseline by 73 correct answers and 5.534496 percentage points post-train.
- Pre-to-post gain was `+6.671721` points for batch DTV versus `+1.137225` for baseline.
- Final eval reward was `3.451299` versus `2.886364` (+0.564935); mean across 22 eval points was `2.534792` versus `2.423259` (+0.111533).
- Batch DTV format accuracy was `73.161486%`, lower than baseline `79.681577%` by 6.520091 points; this tradeoff must be reported alongside the accuracy gain.
- The batch-level run is accepted as clearly stronger than baseline for this single run.

### Known risks / TODO

- Do not describe a single-run result as statistically significant without repeated seeds or an appropriate paired statistical analysis.
- Preserve mechanism-activation metrics (`skipped_samples`, kept fraction, dot statistics) for the eventual methods table even though outcome metrics are already favorable.
- Run the group-level method next, then the L2-outlier method, using the same baseline comparison protocol.

---

## 2026-07-18 - Group-level self-influence startup-log interpretation

### Scope

- Interpreted the absence of the `scope=group` trainer log during the first minute of the group-level run.
- No experiment code changes; this entry only records the runtime-state explanation and verification method.

### Changed files

1. `develop.md`

### Validation

- Rechecked `my_example/main.py` execution order and `tunix/rl/rl_cluster.py` trainer-selection logging.

### Validation results

- The run is currently in the pre-train evaluation (`3/1319`), before `RLCluster` and `SelfInfTrainer` construction.
- The `scope=group` log is emitted only after the complete pre-train evaluation finishes and the trainer is initialized.
- The outer nohup bash process can show 0% CPU while its Python child performs model evaluation.
- Immediate launch-mode verification should inspect the Python child command line for `--use-dbc-self-inf-group`.

### Known risks / TODO

- Do not terminate or restart solely because the trainer-selection line is absent during pre-train evaluation.
- Once pre-train evaluation completes, verify the explicit `SelfInfTrainer (scope=group, num_generations=4)` log before accepting that training phase configuration.

---

## 2026-07-17 - Export-only smoke metrics interpretation

### Scope

- Interpreted the result export output after installing TensorBoard and Pillow.
- Distinguished checkpoint/model-export validation from an evaluation-metrics smoke run.
- No experiment code changes; this entry only records the interpretation.

### Changed files

1. `develop.md`

### Validation

- Reviewed the reported installed package versions, `pip check`, event file path, stdout path, and result-export messages.
- Rechecked the flags used for the export-only rerun and the metrics tags exported by the helper.

### Validation results

- `tensorboard==2.21.0` and `Pillow==12.3.0` installed successfully, imports pass, and `pip check` reports no broken requirements.
- The export-only rerun reused a checkpoint already at `max_steps=1`, so it performed no new training step.
- Both pre- and post-train evaluation were explicitly skipped, so `no eval metrics found` is expected.
- `global/eval/rewards/sum` is absent because no evaluation ran; `actor/train/skipped_samples` is a DBC-specific signal and need not exist in a baseline run.
- The existing event file proves logging initialization, but this particular run is not suitable for accuracy/reward validation.

### Known risks / TODO

- Run a fresh one-step end-to-end baseline with a new checkpoint root, `eval_every_n_steps=1`, post-train evaluation enabled, and the default 768 generation length.
- Do not reuse a completed checkpoint when validating metrics, or training and its scheduled evaluation will be skipped.
- Evaluate only one test example for smoke purposes; do not interpret its accuracy as a paper result.

---

## 2026-07-18 - GRPO self-influence scope and leave-one-out feasibility analysis

### Scope

- Analyzed the mathematical and implementation differences between batch-level and group-level self-influence DTV in the current GRPO pipeline.
- Assessed the feasibility and experimental risks of adding batch-level and group-level DTV leave-one-out scoring.
- No code changes; this entry records analysis only.

### Changed files

1. `develop.md`

### Validation

- Read the current self-influence score implementation, GRPO sample-repeat/group construction, runtime trainer selection, configuration mapping, and launcher defaults.

### Validation results

- With the current defaults, one actor step contains 4 prompts times 4 generations, producing 16 per-completion gradients arranged as four contiguous prompt groups.
- Batch scope compares each completion gradient with the mean of all 16 completion gradients.
- Group scope compares each completion gradient only with the mean of the four generations belonging to the same prompt.
- Batch and group LOO scores can be computed from a total/group gradient sum minus the current sample gradient, without additional gradient evaluations.
- The core score change is locally small, but integration and scientific validation are medium difficulty because LOO can filter substantially more samples and requires explicit handling of singleton, malformed-group, and all-filtered cases.

### Known risks / TODO

- Preserve the existing batch/group behavior exactly and expose LOO only through new branches; do not modify the CLI argument structure.
- Define whether the LOO normalization uses `N-1`/`G-1` or preserves the original `N`/`G` scale. The zero-threshold mask is unchanged by this denominator choice, but logged scores and nonzero thresholds are not.
- Avoid silently falling back from malformed group LOO to batch LOO in paper experiments; fail clearly or emit an unmistakable configuration warning.
- Add exact synthetic-gradient tests and one-step TPU smoke tests before full LOO runs.

---

## 2026-07-18 - DTV LOO retention-cap and observability requirements

### Scope

- Refined the proposed GRPO DTV LOO design based on the established DPO/PPO protocol.
- No training code changes; this entry records requirements only.

### Changed files

1. `develop.md`

### Validation

- Checked the requested strict leave-one-out normalization and minimum-retention semantics against the current 4-prompts-by-4-generations GRPO batch layout.

### Validation results

- LOO must use the strict `N-1` definition for batch scope and `G-1` for group scope.
- Initial threshold selection keeps samples with nonnegative LOO score.
- A 75% filtering cap requires retaining at least `ceil(0.25 * population_size)` highest-score samples, implementable with vectorized top-k/rank selection and no Python sample loop.
- With current defaults, batch LOO retains at least 4 of 16 completions; group LOO should retain at least 1 of 4 completions in each prompt group to preserve group-level semantics.
- Existing methods and launchers must remain unchanged; LOO is exposed only through new `_loo` branches and independent launch scripts.

### Known risks / TODO

- Specify metric names and normalization explicitly so ordinary-DTV self/cross decomposition is not confused with the strict LOO score scale.
- Preserve aggregate TensorBoard metrics and add structured per-step/per-sample decision records containing score, terms, selection reason, group/generation indices, filtered counts, and optimizer-update status.
- Ensure the retention-cap implementation has deterministic tie handling and does not accidentally retain more or fewer samples at equal cutoff scores.

---

## 2026-07-18 - Add independent batch/group DTV LOO methods

### Scope

- Added strict leave-one-out self-influence curation as two opt-in GRPO methods: batch LOO and prompt-group LOO.
- Preserved all existing methods, CLI arguments, trainers, and launch scripts.
- Added a 25% minimum-retention cap; group LOO applies the cap independently within each prompt group.
- Added aggregate TensorBoard metrics and per-step JSONL selection records.

### Changed files

1. `tunix/rl/self_inf_loo_trainer.py` (new)
2. `tunix/rl/rl_cluster.py`
3. `tunix/rl/grpo/grpo_learner.py`
4. `my_example/run_dbc_self_inf_batch_loo.sh` (new)
5. `my_example/run_dbc_self_inf_group_loo.sh` (new)
6. `tests/rl/self_inf_loo_trainer_test.py` (new)
7. `develop.md`

### Implementation details

- Batch score uses strict `N-1`: `dot(g_i, sum_{j != i}(g_j) / (N - 1))`.
- Group score uses strict `G-1` over the other generations belonging to the same contiguous prompt group.
- Standard DTV self/cross decomposition and strict LOO score are recorded separately to keep their normalizations unambiguous.
- The normal mask keeps finite scores greater than or equal to zero. If fewer than `ceil(0.25 * population)` remain, a vectorized stable top-score mask supplies the minimum retained population.
- Batch LOO applies the cap over the actor batch. Group LOO vmaps the cap independently over prompt groups; with four generations, every prompt retains at least one completion.
- Existing `SelfInfTrainer` remains the default. `SelfInfLooTrainer` is selected only when a new launcher sets `TUNIX_DBC_SELF_INF_LOO=1` for its child process.
- JSONL records contain train step, scope, group/generation indices, raw self/cross values, standard score components, strict LOO scores, threshold/final/cap masks, cap status, filtered counts, and optimizer/effective-update indicators.

### Validation commands and results

- `python3 -m py_compile tunix/rl/self_inf_loo_trainer.py tests/rl/self_inf_loo_trainer_test.py tunix/rl/rl_cluster.py tunix/rl/grpo/grpo_learner.py`: passed.
- `bash -n my_example/run_dbc_self_inf_batch_loo.sh my_example/run_dbc_self_inf_group_loo.sh`: passed.
- `git diff --check`: passed.
- Verified no diff in `my_example/config.py`, `tunix/rl/self_inf_trainer.py`, `run_dbc_self_inf_batch.sh`, or `run_dbc_self_inf_group.sh`.
- Compared launcher argument sets: each LOO launcher matches its corresponding existing launcher, with only the scoped LOO environment and decision-log path added.
- Added formula/cap tests covering strict `N-1`, strict `G-1`, prompt-group isolation, highest-quartile fallback, nonnegative-mask preservation, and invalid group sizes.

### Known risks / TODO

- The local Codex environment does not contain JAX/Flax, so the new JAX unit tests could not be executed locally; run them in `.venv_jax081` on the TPU worker before the smoke test.
- Run one-step batch-LOO and group-LOO TPU smoke tests and verify `SelfInfLooTrainer` startup logs, TensorBoard tags, JSONL decisions, checkpoint save, post-train evaluation, and model export before full experiments.
- The structured log identifies samples by train step plus prompt-group/generation position; it intentionally avoids storing full prompt/completion token sequences to control log size.

---

## 2026-07-19 - Group self-influence result-check and next-run guidance

### Scope

- Prepared server-side checks for the completed `self_inf_group` GSM8K run.
- Confirmed from the reproduction guide that the next original-method experiment is L2 outlier curation with threshold `3.0`.
- No training code changes; this entry records operational guidance only.

### Changed files

1. `develop.md`

### Validation

- Re-read the experiment order in `GSM8K_GRPO_Reproduction_Guide.md`.
- Rechecked `my_example/run_dbc_outlier_l2.sh` defaults and argument forwarding.

### Validation results

- The documented original-method order is baseline, batch self-influence, group self-influence, then L2 outlier curation.
- The L2 launcher already fixes `--curation-threshold 3.0`, disables WandB, uses train micro-batch size 4, and accepts explicit metrics/checkpoint/output paths without changing the paper-comparison parameters.

### Known risks / TODO

- Accept the group run only after confirming exit code 0, the explicit `SelfInfTrainer (scope=group, num_generations=4)` line, complete pre/post evaluation, saved model/checkpoint outputs, and absence of traceback/error markers.
- Compare group post accuracy and reward trajectory against the same baseline and batch runs before drawing conclusions.
- Start L2 with fresh timestamped run/log/checkpoint directories so a completed checkpoint cannot silently skip training.

---

## 2026-07-19 - Accept completed group self-influence GSM8K run

### Scope

- Reviewed the complete server-side status, metrics, checkpoints, results, and model export for the group self-influence run.
- No code changes; this entry records result acceptance and interpretation.

### Changed files

1. `develop.md`

### Validation results

- Run root: `runs/gsm8k_dtv_selfinf_group_full_20260718_121640`.
- Log root: `logs/gsm8k_dtv_selfinf_group_full_20260718_121640`.
- Exit code is 0; training reached all 691 steps, post-train evaluation completed, and no traceback/error marker was found.
- Pre-train result: `623/1319 = 47.232752%`.
- Post-train result: `682/1319 = 51.705838%`; gain is 59 correct answers and 4.473086 percentage points.
- Group DTV is 44 answers and 3.335861 points above baseline post-train accuracy, but 29 answers and 2.198635 points below batch DTV.
- Post-train format accuracy is `66.034875%`, below baseline (`79.681577%`) and batch DTV (`73.161486%`).
- Curation metrics contain 691 points. Mean kept fraction is `0.984171`, mean skipped count is `0.253256` out of 16, and maximum skipped count is 5; group curation was active but mild.
- Eval reward contains 22 points; final reward is `2.780032` and mean reward is `1.997159`.
- Checkpoints 500 and 691 exist; merged `model.safetensors` is approximately 1.9 GB; exported result artifacts are present.

### Known risks / TODO

- The captured log does not contain the informational `SelfInfTrainer (scope=group, num_generations=4)` line. Group identity is supported by the previously recorded group launcher command and the launcher-generated `selfinf-group__...` result label, but the missing runtime line should be noted as an audit limitation.
- Continue with the documented L2 outlier experiment using threshold 3.0 and fresh paths.

---

## 2026-07-19 - Explain missing group-scope log line

### Scope

- Diagnosed why the completed group run did not contain the expected `scope=group` line.
- No code changes; this entry records the logging explanation only.

### Changed files

1. `develop.md`

### Validation results

- The grep expression was correct and would match the expected `SelfInfTrainer (scope=group, num_generations=4)` message if present.
- The message is emitted with `absl.logging.info` inside `tunix/rl/rl_cluster.py`.
- `my_example/main.py` does not raise Abseil verbosity to INFO; the captured run visibly includes warning-level Abseil output but not INFO-level trainer-selection output.
- Therefore the line was suppressed before reaching `nohup.log`; grep did not discard it.

### Known risks / TODO

- For future audit-grade runs, explicitly enable Abseil INFO logging or print the resolved DBC method in the launcher/main configuration summary before training.

---

## 2026-07-19 - L2 outlier run-check commands

### Scope

- Prepared the post-run validation procedure for the completed GSM8K L2 outlier experiment.
- No code changes; this entry records operational guidance only.

### Changed files

1. `develop.md`

### Validation results

- Confirmed `RobustTrainer` filters samples whose per-sample gradient L2 norm exceeds `mean + 3.0 * std`.
- Confirmed the L2-specific TensorBoard mechanism tags are `actor/train/skipped_samples`, `actor/train/grad_norm_mean`, and `actor/train/grad_norm_std`.
- Self-influence dot and kept-fraction tags are not expected for the L2 method.

### Known risks / TODO

- INFO-level `RobustTrainer` selection logs may be absent for the same Abseil verbosity reason observed in the group run; use launcher/result labels plus L2-specific metrics as supporting evidence.
- Compare the completed L2 result against baseline, batch DTV, and group DTV using accuracy, correct count, format accuracy, reward trajectory, and actual filtering frequency.

---

## 2026-07-19 - Accept L2 run and prepare DTV LOO launches

### Scope

- Reviewed the completed L2 outlier run, diagnosed the four-method comparison script syntax error, and prepared sequential batch/group LOO launch guidance.
- No code changes; this entry records result interpretation and operational commands only.

### Changed files

1. `develop.md`

### Validation results

- L2 exit code is 0; all 691 steps, post-train evaluation, checkpoints 500/691, result exports, and merged model completed without traceback.
- L2 post-train result is `733/1319 = 55.572403%`, a gain of 110 correct answers and 8.339651 points over its identical pre-train result.
- L2 filtered 257 samples over 691 x 16 opportunities (`2.324530%`) and activated on 257 steps; L2-specific grad-norm metrics are present and self-influence metrics are absent as expected.
- The comparison failure came from an invalid nested f-string on Python 3.11. The attempted replacement was pasted at the Bash prompt instead of inside a Python heredoc.
- Diffed each `_loo` launcher against its original counterpart: effective training arguments are identical; differences are limited to the LOO environment selector, structured decision-log path, and result label.

### Known risks / TODO

- Execute the JAX LOO unit test on the server before consuming a full TPU run.
- Run batch LOO and group LOO sequentially, never concurrently on the single-task TPU host.
- Use fresh timestamped checkpoint roots for both methods and verify the selection JSONL plus LOO TensorBoard metrics after the first optimizer step.

---

## 2026-07-19 - Verify batch DTV LOO launch

### Scope

- Reviewed the server preflight tests and initial batch-LOO process/log output.
- No code changes; this entry records runtime verification only.

### Changed files

1. `develop.md`

### Validation results

- Server is up to date with `for_GRPO`.
- All eight LOO helper tests passed under Python 3.11/JAX 0.8.1, including strict N-1/G-1 scores and independent group caps.
- No pre-existing Python training task was present before launch.
- The launched command uses `run_dbc_self_inf_batch_loo.sh`; run/log roots and labels contain `gsm8k_dtv_selfinf_batch_loo_full`.
- Configuration matches the original full runs: 3072 examples, 691 steps, train micro-batch size 4, and full pre/post evaluation.
- At the captured 22-second point the process was still loading/preparing for pre-train evaluation, so no optimizer step or selection JSONL was expected yet.

### Known risks / TODO

- After pre-train evaluation completes, require a nonempty `selfinf-batch_loo__...__selection.jsonl` and LOO TensorBoard tags before treating the algorithm selection as runtime-confirmed.
- Do not launch group LOO while this process is alive.

---

## 2026-07-19 - Batch DTV LOO completion-check guidance

### Scope

- Prepared end-to-end validation commands for the completed batch-level DTV LOO GSM8K run.
- No code changes; this entry records operational guidance only.

### Changed files

1. `develop.md`

### Validation coverage

- Process exit, full 691-step lifecycle, pre/post evaluation, errors, checkpoints, model export, and result artifacts.
- LOO TensorBoard metric presence and summary statistics.
- JSONL record count, batch scope, 16-sample shape, strict `raw_cross_sum / 15` score identity, standard self/cross decomposition, finite-score status, threshold versus cap selections, minimum four-sample retention, and optimizer/effective-update counts.
- Five-method comparison against baseline, batch DTV, group DTV, and L2 outlier using a Python-3.11-compatible formatter.

### Known risks / TODO

- Accept the run only if the structured LOO checks pass with no malformed records and all 691 optimizer steps are represented.
- Do not launch group LOO until batch LOO has exit code 0 and no surviving Python training process.

---

## 2026-07-19 - Batch LOO outcome interpretation and group LOO launch guidance

### Scope

- Recorded the completed Batch LOO GSM8K outcome and prepared structured-filter analysis plus Group LOO launch commands.
- No code changes; this entry records result interpretation and operational guidance only.

### Changed files

1. `develop.md`

### Validation results

- Batch LOO post-train result is `646/1319 = 48.9765%`, only 8 answers and 0.6065 points above baseline.
- Its pre-to-post gain is 1.7437 points, substantially below batch DTV (6.6717), group DTV (4.4731), and L2 outlier (8.3397).
- Batch LOO format accuracy is `63.9879%`, the lowest among the five completed methods.
- Current ranking is L2 outlier, batch DTV, group DTV, Batch LOO, baseline.

### Known risks / TODO

- Diagnose Batch LOO using the structured selection records before attributing the weak result to filtering aggressiveness: quantify cap frequency, retained fractions, ordinary-DTV versus LOO decision disagreement, self-term rescue rate, score distribution, and training-stage drift.
- Start Group LOO only after confirming Batch LOO exit code 0 and no active TPU Python process.
- Compare Group LOO against Group DTV as the primary matched comparison, while also retaining the global five/six-method ranking.

---

## 2026-07-19 - Interpret Batch LOO filtering summary

### Scope

- Analyzed all 691 structured Batch LOO selection records to explain the weak final GSM8K result.
- No code changes; this entry records experimental interpretation only.

### Changed files

1. `develop.md`

### Validation results

- Batch LOO filtered `4569/11056 = 41.325977%` of completion gradients and retained `58.674023%` after cap.
- The 25% cap triggered on only 17/691 steps (`2.460203%`) and restored only 25 samples, so the cap is not the cause of the weak result.
- No step had all-negative scores, no nonfinite scores occurred, and filtering showed almost no step correlation (`r=0.0377` post-cap), ruling out progressive filtering collapse.
- Counterfactual ordinary-DTV scores would retain `84.270984%`, while strict LOO thresholding retained `58.447902%`.
- `2855/11056 = 25.823082%` of samples were ordinary-DTV-positive but LOO-negative; there were zero reverse disagreements. The removed positive self term therefore accounts for the entire one-way decision gap.
- `41.552098%` of cross terms were negative, showing substantial disagreement between a completion gradient and the other 15 cross-prompt completion gradients.
- Standard self terms dominate the score scale: median self term is `0.279459`, versus median cross term `0.011871`; means and standard deviations are heavily distorted by rare very large gradient outliers.
- Filtering remains broadly stable across all ten training bins at roughly 37%-45%, so the behavior is structural rather than confined to early or late training.

### Interpretation / TODO

- The strongest supported explanation is cross-prompt gradient heterogeneity: strict batch LOO discards many useful prompt-specific updates once their positive self contribution is removed.
- The cap design worked as intended and did not materially alter the run; changing the 25% floor would not explain or likely repair this result.
- Group LOO is the correct next diagnostic because it replaces the 15 cross-prompt peers with the other three completions from the same prompt.
- When Group LOO completes, compare its filtering/disagreement summary directly with Batch LOO and its accuracy directly with Group DTV.

---

## 2026-07-19 - Clarify GRPO prompt groups versus optimizer batch

### Scope

- Clarified the distinction between a GRPO reward/advantage group and the actor optimizer batch used by the current experiment.
- No code changes; this entry records conceptual interpretation only.

### Changed files

1. `develop.md`

### Validation results

- The current configuration processes four prompts per training micro-batch and generates four completions per prompt, yielding 16 per-completion gradients in one actor update.
- GRPO reward comparison and group-relative advantage computation occur independently within each prompt's four completions.
- Standard GRPO does not simply retain the single best answer; all sampled completions can contribute, with positive or negative group-relative advantages.
- Group-level DTV compares a completion gradient with the four-gradient mean of its own prompt group; batch-level DTV compares it with the mean of all 16 gradients across four prompt groups.

### Known risks / TODO

- Keep the terms `prompt group`, `completion/trajectory`, and `optimizer batch` distinct in experiment documentation and paper descriptions.

---

## 2026-07-19 - Interpret actor/reference backbone-sharing warning

### Scope

- Diagnosed the Abseil warning about colocated actor/reference models not sharing a backbone.
- No code changes; this entry records runtime interpretation only.

### Changed files

1. `develop.md`

### Validation results

- Actor, reference, and rollout roles are intentionally mapped to the same TPU mesh with CPU offload disabled.
- The warning is emitted when Tunix expects a LoRA actor and colocated reference to share a backbone but runtime identity checks find separate backbone objects.
- The consequence stated by the code is an unnecessary model copy and increased HBM usage; it does not change reward, advantage, DTV/LOO scores, or optimizer mathematics.

### Known risks / TODO

- Treat the warning as harmless if training proceeds without `RESOURCE_EXHAUSTED`, OOM, or process termination.
- Do not alter model-sharing behavior mid-comparison because all methods should retain the same memory/runtime configuration.
- Consider backbone-sharing optimization only as a separate engineering change after the reproduction experiments are complete.

---

## 2026-07-20 - Group DTV LOO completion-check guidance

### Scope

- Prepared end-to-end validation and six-method comparison commands for the completed Group DTV LOO GSM8K run.
- No code changes; this entry records operational guidance only.

### Changed files

1. `develop.md`

### Validation coverage

- Exit status, 691-step lifecycle, pre/post evaluation, runtime errors, checkpoints, merged model, and result exports.
- Group LOO structured records: batch shape 16, four contiguous prompt groups, strict `G-1=3` score identity, independent per-group cap, at least one retained completion per prompt, nonfinite scores, and optimizer/effective-update counts.
- TensorBoard LOO metrics and final six-method accuracy/format ranking.

### Known risks / TODO

- Compare Group LOO primarily against Group DTV to isolate self-term removal within the same prompt-group scope.
- Compare Group LOO filtering rate and ordinary-DTV/LOO disagreement against Batch LOO to evaluate the cross-prompt heterogeneity hypothesis.

---

## 2026-07-20 - Six-method gap analysis and GRPO DTV research direction

### Scope

- Analyzed the six completed GSM8K outcomes and developed a prioritized direction for improving DTV-style GRPO curation.
- Reviewed primary GRPO, Dr. GRPO, DAPO, U-statistic/pruning-bias, and gradient-projection literature.
- No code changes; this entry records research analysis only.

### Changed files

1. `develop.md`

### Validation results

- L2 outlier leads batch DTV by 22 answers / 1.6679 points, group DTV by 51 / 3.8666 points, Group LOO by 68 / 5.1554 points, and Batch LOO by 87 / 6.5959 points.
- Group LOO improves over Batch LOO by 19 answers / 1.4405 points, supporting cross-prompt gradient heterogeneity, but remains 17 answers / 1.2889 points below Group DTV, showing that self-term removal/hard trajectory deletion is also harmful within prompt groups.
- Batch LOO's 25% minimum-retention cap is not a useful tuning knob at its current value: it triggered on only 2.46% of steps and changed only 25/11056 decisions.
- Aggregate test accuracy alone cannot establish significance; per-question paired predictions and multiple training seeds are required.

### Recommended direction

- First obtain the missing Group LOO filtering/disagreement summary and analyze the intersection between LOO-negative samples and L2 norm outliers.
- For a minimal ablation, replace the weak 25% floor with explicit maximum-filter budgets (batch keep 12/16, 14/16, or 15/16; group keep 3/4) and tune only on held-out validation data.
- The primary algorithmic direction should preserve GRPO group structure and avoid deleting complete trajectory gradients: aggregate completion gradients into prompt-group gradients, detect harmful direction at group level, then soft-weight or project only the conflicting component.
- A high-potential DTV/L2 synthesis is to act only on gradients that are both strongly anti-aligned and unusually large, rather than treating every negative dot product as harmful.

### Known risks / TODO

- Do not claim guaranteed superiority over L2 or tune repeatedly on the GSM8K test set.
- Hard pruning changes the GRPO gradient estimator and can introduce bias; any selective method needs an explicit bias discussion, correction, or conservative projection/weighting design.
- Preserve all existing six methods and add every new proposal as an isolated branch with its own launcher and diagnostics.

---

## 2026-07-20 - Add reproducible multi-seed runs and configurable LOO keep floor

### Scope

- Added an environment-based experiment seed without changing the CLI argument structure or existing launcher behavior.
- Added an environment override for LOO minimum retention, defaulting to the existing 25% behavior.
- Added a unified single-task seeded launcher supporting the six existing methods and batch/group LOO keep-75 ablations.

### Changed files

1. `my_example/seeding.py` (new)
2. `my_example/data.py`
3. `my_example/train.py`
4. `my_example/main.py`
5. `tunix/rl/rl_cluster.py`
6. `my_example/run_seeded_full.sh` (new)
7. `tests/my_example/seeding_test.py` (new)
8. `develop.md`

### Implementation details

- `TUNIX_EXPERIMENT_SEED` is optional. When absent, dataset shuffle remains 42 and rollout sampling retains its implicit PRNG key 0.
- Explicit seed 0 uses dataset shuffle 42 and rollout PRNG key 0, matching the random values used by all completed legacy runs; those runs are recorded as the common paired seed 0.
- Explicit seed `s` uses dataset shuffle `42+s` and rollout PRNG key `s`. The config summary prints the resolved seed mapping.
- `TUNIX_DBC_SELF_INF_MIN_KEEP_FRACTION` defaults to 0.25 and is read only by the opt-in LOO trainer branch.
- `run_seeded_full.sh METHOD SEED` creates fresh seed-labelled run/log/checkpoint/model paths, refuses to start alongside an active `my_example` Python task, and supports `batch_loo_keep75` / `group_loo_keep75` without modifying the original LOO launchers.

### Validation commands and results

- `python3 -m unittest tests/my_example/seeding_test.py`: four tests passed.
- Python compilation passed for seeding, data, train, main, cluster, and test modules.
- `bash -n my_example/run_seeded_full.sh`: passed.
- `git diff --check`: passed.
- Confirmed no diffs in any of the six existing method launchers.
- Unified launcher usage/argument validation returns the expected usage text and exit code 2.

### Known risks / TODO

- Run seed tests and a one-step TPU seeded smoke test after pulling this commit to the server.
- Use identical seed sets across methods. Treat the completed legacy run as paired seed 0 (`dataset=42`, `rollout=0`) and use seeds 5 and 21 (`dataset=47/63`, `rollout=5/21`) for the preliminary three-seed comparison; use five seeds for final paper claims if compute permits.
- Never launch more than one seeded method concurrently on the current TPU host.

---

## 2026-07-20 - Fix direct execution of seeding test

### Scope

- Fixed the new seed unit test's import path when invoked directly as `python tests/my_example/seeding_test.py` on the TPU server.
- Recorded the selected preliminary paired seed set: completed legacy seed 0 plus new experiment seeds 5 and 21.

### Changed files

1. `tests/my_example/seeding_test.py`
2. `develop.md`

### Validation commands and results

- `python3 tests/my_example/seeding_test.py`: four tests passed.
- `python3 -m unittest tests/my_example/seeding_test.py`: four tests passed.
- `bash -n my_example/run_seeded_full.sh`: passed.
- `git diff --check`: passed.

### Known risks / TODO

- The existing completed runs used dataset shuffle seed 42 and implicit rollout seed 0; they should not be described as a single global seed 42.
- Run all compared methods with the same paired seed set. Do not compare a method on seed 5 with another method only on seed 21.

---

## 2026-07-21 - Second TPU worker GRPO environment bootstrap guidance

### Scope

- Reconstructed the validated `.venv_jax081` installation procedure for a second, equivalent single-host four-device TPU worker.
- Included the runtime dependencies discovered during the first worker bring-up: `importlib_resources`, GCS filesystem support, SentencePiece legacy API compatibility, TensorBoard, and Pillow.
- No training code or launcher changes; this entry records operational guidance only（无代码改动）.

### Changed files

1. `develop.md`

### Validation basis

- Reviewed `ENV_SETUP.md`, `pyproject.toml`, `GSM8K_GRPO_Reproduction_Guide.md`, and the prior first-worker environment/debug records.
- Target package stack: Python 3.11, `jax==0.8.1`, `jaxlib==0.8.1`, `libtpu==0.0.30`, `sentencepiece==0.2.0`, matching `gcsfs`/`fsspec`, `tensorboard==2.21.0`, and `Pillow==12.3.0`.
- Required preflight checks cover editable Tunix imports, `pip check`, TPU backend with four local devices, GCS tokenizer access, gated Gemma access, and LOO unit tests.

### Known risks / TODO

- The second server must use a Hugging Face token belonging to an account that has accepted the Gemma gated-model terms; never commit `my_example/.env`.
- Do not start two jobs on the same TPU worker. Use distinct seed-labelled run, log, checkpoint, and model directories.
- If the second worker reports a different TPU topology, stop before training rather than forcing the existing `--mesh-counts 4,1` configuration.

---

## 2026-07-21 - Second worker Flax/JAX compatibility diagnosis

### Scope

- Diagnosed `ImportError: cannot import name 'Effect' from jax.extend.core` while importing Tunix on the new worker.
- No training code or launcher changes; this entry records dependency repair guidance only（无代码改动）.

### Changed files

1. `develop.md`

### Validation basis and result

- The repository fixes TPU JAX at 0.8.1 but declares only `flax>=0.11.1`, so a fresh resolver can install a much newer Flax release.
- Official Flax 0.12.7 metadata requires `jax>=0.10.0`, which is incompatible with this experiment's fixed JAX 0.8.1 environment.
- Official Flax 0.11.1 metadata requires `jax>=0.6.0`; pinning `flax==0.11.1` is the minimal compatible repair while retaining JAX/JAXLIB 0.8.1 and libtpu 0.0.30.

### Known risks / TODO

- Install the Flax and JAX pins in one resolver command so pip cannot silently upgrade JAX.
- Run `pip check`, Tunix/NNX imports, the bounded four-device TPU probe, and both seed/LOO tests before starting a full run.
- If `pip check` reports another package requiring JAX newer than 0.8.1, resolve that package explicitly rather than upgrading JAX.

---

## 2026-07-21 - Correct Flax pin for Qwix LoRA on second worker

### Scope

- Diagnosed the Batch LOO Keep-75 startup failure after the provisional Flax 0.11.1 downgrade.
- Corrected the environment target to the first worker's validated `flax==0.12.5` with JAX/JAXLIB 0.8.1.
- No training code or launcher changes; this entry records dependency repair guidance only（无代码改动）.

### Changed files

1. `develop.md`

### Validation basis and result

- The run resolved method, seed, dataset seed, rollout seed, and 0.75 keep floor correctly, then failed before evaluation/training inside Qwix LoRA parameter creation.
- Fatal error: Qwix calls `get_raw_value()` through the NNX variable API, but Flax 0.11.1 falls through to the wrapped JAX array and raises `AttributeError`.
- The first worker record shows successful Tunix/Qwix training with Flax 0.12.5 and JAX 0.8.1.
- Official Flax 0.12.5 metadata requires `jax>=0.8.1` and pins `optax==0.2.6`; unlike Flax 0.12.7, it does not require JAX 0.10.

### Known risks / TODO

- Pin `flax==0.12.5` and `jax[tpu]==0.8.1` together, then verify `jax`, `jaxlib`, `libtpu`, Flax, Optax, Qwix, and `pip check`.
- Use fresh run/log/checkpoint paths for the retry; retain the failed run as provenance but do not reuse its directory.
- Perform a one-step LOO smoke before committing to the full pre-evaluation/training run on the new worker.

---

## 2026-07-21 - GRPO DTV/LOO score-loss and Keep-75 analysis

### Scope

- Audited the current GRPO DTV, strict LOO, GRPO objective, advantage estimator, and L2 outlier implementations after the seed-0 Keep-75 results completed.
- Compared the GRPO implementation with the separate DTV-PPO project's explicit `score_loss=policy|total` design.
- No training code or launcher changes; this entry records algorithm analysis only（无代码改动）.

### Changed files

1. `develop.md`

### Results and code findings

- Batch LOO Keep-75 reached 632/1319 (47.9151%): 6 fewer than baseline, 79 fewer than original Batch DTV, and 101 fewer than L2.
- Group LOO Keep-75 reached 680/1319 (51.5542%): 42 above baseline, 2 below original Group DTV, and 53 below L2. It improved 15 answers over default Group LOO but essentially converged to original Group DTV rather than surpassing it.
- Both original DTV and LOO differentiate the actor trainer's registered `grpo_loss_fn` per completion. The score gradient is not separately configurable.
- The registered function is named a policy loss, but its differentiable objective is clipped GRPO policy surrogate plus `beta * KL`; the experiment uses `beta=0.08`. Thus the score is based on the total actor objective, not a KL-free policy-surrogate-only gradient.
- With `num_iterations=1`, the per-completion score is approximately driven by `-advantage * mean(log probability)` plus the KL gradient; clipping is usually not the principal first-iteration distinction.
- L2 and DTV use the same total-objective per-completion gradients, but L2 removes only extreme norm outliers (about 2.7%-2.9% in the recorded counterfactual analysis), whereas LOO sign filtering targets about 30.6% group / 41.6% batch before caps.
- Batch size at the trainer is 16 completions: four prompts times four generations. Batch Keep-75 can delete 4/16. Group Keep-75 can delete one of four within every prompt group, making 75% the highest nontrivial per-group hard-retention level; 100% becomes no filtering.
- GRPO intentionally creates centered positive and negative advantages within each prompt group. Pairwise/LOO anti-alignment can therefore represent useful contrastive structure rather than harmful contamination, especially with only three leave-one-out peers.

### Recommended research order

- Highest-priority ablation: decouple the DTV scoring loss from the update loss, compute DTV/LOO scores using the KL-free clipped GRPO policy surrogate, but apply the selected mask to the unchanged full GRPO update. This most closely transfers the successful PPO policy-loss lesson while preserving the DTV idea.
- Analyze policy-only versus KL-only gradient dot products and mask disagreement before another full run; verify whether KL cross terms dominate or flip selection decisions as training progresses.
- Do not continue treating the minimum keep floor as the primary solution. Batch 15/16 is a possible conservative diagnostic, but Group LOO has no nontrivial level between 3/4 and 4/4 without filtering only selected groups/steps.
- A later pure-direction alternative is to treat the full four-completion prompt gradient as the atomic GRPO unit and compare prompt-group gradients across the batch; this preserves within-prompt relative learning without introducing an L2 norm criterion.

### Known risks / TODO

- Seed-0 differences alone are not a paper-level significance result, but the large and mechanistically consistent LOO gaps justify changing the ablation direction before spending compute on all LOO seeds.
- Current LOO JSONL records scores and masks but not rewards, advantages, completion lengths, correctness, or KL/policy gradient decomposition, so they cannot identify the semantic class of removed completions without additional instrumentation.
- Any future score-loss-only branch must leave baseline, original DTV, L2, and existing LOO update objectives untouched and must use independent launchers/records.

---

## 2026-07-21 - GRPO versus PPO policy-score / total-update analysis

### Scope

- Compared the exact policy and total objectives in the current Tunix GRPO implementation with the separate DTV-PPO implementation.
- Assessed whether a future Batch/Group strict-LOO policy-score branch would remain faithful to the DTV principle and preserve existing methods.
- No code or launcher changes; this entry records design analysis only（无代码改动）.

### Changed files

1. `develop.md`

### Findings

- GRPO pure policy objective is a clipped likelihood-ratio surrogate weighted by prompt-group-relative advantages. Its full actor update adds `beta * KL(reference)` and has no learned value-function loss in this implementation.
- The current GRPO DTV/LOO score and update both use the full objective (`policy + beta*KL`), because the trainer differentiates one registered loss and reuses those gradients for masking and optimization.
- The DTV-PPO project's pure policy score uses the clipped PPO surrogate only. Its total objective adds entropy regularization and value regression; its code explicitly supports `score_loss=policy|total`.
- PPO advantages come from return/value estimation and are not structurally centered inside each small action group. GRPO advantages are centered and standardized among four completions from the same prompt, making within-group opposing policy gradients intentional rather than necessarily harmful.
- A policy-score/full-update GRPO branch remains within the DTV family: DTV attribution measures alignment with the task-improvement objective, while the unchanged full update retains the KL trust-region constraint. It should be described as an objective-decoupled or policy-attribution DTV variant, not as mathematically identical to the original total-gradient DTV.

### Proposed isolated experiment contract (not implemented)

- Add two opt-in methods only: strict Batch LOO policy-score and strict Group LOO policy-score.
- Score gradients: KL-free clipped GRPO policy surrogate.
- Selection: the existing strict `N-1` / `G-1` dot-product rule and the same configurable minimum-keep floor/cap behavior.
- Update gradients: unchanged full GRPO objective (`policy + beta*KL`) averaged over selected completions.
- Preserve all existing baseline, L2, original DTV, total-loss LOO, CLI behavior, launchers, and result formats.
- Add independent launchers/names and log both score-gradient and update-gradient diagnostics so the experiment is auditable.

### Known risks / TODO

- Do not implement policy-only scoring by simply setting `beta=0` on the existing loss, because that would also silently change the optimizer update objective.
- The new branch requires distinct score and update gradients (or an equivalent correct decomposition), so it may increase compute/memory versus the existing one-gradient-set trainer.
- Policy-only scoring removes KL contamination but does not by itself solve intentional GRPO positive/negative-advantage conflict; Batch and Group variants must therefore both be evaluated and mask behavior analyzed before full multi-seed runs.

---

## 2026-07-21 - Static-shape masking confirmation for GRPO DTV

### Scope

- Compared current GRPO DTV/LOO masking with the DTV-PPO policy-mask update path for JAX/TPU shape stability.
- No code or launcher changes; this entry records implementation analysis only（无代码改动）.

### Changed files

1. `develop.md`

### Findings

- Current GRPO original DTV, strict LOO, and L2 curation preserve the full completion batch and all per-sample gradient tensor shapes.
- They compute every per-sample forward/backward gradient first, create a fixed-length Boolean mask, broadcast-multiply the gradient leaves by that mask, sum, and divide by the number kept. No Boolean indexing or variable-size tensor is passed to the optimizer.
- For the standard full run, the trainer-side completion axis stays 16 (`4 prompts x 4 generations`); Group DTV only reshapes this statically to `[4, 4, ...]` for scoring and flattens it back.
- This is the same TPU-friendly principle as the DTV-PPO `policy_mask` path. It is not identical to the older PPO `DTVBatchFilter.filter_batch` path, which physically Boolean-indexes the batch and can change the leading dimension.
- GRPO masking currently removes all total-objective gradient contribution (policy and KL) for a dropped completion. It does not save per-sample forward/backward compute, because selection occurs after all gradients are materialized.

### Future policy-score branch constraint (not implemented)

- Preserve fixed shapes for both policy-score gradients and full-update gradients.
- Compute a fixed `[16]` Batch mask or `[4,4]` Group mask from policy-only gradients, then broadcast that mask over unchanged full (`policy + KL`) gradient leaves before reduction.
- Do not gather/compact selected samples and do not use data-dependent Python branching inside the jitted training step.

---

## 2026-07-21 - Add isolated Batch/Group Policy-LOO GRPO methods

### Scope

- Added opt-in strict Batch and Group Policy-LOO methods.
- Policy-only (`beta=0` score view) GRPO gradients are used only for DTV/LOO attribution; the unchanged full GRPO gradients (`policy + configured beta*KL`) are masked and passed to the optimizer.
- Reused the existing strict `N-1` / `G-1` score, per-group cap, static-shape mask, diagnostics, JSONL export, TensorBoard metric, and postprocessing implementation.
- Preserved baseline, L2, original DTV, and total-loss LOO commands and behavior.

### Changed files

1. `tunix/rl/self_inf_loo_trainer.py`
2. `tunix/rl/self_inf_loo_policy_trainer.py` (new)
3. `tunix/rl/rl_cluster.py`
4. `tunix/rl/grpo/grpo_learner.py`
5. `my_example/run_dbc_self_inf_batch_loo_policy.sh` (new)
6. `my_example/run_dbc_self_inf_group_loo_policy.sh` (new)
7. `my_example/run_seeded_full.sh`
8. `tests/rl/self_inf_loo_policy_trainer_test.py` (new)
9. `develop.md`

### Implementation details

- `PolicySelfInfLooTrainer` is selected only when both `TUNIX_DBC_SELF_INF_LOO=1` and `TUNIX_DBC_SELF_INF_LOO_POLICY=1` are set by the new launchers.
- `GRPOLearner` detects only the new trainer's policy-score setter and supplies a copy of the existing GRPO config with `beta=0.0`; the regular update loss closure retains the original configured beta.
- Existing LOO uses no score-loss override, so `score_grads is per_sample_grads` and retains its one-gradient-set total-loss path.
- New Policy-LOO computes fixed-shape policy score gradients and fixed-shape total update gradients. The mask is derived from policy gradients and broadcast over total gradient leaves before the existing masked mean.
- Default minimum keep remains 0.25. The existing `TUNIX_DBC_SELF_INF_MIN_KEEP_FRACTION` override is reused; seeded aliases for 0.75 are available without changing the method implementation.
- Policy JSONL records contain the same arrays/scalars as existing LOO plus `score_objective="policy"`. Existing total-loss LOO JSONL schema is unchanged.
- New Policy-LOO launchers own their environment selection, labels, stdout logs, and JSONL paths; existing Batch/Group LOO launchers are unchanged.

### New methods and launchers

- `batch_loo_policy` -> `my_example/run_dbc_self_inf_batch_loo_policy.sh`
- `group_loo_policy` -> `my_example/run_dbc_self_inf_group_loo_policy.sh`
- Optional later aliases: `batch_loo_policy_keep75`, `group_loo_policy_keep75`

### Validation commands and results

- Python compilation passed for both LOO trainers, RL cluster routing, GRPO learner wiring, and the new policy trainer test.
- `bash -n` passed for original LOO launchers, new policy launchers, and `run_seeded_full.sh`.
- New launchers are executable.
- `git diff --check`: passed.
- Confirmed no diffs in `tunix/rl/robust_trainer.py` or any existing baseline/L2/original DTV/total-loss LOO launcher.
- `tests/my_example/seeding_test.py`: four tests passed locally.
- New policy trainer test contains four checks, including an actual tiny NNX train step proving that a policy-derived mask is applied to a distinct set of total update gradients.
- Local JAX/absl tests could not run because the local interpreter lacks `absl`; run existing and new LOO tests in `.venv_jax081` on the TPU worker.

### Known risks / TODO

- Policy-LOO performs a second per-sample gradient pass, so compilation time, step time, and peak HBM can exceed existing total-loss LOO. Validate with a one-step smoke before a full run.
- The score/update split removes KL from attribution but cannot eliminate intentional conflict between positive- and negative-advantage GRPO completions.
- On the TPU worker, verify class selection (`PolicySelfInfLooTrainer`), default min keep 0.25, JSONL `score_objective=policy`, 16-sample static masks, successful optimizer/checkpoint/model export, and unchanged original LOO smoke behavior.

---

## 2026-07-22 - Fix Policy-LOO score-loss input adaptation

### Scope

- Diagnosed the new Policy-LOO TPU unit-test failure before launching a smoke/full experiment.
- Fixed score-only loss invocation so dictionary model inputs are unpacked identically to the existing total/update loss path.
- Removed deprecated NNX `.value` access from the tiny policy/update separation test.
- No change to baseline, L2, original DTV, total-loss LOO, CLI structure, strict LOO math, cap behavior, or total update objective.

### Changed files

1. `tunix/rl/self_inf_loo_trainer.py`
2. `tests/rl/self_inf_loo_policy_trainer_test.py`
3. `develop.md`

### Root cause

- The existing total loss is called through `per_sample_loss_fn`, which expands dictionary inputs as keyword arguments.
- The initial policy-score hook passed the entire dictionary positionally into the configured score loss. The synthetic test therefore reported missing `total`; a real GRPO example would likewise receive a dictionary instead of the expected `train_example`.
- The failure occurred before optimizer update and invalidates no experiment result because no Policy-LOO smoke/full run had started.

### Validation

- Server before fix: seed tests 4/4 passed, existing strict LOO tests 8/8 passed, Policy-LOO tests 3/4 passed; the fourth failed at score-loss argument binding.
- Local Python compilation, shell syntax, protected-file diff audit, and `git diff --check` are required after the patch.
- Rerun all four Policy-LOO tests on the TPU worker; only after 4/4 pass should the one-step Batch Policy-LOO smoke begin.

### Known risks / TODO

- The TPU smoke remains necessary to validate dual per-sample gradient compilation, HBM, class routing, JSONL records, checkpointing, and model export.

---

## 2026-07-22 - Batch Policy-LOO one-step smoke interpretation

### Scope

- Reviewed the completed Batch Policy-LOO seed-0 smoke output after the score-loss input fix.
- No code or launcher changes; this entry records validation interpretation only（无代码改动）.

### Changed files

1. `develop.md`

### Validation results

- The unified launcher selected `batch_loo_policy`, seed 0, dataset seed 42, rollout seed 0, and the new independent policy launcher.
- Smoke overrides intentionally resolved to `max_train_examples=8`, one train split batch, `max_steps=1`, and both pre/post evaluation disabled.
- One optimizer step completed in 170.72 seconds, training completed, the merged model exported successfully, and the wrapper exited with code 0.
- Run, log, checkpoint/model, stdout label, and result paths use a fresh `dtv_selfinf_batch_loo_policy` timestamp; there is no evidence of an old Batch LOO checkpoint or result being restored.
- The missing stdout eval summary is expected because `--skip-eval-before --skip-eval-after` was used. Any one-point TensorBoard eval reward generated internally is not a post-train GSM8K accuracy result and must not be used for method comparison.

### Known risks / TODO

- Inspect the smoke selection JSONL before the full run: require `scope=batch`, `score_objective=policy`, `min_keep_fraction=0.25`, 16 scores/mask entries, finite scores, and an applied/effective optimizer update.
- The first dual-gradient step includes JIT compilation and is slower than existing one-gradient methods; measure steady-state full-run steps before deciding whether implementation optimization is necessary.
- The smoke model is a disposable one-step artifact, not an experimental result. Use the no-override seeded launcher for the full 691-step run with pre/post evaluation.

---

## 2026-07-22 - L2 outlier versus strict DTV-LOO mechanism audit

### Scope

- Audited the mathematical and code-level differences between L2 outlier curation and strict Batch/Group DTV-LOO after the professor meeting.
- Distinguished counterfactual mask overlap on identical LOO-run gradients from retrospective comparison with the separately trained L2 run.
- Developed a prioritized future direction without modifying code or launchers（无代码改动）.

### Changed files

1. `develop.md`

### Mathematical findings

- L2 filters by magnitude only: `||g_i|| > mean(||g||) + 3*std(||g||)`. It removes both aligned and anti-aligned extreme gradients and ignores direction.
- Strict LOO filters by sign only: `g_i^T mean(g_-i) < 0`. Removing the self term means the score contains no direct norm-outlier test; norm scales the dot-product magnitude but does not determine its sign.
- Original DTV decomposes as `(self + cross)/N`; it filters only when `cross < -self`. Strict LOO filters whenever `cross < 0`. Thus LOO catches reverse extremes that self-protection would rescue, but also catches every mild negative conflict.
- A principled DTV continuum is `cross < -alpha*self`, `alpha in [0,1]`: alpha 0 is strict LOO, alpha 1 matches the original DTV negative-score condition, and intermediate alpha values target strong anti-alignment without adopting an L2 outlier rule.

### Code-level protection audit

- Both implementations compute fixed-shape per-completion gradients, construct a fixed mask, multiply and average selected total gradients, and always call `optimizer.update`; both share the same downstream Optax clipping/AdamW configuration.
- L2 has no explicit minimum-keep cap, top-k rescue, finite-score guard, per-group protection, or skip-update branch. Its practical protection is the conservative three-standard-deviation cutoff; for finite values at least one observation must be at or below the mean/cutoff.
- LOO explicitly excludes nonfinite scores, defaults to a 25% minimum keep, uses deterministic top-k rescue when the threshold retains too few, and applies the cap independently per prompt for Group LOO.
- Both renormalize by the number retained, rather than dividing zero-masked gradients by the original batch size. Consequently aggressive LOO selection changes both direction and the relative influence of survivors.

### Existing identical-gradient counterfactual evidence

- Batch LOO: 4594/11056 LOO-negative versus 316/11056 counterfactual L2 outliers, with only 134 samples in both. The negative-set precision for L2 is 2.92%, L2 recall is 42.41%, and Jaccard overlap is about 2.81%.
- Group LOO: 3385/11056 LOO-negative versus 303/11056 counterfactual L2 outliers, with 151 in both. Precision is 4.46%, L2 recall is 49.83%, and Jaccard overlap is about 4.27%.
- These low overlaps establish that strict LOO and L2 do not select approximately the same samples even when evaluated on identical gradients.
- They do not identify the exact samples removed by the independently trained L2 trajectory after step 1: the model, rollout, reward, and gradient streams diverge after different first updates, and the completed L2 run logged only aggregate norm/skipped statistics, not per-sample identities.

### Prioritized research direction

1. Finish the isolated policy-score LOO seed-0 experiment and measure whether removing KL from attribution changes mask rate and accuracy.
2. Offline-sweep `alpha` in `cross < -alpha*self` using existing JSONL `raw_cross_sum` and `raw_self`, reporting filter rate, cap activation, overlap with counterfactual L2, score margins, and training-stage stability. Choose on train/validation behavior, not GSM8K test accuracy.
3. If policy-only LOO remains broad, test an isolated strong-conflict Policy-LOO branch using the alpha margin while preserving the full policy+KL update and all existing methods.
4. Add shadow diagnostics that compute L2 and DTV decisions on the same live gradients without changing the chosen update; record prompt/sample identity, reward, advantage sign/magnitude, correctness, format, completion length, KL, norm, self/cross terms, and both masks.
5. Evaluate three paired seeds first and expand the key baseline/L2/best-DTV comparison to five seeds for paper claims.

### Known risks / TODO

- Matching L2's filter rate alone does not make the selected samples equivalent; report overlap and semantic/outcome categories.
- Hard completion deletion can disturb GRPO's intentional within-prompt positive/negative-advantage contrast. Group-level results must separately report whether a removed completion had positive, negative, or zero advantage.
- Do not claim exact actual-run L2/LOO sample overlap from current historical logs. Only the counterfactual L2 mask reconstructed on LOO gradients is exact for identical samples.

---

## 2026-07-22 - Correct DTV objective framing and inspect Batch LOO/L2 sample CSV

### Scope

- Corrected the interpretation of DTV as step-local gradient-direction curation: samples whose gradients oppose the intended aggregate update are masked before optimization to reduce drag on that update.
- Verified the exact minimum-retention implementation and analyzed the supplied 11,056-row Batch LOO versus counterfactual-L2 sample CSV.
- No training code, method, launcher, or analysis artifact was changed（无代码改动）.

### Changed files

1. `develop.md`

### Verification commands and results

- Inspected `_stable_top_k_mask`, `_capped_mask`, Batch/Group routing, masked gradient aggregation, and optimizer update in `tunix/rl/self_inf_loo_trainer.py`.
- Confirmed scores are sorted descending (`argsort(-safe_scores)`); when the nonnegative set is below the minimum, the final mask keeps the highest finite scores. Negative samples are therefore rescued from closest-to-zero downward, never from the most negative upward.
- Parsed the supplied CSV: 691 steps and 11,056 samples; 316 counterfactual L2 drops, 4,594 LOO-negative samples, and 4,569 final LOO drops.
- The 25% Batch cap rescued only 25 samples across 17 steps. Rescued scores ranged from about -0.438 to -0.0000394, with median about -0.00860.
- Exact categories were 134 both-drop, 182 L2-only, 4,435 LOO-only, and 6,305 kept-by-both.
- L2-only samples had median norm 23.82 and median positive LOO score 1.34; both-drop samples had median norm 19.47 and median LOO score -1.08; LOO-only samples had median norm 2.08 and median score -0.111; kept-by-both samples had median norm 1.94 and median score 0.135.

### Interpretation

- L2 magnitude filtering and DTV directional filtering solve different step-local problems. L2 removes extreme leverage regardless of whether it assists or opposes the aggregate direction; strict LOO removes directional opposition regardless of magnitude.
- The supplied data show L2 removes 182 extreme but directionally positive samples and misses 4,435 directionally negative non-outliers. Thus overlap alone is not a quality target; the important question is which rule better predicts the subsequent useful optimizer update.
- Because the 25% cap almost never activates in Batch LOO, it cannot explain the weak default result and changing the cap primarily changes behavior on steps with fewer than the requested retained count.

### Known risks / TODO

- Gradient dot products are measured in raw gradient space, whereas AdamW applies moment-based coordinate-wise preconditioning and global clipping. Raw alignment is a proxy for, not exactly equal to, contribution along the realized parameter update.
- The supplied CSV contains gradient and mask fields but not prompt/completion text, reward, advantage, KL, or correctness, so it supports exact numerical overlap analysis but not semantic sample-quality attribution.
- Evaluate total-loss versus policy-loss scoring according to which gradient best approximates the intended GRPO update direction; do not reframe DTV as an outlier detector.

---

## 2026-07-22 - Policy-component masking and GRPO trajectory-unit analysis

### Scope

- Analyzed whether PPO-style policy-score plus policy-component-only masking preserves the DTV idea and whether GSM8K GRPO needs rollout-to-trajectory segmentation.
- Inspected the active GRPO loss construction, completion masks, policy-score configuration, and current Policy-LOO gradient application.
- No training code, method, or launcher was changed（无代码改动）.

### Changed files

1. `develop.md`

### Verification results

- `grpo_loss_fn` builds a per-token clipped policy surrogate and, when beta is nonzero, adds `beta * KL`; the configured default beta is 0.08. There is no critic or value loss in this GRPO actor objective.
- The policy-score branch constructs the same GRPO loss with beta set to zero, so score gradients are policy-only.
- Current Policy-LOO uses policy-only gradients to compute the selection score but applies the resulting sample mask to complete per-sample total gradients. It is policy-score plus full-sample mask, not policy-component-only masking.
- Each GSM8K GRPO sample is one generated completion from a prompt until EOS or the generation limit. Its token losses are aggregated using the completion mask, and DTV masking removes the entire completion gradient while preserving static tensor shapes.
- A train micro-batch contains multiple prompt groups and multiple complete generations, but not a continuing environment rollout containing several independently terminated episodes. No additional stop-based trajectory splitting is required for the current GSM8K experiment.

### Interpretation

- Policy-score plus policy-component-only masking remains a direction-aware DTV variant if the target direction is explicitly defined as policy improvement: harmful policy contributions are removed while value/regularization components retain their own training signal. It is component-selective DTV rather than full-gradient DTV and must be named and reported separately.
- This distinction is important in PPO because the value objective is essential and semantically different from the policy objective. In current GRPO there is no value loss; the only non-policy component to preserve would be KL regularization, so the motivation is weaker but still testable.
- For GRPO policy-only masking, the intended aggregation must be specified carefully: average selected policy gradients over selected samples while averaging KL gradients over all samples, rather than accidentally changing either component's scale through a shared denominator.

### Known risks / TODO

- A filtered completion can still move actor parameters through its retained KL gradient under policy-component-only masking; claims must therefore concern harmful policy contribution, not complete sample removal.
- Multi-turn, tool-using, or environment-interacting GRPO would require revisiting trajectory boundaries and credit assignment, but that concern does not apply to the present single-completion GSM8K setup.
- If implemented later, policy-component-only masking must be an isolated new method; current Policy-LOO and all existing full-mask methods must remain unchanged.

---

## 2026-07-22 - Batch Policy-LOO seed-0 full result and Group run decision

### Scope

- Reviewed the completed Batch Policy-LOO seed-0 full-run result and verified the effective minimum-retention setting selected by the seeded launcher.
- Compared the result with the existing seed-matched baseline, total-loss Batch LOO, original Batch DTV, Group LOO, and L2 results.
- No training code, method, or launcher was changed（无代码改动）.

### Changed files

1. `develop.md`

### Verification results

- Command `run_seeded_full.sh batch_loo_policy 0` selects the independent Batch Policy-LOO launcher and does not match the `_keep75` suffix branch.
- The seeded wrapper explicitly unsets `TUNIX_DBC_SELF_INF_MIN_KEEP_FRACTION` for this method; `rl_cluster.py` therefore supplies the method default of 0.25.
- Post-train Batch Policy-LOO seed-0 result: 708/1319 exact, 53.6770% accuracy, 56.7854% partial accuracy, and 71.4936% format accuracy.
- Relative to total-loss Batch LOO, Policy-LOO gains 62 correct answers and 4.7005 percentage points exact accuracy.
- Relative to baseline, it gains 70 correct answers and 5.3071 points; it is 3 answers and 0.2274 points below original Batch DTV, and 25 answers and 1.8954 points below L2.

### Interpretation / next action

- The large controlled gain from changing score objective while retaining full masking and the same 25% cap is evidence that total-loss attribution was a major source of poor Batch LOO selection.
- Run Group Policy-LOO seed 0 next with the same seeded wrapper and default 25% group-local cap. This is the necessary paired scope comparison before trying Keep75 or policy-component-only masking.

### Known risks / TODO

- One seed does not establish superiority or equivalence; inspect the selection JSONL and complete the paired Group Policy-LOO result before seed expansion.
- Confirm the pre-train evaluation, config summary, exit code, and model export in the full log before including the result in aggregate tables.

---

## 2026-07-22 - Group Policy-LOO performance hypothesis

### Scope

- Assessed whether Group Policy-LOO could plausibly match L2 given the observed scope reversal between original DTV and strict total-loss LOO, plus the Batch Policy-LOO gain.
- No code, method, launcher, or result artifact was changed（无代码改动）.

### Changed files

1. `develop.md`

### Quantitative hypothesis

- Total-loss Group LOO exceeds total-loss Batch LOO by 1.4405 percentage points.
- Applying that observed scope gap to Batch Policy-LOO gives a rough Group Policy-LOO estimate of 55.1175%, only 0.4549 points (approximately 6/1319 questions) below the seed-0 L2 result of 55.5724%.
- The same estimate follows by adding the Batch policy-score gain of 4.7005 points to total-loss Group LOO.

### Interpretation

- Matching or exceeding L2 at seed 0 is plausible, because Group LOO compares completions within the same prompt and therefore aligns naturally with GRPO's group-relative advantages, while policy scoring removes KL-induced attribution from the selection rule.
- The estimate is not additive evidence: changing score objective changes masks and optimization trajectories, and the Group reference uses only three peers, making its score noisier and its 25% cap discrete at one completion per prompt.

### Known risks / TODO

- Wait for the actual Group Policy-LOO seed-0 result before deciding on Keep75, policy-component masking, or seed expansion.
- Treat a single-seed tie as candidate evidence only; use paired seeds for the final L2 comparison.

---

## 2026-07-22 - Group Policy-LOO seed-0 result and method-matrix decision

### Scope

- Recorded the completed Group Policy-LOO seed-0 result and compared all current GSM8K seed-0 methods, including default and Keep75 total-loss LOO variants.
- Evaluated the observed score-objective, scope, and retention-cap trends to prioritize the next experiments.
- No code, method, launcher, or result artifact was changed（无代码改动）.

### Changed files

1. `develop.md`

### Results

- Group Policy-LOO: 694/1319, 52.6156% exact, 54.7384% partial, 73.8438% format.
- It improves total-loss Group LOO by 29 correct answers and 2.1986 percentage points, exceeds original Group DTV by 12 answers and 0.9098 points, but trails Batch Policy-LOO by 14 answers and 1.0614 points.
- Batch Policy-LOO remains the best DTV-family LOO variant at 708/1319 (53.6770%), only 3 answers below original Batch DTV but 25 below L2.
- Group total-loss Keep75 improves default Group LOO by 15 answers and 1.1372 points, whereas Batch total-loss Keep75 reduces default Batch LOO by 14 answers and 1.0614 points.

### Interpretation / next action

- Policy scoring is strongly beneficial in both scopes, but its gain is larger for Batch (+4.7005 points) than Group (+2.1986 points). It restores Batch-over-Group ordering rather than creating a Group breakthrough.
- Keep75 is scope-dependent and is not a general cure for strict LOO. Group Policy-LOO Keep75 is worth one seed-0 run only to complete the interaction cell; Batch Policy-LOO Keep75 has low priority because the analogous total-loss Batch experiment degraded.
- Before adding another algorithm, compare policy versus total selection logs: filtering rate, cap activation, mask overlap, score-sign flips, and group advantage composition.
- For robust claims, prioritize paired seed 5/21 runs for L2 and the strongest DTV-family candidates rather than optimizing exclusively against seed 0.

### Known risks / TODO

- Policy and total variants follow different optimization trajectories, so historical masks are comparable diagnostically but not as identical post-step sample populations.
- A Group Policy-LOO Keep75 gain would complete an ablation but is unlikely by itself to close the full L2 gap based on current scope/cap trends.

---

## 2026-07-22 - Decide on PPO-aligned Policy-Only masking

### Scope

- Evaluated whether to inspect existing Policy-LOO logs or immediately add a PPO-aligned `dtv_loo_policy_only` method for Batch and Group scopes.
- Defined the intended component-selective update and an evidence-preserving implementation direction without changing training code.
- No code, method, launcher, or test was changed（无代码改动）.

### Changed files

1. `develop.md`

### Decision

- Perform a short existing-log audit first, then add the isolated Policy-Only variants. The audit can verify policy-score filtering/cap behavior but cannot counterfactually estimate the effect of retaining KL gradients, so it is not a substitute for the new experiment.
- The proposed method uses policy-only per-sample gradients for DTV-LOO scores, masks and averages only selected policy gradients, retains the KL-gradient mean over all samples, and applies their sum in the optimizer update.
- This matches the component-selective principle used in the PPO experiments while adapting PPO's retained value component to GRPO's retained KL regularization component.

### Implementation constraints for a later code-change turn

- Add independent Batch/Group method identities and launchers ending in `_loo_policy_only`; keep the default 25% minimum retention and all seeded hyperparameters unchanged.
- Preserve every existing baseline, L2, original DTV, total-loss LOO, and policy-score full-mask path exactly.
- Reuse the already computed total and policy per-sample gradients: the weighted KL component can be obtained as `total_gradient - policy_gradient`, avoiding a third per-sample gradient pass.
- Aggregate selected policy gradients over selected samples and the KL component over all samples with separate denominators; do not allow filtering rate to rescale the effective KL coefficient.
- Retain the existing selection records and add an explicit mask-application identity plus policy/KL update-norm diagnostics.

### Known risks / TODO

- Because Policy-Full and Policy-Only runs diverge after their first update, later mask differences reflect both update semantics and trajectory changes.
- A filtered sample still affects actor parameters through KL under Policy-Only masking, so the paper must claim removal of harmful policy contribution rather than complete sample removal.

---

## 2026-07-22 - Audit Policy-LOO selection strength before Policy-Only masking

### Scope

- Analyzed the completed Batch and Group Policy-LOO seed-0 selection audits to assess whether Policy-Only masking could plausibly close the L2 gap.
- No code, method, launcher, or result artifact was changed（无代码改动）.

### Changed files

1. `develop.md`

### Audit findings

- Batch Policy-LOO filters 2,346/11,056 samples (21.2192%), with no cap activation or rescued sample; mean retained fraction is 78.7808%.
- Group Policy-LOO has 2,370 negative samples but rescues 136 through group-local caps, finally filtering 2,234/11,056 (20.2062%) and retaining 79.7938%.
- Policy scoring substantially reduces selection aggressiveness relative to total-loss LOO: Batch drops from about 41.33% to 21.22%, and Group drops from about 28.45% to 20.21%.
- Batch permits 88/2,764 prompt groups to retain zero completions because its cap is batch-global. Group retains at least one completion per prompt; 377 groups retain one, 319 retain two, 465 retain three, and 1,603 retain all four.
- Despite filtering fewer samples and protecting every prompt group, Group Policy-LOO trails Batch Policy-LOO by 1.0614 points. Filter rate and group survival alone therefore do not explain performance ordering.
- Policy-score quartiles and median at exactly zero indicate substantial zero-score mass, plausibly from zero policy gradients when group-relative advantages collapse/tie; exact zero counts and reward/advantage linkage require additional diagnostics.

### Policy-Only assessment

- Policy-Only will not reduce the number of policy gradients removed: it preserves the same Policy-LOO mask and restores only the all-sample weighted KL-gradient contribution.
- It can close the L2 gap only if a material part of the remaining deficit is caused by removing KL regularization for the filtered approximately 20% of completions. It cannot fix loss caused by incorrectly masking useful policy gradients.
- The PPO analogy supports the experiment, but the expected effect may be smaller in GRPO because PPO preserves an essential value-learning objective, whereas current GRPO preserves only beta=0.08 KL regularization.
- The experiment remains well motivated as a cross-algorithm consistency ablation, but it should not be presented as likely to recover the entire 1.8954-point Batch Policy-LOO-to-L2 gap before evidence.

### Known risks / TODO

- Measure exact-zero policy-score frequency and, if available, relate it to tied rewards/zero advantages before interpreting score distributions.
- Add policy/KL component gradient-norm and cosine diagnostics to a future Policy-Only method so any gain or loss can be attributed to restored regularization rather than filter-count changes.

---

## 2026-07-22 - Policy-score zero mass and L2 scale comparison

### Scope

- Analyzed exact zero-score counts for Batch and Group Policy-LOO and reframed their comparison with L2 around update contribution rather than mask imitation.
- No code, method, launcher, or result artifact was changed（无代码改动）.

### Changed files

1. `develop.md`

### Findings

- Batch Policy-LOO has 2,346 negative (21.22%), 4,535 zero (41.02%), and 4,175 positive (37.76%) scores; 35.98% of nonzero policy gradients are negative.
- Group Policy-LOO has 2,370 negative (21.44%), 4,558 zero (41.23%), and 4,128 positive (37.34%) scores; 36.47% of nonzero policy gradients are negative before group-cap rescue.
- About 41% exact-zero mass is consistent with frequent tied group rewards/zero GRPO advantages. These samples are retained but contribute no policy gradient; under full masking they can still contribute KL because their score is nonnegative.
- Relative to the approximately 2.8% counterfactual L2 outlier rate observed on total-loss LOO gradients, Policy-LOO removes roughly seven times as many total samples and more than one third of samples with active policy signal.
- The current Policy selection records contain policy-gradient self/cross terms, whereas the actual L2 method thresholds total-loss gradient norms. Exact actual-L2 versus Policy-LOO sample overlap cannot be recovered from these historical runs; only a policy-gradient counterfactual L2 mask can be reconstructed.

### Interpretation

- L2 sparsely controls extreme gradient leverage regardless of alignment; Policy-LOO removes directional opposition among active policy gradients regardless of norm. Their mask rates and overlap are not objectives that DTV should match.
- Batch Policy-LOO reaching within 1.8954 points of L2 despite removing a much larger, direction-defined set supports the usefulness of policy-alignment curation, but also leaves open whether useful minority policy directions are being discarded.
- Policy-Only masking preserves the same policy selection and therefore cannot reduce directional filtering; it tests whether restoring all-sample KL regularization improves the outcome enough to match or exceed L2.

### Known risks / TODO

- Exact-zero score alone does not prove the cause is tied reward; record reward and advantage alongside future selection decisions to verify.
- Use a same-gradient shadow diagnostic for exact L2/DTV sample comparisons in future runs; do not infer actual historical overlap from separately trained trajectories.

---

## 2026-07-22 - Interpret Policy-LOO/L2 overlap and clarify KL versus group baseline

### Scope

- Analyzed counterfactual policy-gradient L2 overlap for Batch/Group Policy-LOO.
- Clarified the distinction between GRPO group-relative reward/advantage evaluation and KL regularization when defining a Policy-Only mask.
- No code, method, launcher, or result artifact was changed（无代码改动）.

### Changed files

1. `develop.md`

### Overlap findings

- Batch: 253 policy-gradient L2 outliers (2.29%) versus 2,346 Policy-LOO drops (21.22%), with 98 in both; precision 4.18%, L2 recall 38.74%, and Jaccard 3.92%.
- Group: 243 policy-gradient L2 outliers (2.20%) versus 2,234 final Policy-LOO drops (20.21%), with 83 in both; precision 3.72%, L2 recall 34.16%, and Jaccard 3.47%.
- Policy-LOO is therefore not an L2 proxy: more than 95% of its filtered samples are not policy-norm outliers, and most policy-norm outliers are retained because they are not directionally negative.

### Objective clarification

- All generated completions already participate in reward computation and group-relative advantage normalization before DTV selection. A later full-gradient mask does not retroactively remove a filtered completion from the prompt group's reward mean/standard deviation or from peers' advantages.
- KL does not evaluate which completion is good relative to its prompt group. It measures deviation between the current policy and reference policy for each completion and supplies a regularization gradient.
- The precise Policy-Only objective is therefore: compute group-relative advantages from all completions; compute DTV-LOO scores from policy gradients; mask harmful policy-gradient contributions; retain the KL regularization gradients from all completions.

### Paper framing

- Describe the proposed method as `policy-gradient selective masking with unmasked KL regularization`, not as retaining filtered samples in the group baseline (which already occurs in existing Full Mask methods).
- Student analogy: every student's score remains in class mean/standard-deviation evaluation; advice that conflicts with the chosen teaching direction is excluded from the policy change; nevertheless every answer still contributes a constraint that teaching should not drift too far from the reference curriculum.

### Known risks / TODO

- If the intended requirement is only to retain filtered completions in GRPO advantage normalization, no new Policy-Only method is required because current methods already satisfy it.
- A new method is justified only to test unmasked all-sample KL regularization, and its result should be interpreted as a component-masking ablation rather than a change to group-relative credit assignment.

---

## 2026-07-22 - Add Batch/Group DTV-LOO Policy-Only methods

### Scope

- Added isolated Batch and Group `dtv_loo_policy_only` methods while preserving every existing baseline, L2, original DTV, total-loss LOO, and policy-score full-mask method and launcher behavior.
- Policy-only methods compute strict LOO selection from policy gradients, mask selected policy-gradient contributions, and retain the beta-weighted KL-gradient mean over all samples.

### Changed files

1. `tunix/rl/self_inf_loo_trainer.py`
2. `tunix/rl/self_inf_loo_policy_only_trainer.py` (new)
3. `tunix/rl/rl_cluster.py`
4. `my_example/run_dbc_self_inf_loo_policy_only.sh` (new)
5. `my_example/run_dbc_self_inf_batch_loo_policy_only.sh` (new)
6. `my_example/run_dbc_self_inf_group_loo_policy_only.sh` (new)
7. `my_example/run_seeded_full.sh`
8. `tests/rl/self_inf_loo_policy_only_trainer_test.py` (new)
9. `develop.md`

### Implementation details

- Added backward-compatible aggregation hooks to `SelfInfLooTrainer`; their defaults reproduce the existing full-mask gradient, loss, and auxiliary aggregation paths.
- Reused the existing total and policy per-sample gradient passes. The already beta-weighted KL component is `total_gradient - policy_gradient`, avoiding a third backward pass.
- Final Policy-Only update is `mean(selected policy gradients) + mean(all weighted KL gradients)`, with independent denominators so filtering does not rescale effective beta.
- Selection JSONL retains every existing score/self/cross/mask/cap record and adds `mask_application=policy_only`; `score_objective=policy` remains unchanged.
- Added the gated environment selector `TUNIX_DBC_SELF_INF_LOO_POLICY_ONLY`; it requires both existing LOO and policy-score selectors, so no existing environment combination routes to the new trainer.
- Added seeded method names `batch_loo_policy_only` and `group_loo_policy_only`, both using the existing default 25% minimum retention and the same full-run parameters as their Policy-Full counterparts.

### Validation commands and results

- `bash -n` passed for the generic Policy-Only launcher, Batch/Group wrappers, and `run_seeded_full.sh`.
- `python3 -m py_compile` passed for all modified/new Python modules and the new test.
- `git diff --check` passed.
- The three JAX/Flax unit-test commands were attempted locally but could not start because the local desktop Python environments do not contain `absl` (and the repository has no local TPU/JAX virtualenv). This is an environment limitation, not a test assertion failure.

### Known risks / TODO

- Run existing total-LOO and Policy-Full unit tests plus the new Policy-Only test in `.venv_jax081` on the server.
- Run a one-step TPU smoke for Batch Policy-Only and inspect trainer selection, `mask_application`, finite scores, effective update, checkpointing, and export before the full seed-0 run.
- Historical methods are protected by default aggregation hooks and gated routing, but the server regression tests remain required before experimental use.

---

## 2026-07-23 - Reduce Policy-Only TPU compilation peak memory

### Scope

- Fixed a Group Policy-Only first-step TPU compile/load failure: XLA attempted to reserve 29.79 GiB with only 28.70 GiB reservable.
- Changed only the new Policy-Only aggregation implementation; all existing methods and routing remain unchanged.

### Changed files

1. `tunix/rl/self_inf_loo_policy_only_trainer.py`
2. `develop.md`

### Root cause and fix

- The first implementation explicitly constructed the full per-sample weighted-KL gradient pytree as `total_per_sample_grads - policy_per_sample_grads`. That introduced another model-sized, batch-leading intermediate at the memory-critical compiled step.
- Replaced it with the algebraically identical aggregate expression `selected_policy_mean + all_total_mean - all_policy_mean`. This computes the all-sample weighted-KL contribution without materializing a third per-sample gradient pytree.
- Applied the same algebraic rewrite to the reported loss: `selected_policy_loss + mean(total_loss) - mean(policy_loss)`.
- The update remains exactly `mean(selected policy gradients) + mean(all beta-weighted KL gradients)` with independent selected/all-sample denominators.

### Validation commands and results

- Local syntax/compile checks and the Policy-Only unit test must be rerun after this rewrite.
- TPU one-step Group smoke is required to confirm the peak drops below the 28.70 GiB device limit.

### Known risks / TODO

- XLA may still choose a device-specific buffer schedule with a high peak. If the optimized expression remains above capacity, inspect other TPU processes and compiler memory analysis before changing experimental batch parameters.

---

## 2026-07-22 - Diagnose TPU log permission failure on second server

### Scope

- Diagnosed a `/tmp/tpu_logs` permission failure before the Group Policy-Only smoke/run on the second TPU server.
- No repository code, method, launcher, or test was changed（无代码改动）.

### Changed files

1. `develop.md`

### Findings / recommended repair

- `chmod -r 777` is syntactically wrong for recursive chmod (`-R` is recursive), but recursively making log files mode 777 is unnecessary and unsafe.
- Recommended inspecting ownership, setting the shared temporary log directory itself to mode 1777, and changing ownership/permissions only for the stale current-user TPU log that blocks opening.
- Verify no existing Python/TPU task is active before retrying Group Policy-Only.

### Known risks / TODO

- If the directory is managed by a TPU service and permissions are recreated on reboot/process start, identify the service user/umask rather than repeatedly applying broad permissions.
- Run unit tests and a one-step Group Policy-Only smoke after the permission repair before launching the full experiment.

---

## 2026-07-22 - Transfer ownership of stale TPU logs on second server

### Scope

- Interpreted the follow-up `/tmp/tpu_logs` state: directory mode 1777 is correct, the originally reported timestamped log no longer exists, and remaining logs/directories belong to a previous server user.
- No repository code, method, launcher, or test was changed（无代码改动）.

### Changed files

1. `develop.md`

### Recommended operation

- Before ownership transfer, check that the previous user has no active Python/TPU process.
- If the host has been transferred exclusively to the current user, recursively change ownership of `/tmp/tpu_logs` to the current user, normalize files to user-readable/writable mode, and restore the top-level temporary directory to mode 1777.
- Do not delete the old logs; ownership transfer is sufficient and preserves diagnostic history.

### Known risks / TODO

- Recursively taking ownership affects another user's historical files. Perform it only after confirming the machine/log directory is no longer actively shared.
- Retry JAX TPU initialization after ownership transfer; new timestamped log names should be discovered dynamically rather than copied from an earlier error.

---

## 2026-07-23 - Reduce Group Policy-Only compile-time HBM peak

### Scope

- Diagnosed Group Policy-Only XLA compilation failure requiring 29.79 GiB with only 28.70 GiB reservable, while Batch Policy-Only completed on the same method family.
- Optimized only the new Policy-Only aggregation; no baseline, L2, original DTV, total-loss LOO, or Policy-Full path was changed.

### Changed files

1. `tunix/rl/self_inf_loo_policy_only_trainer.py`
2. `tests/rl/self_inf_loo_policy_only_trainer_test.py`
3. `develop.md`

### Root cause and implementation

- The original Policy-Only aggregation explicitly materialized a third full per-sample gradient tree, `weighted_kl_grads = total_grads - policy_grads`, while Group LOO also kept group statistics/cap intermediates live. The Group XLA buffer schedule exceeded available HBM by about 1.09 GiB; Batch had a more favorable fused/liveness schedule and fit.
- Replaced the materializing form `selected_mean(policy) + mean(total - policy)` with the algebraically equivalent reduction-first form `mean(total) + selected_mean(policy) - mean(policy)`.
- Applied the same algebraic rewrite to the displayed loss. The selection scores, masks, cap, default parameters, retained all-sample KL semantics, and optimizer update mathematics are unchanged apart from ordinary floating-point reduction ordering.

### Validation

- Static Python compilation, shell syntax, and diff checks are required locally; TPU Group smoke remains the decisive memory validation.
- Existing numerical unit expectation remains 27.0 update gradient and 54.0 displayed loss for the synthetic policy/KL case.

### Known risks / TODO

- XLA buffer assignment is compiler/version/device dependent, so the algebraic rewrite is expected to remove the extra full tree but cannot guarantee the Group graph fits until rerun on the 28.70 GiB TPU worker.
- If Group still misses HBM, collect compiler memory diagnostics before changing micro-batch size because reducing it would change the experiment's Batch/Group comparison parameters.

---

## 2026-07-23 - Record Batch Policy-Only seed-0 result and pause method changes

### Scope

- Recorded the completed Batch DTV-LOO Policy-Only seed-0 result and consolidated all currently completed seed-0 GSM8K results for analysis while Group Policy-Only remains running.
- No code, method, launcher, or test was changed（无代码改动）.

### Changed files

1. `develop.md`

### Result

- Batch Policy-Only: 679/1319, 51.4784% exact, 52.9947% partial, and 64.0637% format; improvement over the common pre-train result is 4.2456 percentage points and 56 correct answers.
- Relative to Batch Policy-Full, Policy-Only loses 29 correct answers and 2.1986 points exact accuracy; format accuracy falls by 7.4299 points.
- Relative to original Batch DTV it loses 32 answers and 2.4261 points; relative to L2 it loses 54 answers and 4.0940 points.

### Interpretation

- Policy-Only leaves the policy score/mask unchanged and restores only all-sample KL gradients. The degradation is evidence that, in this seed/run, retaining KL from policy-negative completions harms the final trajectory or removes a beneficial implicit KL curation effect of Full Mask.
- This does not prove Policy-Only is universally worse from one seed, but the effect is too large to describe as equivalent to Policy-Full.
- Do not change code or add another method until Group Policy-Only completes and selection/update diagnostics are compared.

### Known risks / TODO

- Verify the completed run's pre-train metrics, exit code, method identity, and `mask_application=policy_only` before final tabulation.
- Group Policy-Only is pending and must be reported separately rather than inferred from the Batch result.

---

## 2026-07-23 - Select the highest-priority next method under compute limits

### Scope

- Analyzed counterfactual policy-gradient ordinary-DTV scores reconstructed from completed Policy-LOO logs under a 12-hour-per-method compute constraint.
- Selected the single highest-priority next experiment without changing code, methods, launchers, or tests（无代码改动）.

### Changed files

1. `develop.md`

### Counterfactual findings

- Batch Policy-LOO has 2,346 negative samples (21.22%); restoring the ordinary DTV self term leaves only 277 Policy-DTV negatives (2.51%) and rescues 2,069 samples.
- Group Policy-LOO has 2,370 negatives (21.44%); restoring self leaves 180 Policy-DTV negatives (1.63%) and rescues 2,190 samples.
- Policy-DTV negatives are strict subsets of Policy-LOO negatives, as required mathematically; there are zero DTV-only negatives.
- Rescued Batch samples have median raw self 11.64 versus median raw cross -1.67; rescued Group samples have median raw self 13.77 versus raw cross -1.59. Most strict-LOO conflicts are therefore mild relative to their self contribution.
- Policy-DTV filter rates are close in scale to counterfactual policy-L2 outlier rates (Batch 2.29%, Group 2.20%) while retaining a direction-based criterion rather than a magnitude criterion.

### Decision

- The single highest-priority new experiment is Batch Policy-DTV with Full Mask: policy gradients for ordinary DTV score including self term, and the selected mask applied to the full policy+KL sample gradient.
- Do not prioritize Group: Batch wins in original DTV and Policy-LOO Full, and Group Policy-DTV would filter only 1.63%, reducing the likelihood of a material gain.
- Do not prioritize Policy-Only: the completed Batch result loses 2.1986 points versus Policy-Full.
- Do not alter PPO solely to mirror GRPO. PPO Policy-Only preserves essential value learning; GRPO Policy-Only preserves KL regularization and has empirically degraded. The unified paper principle can be policy-gradient scoring with algorithm-appropriate treatment of auxiliary objectives.

### Known risks / TODO

- Counterfactual masks do not predict the post-first-step training trajectory; Batch Policy-DTV Full is the best evidence-based bet, not a guaranteed L2 win.
- Before spending 12 hours, run a one-step smoke and verify the Policy-DTV filter count/identity. If implemented, keep it isolated and preserve every existing method.
- Do not rerun the deleted PPO seed or change PPO masking until the GRPO candidate result is known and the paper's cross-algorithm ablation plan is fixed.

---

## 2026-07-23 - Define comprehensive seed-0 filtering audit

### Scope

- Clarified the Policy-LOO versus Policy-DTV self-term rescue interpretation and designed a no-code server-side audit for all completed seed-0 filtering methods.
- No project code, method, launcher, or test was changed（无代码改动）.

### Changed files

1. `develop.md`

### Clarification

- Batch policy self term rescues 2,069 of 2,346 strict-LOO negatives. The rescued samples do not have small self terms: median raw self is 11.64 versus median raw cross -1.67, so the negative interaction is mild relative to self contribution and the ordinary DTV total score remains positive.
- Group similarly rescues 2,190 of 2,370 negatives, with median raw self 13.77 versus raw cross -1.59.

### Audit design

- Historical original-DTV and L2 runs record aggregate `skipped_samples`/score or norm summaries in TensorBoard but do not contain per-sample identities, self/cross values, or masks.
- LOO, Policy-LOO, and Policy-Only runs contain selection JSONL with per-sample self/cross/standard/LOO scores and masks.
- The audit therefore reports actual aggregate filtering for DTV/L2 and exact actual filtering for LOO-family JSONL runs, plus explicitly labeled counterfactual DTV and L2 masks reconstructed on the same LOO-run gradients.
- Exact overlap/disagreement categories are computed only among masks reconstructed from the same JSONL gradient population; separately trained trajectories are not aligned after their first different update.

### Known risks / TODO

- Log-directory discovery must be reviewed in the generated output because both older unseeded-name and newer seed-0-name conventions exist.
- TensorBoard flush/aggregation can make actual aggregate event counts differ from 691; the report must print event counts and avoid claiming per-sample identity from scalar events.

---

## 2026-07-23 - Analyze comprehensive seed-0 filtering audit

### Scope

- Analyzed the generated audit output across L2, original total-loss DTV, strict total-loss LOO, Policy-LOO Full, and Policy-LOO Policy-Only.
- Compared actual filtering intensity, counterfactual same-trajectory mask overlap, self/cross-term distributions, GRPO loss decomposition, and seed-0 accuracy.
- No training code, method, launcher, or configuration was changed（无代码改动）.

### Main findings

- Batch Policy-LOO Full filters 21.22% versus L2's historical 2.32% (about 9.13 times as many), yet trails L2 by only 1.90 percentage points and 25 correct GSM8K examples.
- Filter rate is not monotonic with accuracy: Batch Policy-Only filters less than Batch Policy-LOO Full but is 2.20 points worse, so the treatment of the KL component and the identity of selected samples dominate raw filtering intensity.
- On the Batch Policy-LOO trajectory, counterfactual Policy-DTV and policy-gradient L2 each filter about 2% but have zero sample overlap. Policy-DTV targets moderate-norm samples with strongly negative cross terms; L2 targets very large-norm samples whose directional score is usually positive.
- Strict LOO removes many mildly conflicting samples whose positive self term would protect them under ordinary DTV. The 2,069 batch self-rescued samples have median raw self 11.64 and raw cross -1.67.

### Recommendation

- Highest-priority single new experiment, if authorized later: Batch Policy-DTV score with Full mask. It preserves DTV's original self-plus-cross criterion, uses the reward-driving policy gradient for scoring, and follows the empirically stronger Full-mask behavior in current GRPO seed-0 results.
- Do not infer that PPO must switch from Policy mask to Full mask; PPO value loss and GRPO KL regularization serve different roles.

### Known risks / TODO

- L2/original-DTV historical sample identities were not logged, so their exact mask intersections are counterfactual reconstructions on LOO-family trajectories rather than intersections of independently trained historical runs.
- All accuracy comparisons are currently seed 0 and require matched-seed replication before statistical claims.

---

## 2026-07-23 - Clarify DTV policy naming and minimum-retention semantics

### Scope

- Clarified the proposed `dtv_policy` definition: retain the ordinary DTV self term, compute selection scores from policy loss gradients, and apply the resulting mask to the full/total GRPO update.
- Corrected the description of `min_keep_fraction=0.75`: every batch, or every prompt group under group scope, retains at least 75% and therefore filters at most 25%.
- No training code, method, launcher, or configuration was changed（无代码改动）.

### Code verification

- `_capped_mask` computes `ceil(population_size * min_keep_fraction)` and retains the highest scores.
- Scores are sorted descending, so when the cap activates, nonnegative samples remain selected and negative samples closest to zero are restored first; for example `-2` is restored before `-20`.
- `_group_capped_mask` applies the same cap independently to each prompt group.
- `run_seeded_full.sh` sets `TUNIX_DBC_SELF_INF_MIN_KEEP_FRACTION=0.75` for methods ending in `_keep75`; the runtime default remains 0.25.

### Validation commands and results

- Attempted `python -m pytest tests/rl/self_inf_loo_trainer_test.py -q`; local shell has no `python` command.
- Attempted `python3 -m pytest tests/rl/self_inf_loo_trainer_test.py -q`; the local Python installation has no `pytest`.
- Static inspection confirms the intended ordering, and the existing test `test_cap_keeps_highest_quarter_without_sample_loop` explicitly expects `-1` to be retained from `[-4, -3, -2, -1]`.

### Known risks / TODO

- `dtv_policy` does not yet exist; implementing it requires explicit authorization and must be additive so all existing methods remain unchanged.
- The currently running `dtv_loo_policy_keep75` experiment should finish before deciding whether `dtv_policy` needs a non-default retention cap.

---

## 2026-07-23 - Add ordinary DTV policy-score full-update methods

### Scope

- Added independent Batch and Group `dtv_policy` methods.
- `dtv_policy` retains the ordinary DTV self term, computes selection scores
  from KL-free policy-loss gradients, and applies the selected mask to the
  full/total GRPO gradients and loss.
- Existing baseline, L2, original total-loss DTV, total-loss LOO,
  Policy-LOO Full, and Policy-LOO Policy-Only launch paths remain selected by
  their existing environment variables and commands.

### Changed files

1. `tunix/rl/self_inf_trainer.py`
2. `tunix/rl/self_inf_policy_trainer.py`
3. `tunix/rl/rl_cluster.py`
4. `my_example/run_dbc_self_inf_policy.sh`
5. `my_example/run_dbc_self_inf_batch_policy.sh`
6. `my_example/run_dbc_self_inf_group_policy.sh`
7. `my_example/run_seeded_full.sh`
8. `tests/rl/self_inf_policy_trainer_test.py`
9. `develop.md`

### Implementation details

- Added an optional score-only loss hook to `SelfInfTrainer`. When unset, the
  original DTV code uses total gradients for both scoring and updating exactly
  as before.
- Added `PolicySelfInfTrainer`, which exposes
  `with_policy_score_loss_fn`; `GRPOLearner` therefore supplies the existing
  `beta=0` policy loss for scoring while the ordinary total loss remains the
  optimizer objective.
- Added runtime selection through `TUNIX_DBC_SELF_INF_POLICY=1`. Combining it
  with the LOO selector is rejected to prevent ambiguous method selection.
- Added seeded method names `batch_policy` and `group_policy`.
- The new launchers explicitly disable all LOO selectors in their child
  process and do not set a minimum-retention cap; selection is ordinary
  DTV `score >= 0`.

### Validation commands and results

- `python3 -m compileall -q ...`: passed for all changed Python modules and the
  new test.
- `bash -n ...`: passed for the common policy launcher, both scope wrappers,
  and `run_seeded_full.sh`.
- `git diff --check`: passed.
- Full JAX unit tests could not run locally: the host shell has no `python`
  command and `/usr/local/bin/python3` has no `pytest`. Server-side commands
  are required in `.venv_jax081`.

### Test coverage

- The new trainer test verifies that policy gradients determine the mask while
  total gradients determine the optimizer update.
- Its fixture includes a sample with a negative LOO cross term but a positive
  ordinary DTV score after adding the self term, guarding against accidental
  regression to strict LOO.
- Setter separation and missing-policy-loss validation are covered.

### Known risks / TODO

- TPU/JIT memory behavior must be checked with a one-step smoke test before a
  691-step run. The method computes policy and total per-sample gradients, so
  its peak profile should be comparable to Policy-LOO Full.
- Run Batch seed 0 first; only start Group after the Batch smoke/full outcome
  justifies the additional compute.

---

## 2026-07-23 - Interpret Batch DTV-Policy seed-0 result

### Scope

- Analyzed the completed Batch `dtv_policy` seed-0 GSM8K result.
- Compared it with L2, original DTV, and Policy-LOO results and assessed the
  proposed six-method, five-seed GRPO experiment design.
- No training code, launcher, configuration, or method was changed（无代码改动）.

### Result

- Batch `dtv_policy` reached 733/1319 exact answers (55.5724%), exactly tying
  the seed-0 L2 exact-accuracy result.
- Relative to L2, Batch `dtv_policy` had 0.3033 percentage points lower partial
  accuracy but 7.7331 points higher format accuracy, indicating meaningfully
  different learned behavior despite equal exact accuracy.

### Interpretation

- GRPO group-relative advantages already encode competition among completions
  from the same prompt. Strict LOO removes the positive self contribution and
  treats every negative cross interaction as harmful, including weak conflicts
  that can represent useful minority/difficult-answer signal.
- Ordinary Policy-DTV requires the negative cross term to exceed the positive
  policy self term before filtering. In GRPO this self term acts as an adaptive
  confidence/margin rather than merely undesirable self-protection.
- Policy-LOO consequently filters much more aggressively than Policy-DTV and
  can reduce completion diversity, effective data coverage, and format/partial
  learning, especially with four-generation prompt groups.

### Experiment-design recommendation

- The six methods Baseline, L2, Batch/Group DTV-Policy, and Batch/Group
  Policy-LOO Full form a coherent main comparison, provided all use matched
  seeds and identical hyperparameters.
- Report mean, standard deviation, per-seed paired differences, exact correct
  counts, partial accuracy, format accuracy, and filtering intensity.
- Five matched seeds are preferable for the main table; avoid claiming a tie
  or superiority from seed 0 alone.

### Known risks / TODO

- Verify the Batch `dtv_policy` filtering rate and score distribution from its
  TensorBoard log before finalizing the mechanistic explanation.
- Group `dtv_policy` seed 0 remains necessary before committing all Group runs.
- Policy-LOO keep75 is a useful diagnostic ablation but should not replace the
  default Policy-LOO method in the main six-method table unless chosen before
  examining all seed outcomes.

---

## 2026-07-23 - Finalize six-method GRPO main experiment matrix

### Scope

- Analyzed the completed Group `dtv_policy` seed-0 result and finalized the
  proposed six-method matched-seed GRPO main experiment.
- Prepared a staged seed-5/seed-21 execution plan for Batch and Group
  `dtv_policy` across two single-task TPU servers.
- No training code, launcher, configuration, or method was changed（无代码改动）.

### Seed-0 result

- Group `dtv_policy` reached 731/1319 exact answers (55.4208%), two answers and
  0.1516 percentage points below L2.
- It reached 58.3776% partial accuracy, equal to the recorded L2 partial
  accuracy to displayed precision, and 80.2881% format accuracy, 10.8415
  points above L2.
- Batch `dtv_policy` remained at 733/1319 (55.5724%), exactly tying L2 exact
  accuracy while exceeding its format accuracy by 7.7331 points.

### Final main methods

1. Baseline GRPO
2. L2 outlier
3. Batch DTV-Policy
4. Group DTV-Policy
5. Batch DTV-LOO-Policy Full
6. Group DTV-LOO-Policy Full

### Execution plan

- Run matched experiment seeds 5 and 21 next.
- Server A runs one single-TPU queue in paired-seed order:
  Batch seed 5, Group seed 5, Batch seed 21, then Group seed 21.
- Each next run starts only after the preceding run exits successfully. A
  failure or missing per-run exit-code file stops the queue.
- Existing per-run `runs/` and `logs/` directories remain authoritative; the
  queue adds a master log and status files under its own `logs/` directory.
- The second server remains available for the other four retained methods once
  its current work finishes.

### Known risks / TODO

- Seed 0 alone cannot establish a statistical tie with L2.
- Verify every run records the requested experiment seed, dataset seed
  (`42 + experiment seed`), rollout seed, full 1319-example evaluation, and
  exit code 0.
- After seeds 0, 5, and 21, calculate paired per-seed differences before
  committing compute to seeds 42 and 84 for all six methods.

---

## 2026-07-23 - Define unified seed-0 filtering audit without code changes

### Scope

- Clarified the Policy-LOO versus Policy-DTV self-rescue interpretation and audited which historical methods contain sample-level filtering records.
- Designed a standalone server-side analysis workflow for L2, original DTV, total LOO, Policy-LOO, and Policy-Only seed-0 runs without modifying repository code（无代码改动）.

### Changed files

1. `develop.md`

### Clarification

- Batch Policy-LOO marks 2,346 samples negative; adding the nonnegative self term leaves 277 Policy-DTV negatives, so exactly 2,069 are self-rescued.
- The rescued samples do not have small self terms. Their median raw self is 11.64 versus median raw cross -1.67, meaning self is typically about seven times the opposing cross magnitude; the directional conflict is mild relative to self contribution.

### Logging audit

- Historical `RobustTrainer` (L2) and `SelfInfTrainer` (original DTV Batch/Group) record aggregate TensorBoard metrics only; they do not persist per-sample norms, self/cross terms, identities, or masks.
- LOO-family runs persist selection JSONL with per-sample raw/standard self and cross terms, ordinary-DTV score, strict-LOO score, final/cap masks, and group/generation indices.
- Therefore actual historical L2/DTV filtering intensity can be recovered from TensorBoard, but exact historical sample intersections cannot. Exact intersections can only be reconstructed counterfactually on each LOO run's identical gradients and must be labeled by score objective (total or policy).

### Known risks / TODO

- Logs may reside on different servers; the standalone script accepts explicit `METHOD=LOG_ROOT` arguments and skips missing paths.
- TensorBoard scalar sums assume one `skipped_samples` event per optimizer step; the script reports event counts so incomplete logging is visible.

---

## 2026-07-22 - Assess policy-score plus policy-only masking for GRPO

### Scope

- Analyzed the distinction between the loss component used to compute DTV scores and the loss components affected by the resulting mask.
- Compared the prior PPO policy-mask rationale with the loss decomposition in the current GRPO implementation.
- No training code, method, launcher, or configuration was changed（无代码改动）.

### Changed files

1. `develop.md`

### Verification commands and results

- Inspected `tunix/rl/grpo/grpo_learner.py`: the actor loss is the clipped GRPO policy surrogate plus optional `beta * KL`; setting `beta=0` creates the current policy-only score loss.
- Confirmed GRPO has no critic/value loss in this experiment. The repository explicitly describes the critic role as PPO-style only, not GRPO.
- Inspected `tunix/rl/self_inf_loo_policy_trainer.py` and `tunix/rl/self_inf_loo_trainer.py`: the current Policy-LOO variant computes the mask from KL-free policy gradients but applies that mask to the full per-sample actor gradient, including policy and KL contributions.
- Inspected Tunix PPO: actor policy and critic value losses use separate trainers. Conceptually, policy-only masking preserves critic/value learning; in GRPO the closest analogous preserved component would be KL regularization, not a value loss.

### Interpretation

- Policy-score plus policy-only masking does not discard DTV's core directional criterion; it is a component-selective DTV variant whose declared target is acceleration of the policy-improvement component rather than the entire composite objective.
- For PPO, preserving value learning has a strong independent rationale because critic targets remain informative even when an action-policy gradient conflicts. For GRPO there is no value branch, so policy-only masking means retaining only the filtered completion's KL gradient.
- KL is a reference-policy constraint, not the GRPO analogue of value learning. Therefore policy-only masking is technically applicable but should be tested as a separate ablation rather than assumed to transfer from PPO.

### Known risks / TODO

- Retaining KL for a policy-filtered completion means the sample still changes actor parameters; this no longer removes its full contribution to the realized total update.
- Compare at least policy-score/full-mask and policy-score/policy-mask under identical seeds. Log policy, KL, and total gradient contributions separately so the interpretation remains identifiable.
## 2026-07-21 - Summarize current GSM8K GRPO experiment

### Scope

- Read `GSM8K_GRPO_Reproduction_Guide.md` and inspected the current GSM8K launchers, configuration, dataset loader, and reward definitions.
- Summarized the experiment design using the requested paper-style structure.
- No experiment code or launcher changes（无代码改动）.

### Changed files

1. `develop.md`

### Validation commands and results

- Confirmed the reproduction guide defines four core runs: GRPO baseline, Batch Self-Influence, Group Self-Influence, and L2 outlier curation.
- Confirmed current defaults in `run_grpo_gemma.sh`: Gemma 3 1B IT, GSM8K via TFDS, LoRA GRPO, 4 prompts per training micro-batch, 4 generations per prompt, 3,072 training examples, one epoch, learning rate `1e-6`, and TPU mesh `4,1`.
- Confirmed `TUNIX_REWARD_MODE=accuracy` selects the accuracy-focused reward combination.
- Confirmed additional total-loss LOO and policy-score LOO launchers exist as extension experiments beyond the four core guide runs.

### Known risks / TODO

- The guide identifies commit `a448e1f72cd7eafd6e490d66ec1066b10c5a5906` as the reference; exact reproduction should verify the active branch and commit on the TPU worker.
- Full runtime results were not produced in this documentation-only task; TPU environment, dataset/model access, checkpoint restore, and end-to-end metrics still require execution checks.

---
## 2026-07-22 - Explain GSM8K GRPO table metrics

### Scope

- Inspected `my_example/eval.py`, `my_example/main.py`, and the supplied GRPO result table to document the exact meanings of Pre Acc, Post Acc, Delta, Correct, Partial, and Format.
- No experiment code or launcher changes（无代码改动）.

### Changed files

1. `develop.md`

### Validation commands and results

- Confirmed exact-match accuracy is computed after extracting the number following the solution marker and comparing it numerically with the GSM8K answer.
- Confirmed Partial counts answers whose extracted number is between 90% and 110% of the reference value; it includes exact answers and is not a disjoint error category.
- Confirmed Format counts responses matching the required reasoning/solution-tag regular expression, independently of numerical correctness.
- Confirmed the table's `638/1319` equals `48.3700%`, so Correct is the numerator/denominator form of Post Acc; Delta is Post Acc minus Pre Acc in percentage points.

### Known risks / TODO

- For `num_passes > 1`, each question is counted as successful when at least one generated response satisfies a metric; the displayed runs normally use one evaluation pass.
- Partial uses a ratio check rather than absolute or symmetric relative error, so interpretation around zero or negative reference answers requires care, although GSM8K answers are ordinarily non-negative.

---
## 2026-07-22 - Document Mac-to-TPU VS Code SSH setup

### Scope

- Prepared a command-by-command workflow to discover a new Google Cloud TPU VM, authenticate a Mac with `gcloud`, initialize SSH access, and configure VS Code Remote-SSH.
- Included separate discovery guidance for Cloud TPU API nodes and newer Compute Engine-managed TPU VMs, plus public-IP and private-IP caveats.
- No experiment code or launcher changes（无代码改动）.

### Changed files

1. `develop.md`

### Validation commands and results

- Cross-checked the current official `gcloud compute tpus tpu-vm list`, `describe`, and `ssh` command interfaces.
- Confirmed Cloud TPU VM SSH supports worker selection and `--dry-run`, which can expose the effective SSH username, host, key, and options needed by VS Code Remote-SSH.
- No connection command was executed because the project ID, zone, TPU name, account, and network reachability belong to the new external server and were not supplied in this task.

### Known risks / TODO

- Direct VS Code Remote-SSH requires a reachable SSH endpoint; a TPU without an external IP needs an organization-approved bastion/VPN/private-network route or, for Compute Engine-managed instances, an IAP-compatible setup.
- An ephemeral external IP can change after resource recreation; update the matching `HostName` in `~/.ssh/config` if that occurs.
- OS Login, IAM roles, organization policies, and custom firewall rules can prevent SSH even when the local configuration is correct.

---
## 2026-07-22 - Diagnose missing TPU zone in gcloud list

### Scope

- Diagnosed the Mac `gcloud compute tpus tpu-vm list` failure after selecting project `tunix-testing`.
- Provided read-only Cloud Asset Inventory and Compute Engine discovery commands to locate the TPU name and zone before retrying the zone-scoped TPU command.
- No experiment code or launcher changes（无代码改动）.

### Changed files

1. `develop.md`

### Validation commands and results

- Confirmed from the command output that `core/project=tunix-testing` is set successfully and the failure is specifically an unset TPU location/zone.
- Confirmed the Cloud TPU list operation is zone-scoped and officially requires `--zone` when `compute/zone` has not been configured.
- No external server command was executed from this workspace; the user must run the discovery commands on the authenticated Mac terminal.

### Known risks / TODO

- Cloud Asset Inventory search requires `cloudasset.assets.searchAllResources`; if unavailable, use the Google Cloud TPU console or ask the project administrator for the TPU zone.
- The resource might be a Compute Engine-managed TPU rather than a legacy Cloud TPU API node, so both inventories must be checked.

---
## 2026-07-22 - Refine existing SSH-config workflow for new TPU

### Scope

- Refined the Mac-to-TPU connection instructions for a Mac that already connects to two servers through `~/.ssh/config` and does not need Homebrew installation.
- Documented how to reuse an existing host stanza, map TPU inventory fields to connection fields, obtain the missing SSH endpoint, validate with terminal SSH, and select the alias in VS Code Remote-SSH.
- No experiment code or launcher changes（无代码改动）.

### Changed files

1. `develop.md`

### Validation commands and results

- Confirmed `DISPLAY_NAME` can be used as the TPU resource name and `LOCATION` as its zone, but `STATE` and `ASSET_TYPE` do not provide the SSH endpoint.
- Confirmed a working SSH stanza still needs a local alias plus the effective host/IP, user, and authentication route/key; these can be copied from an existing stanza only when the new TPU uses the same account and access path.
- No remote connection was attempted because the new TPU values and current SSH stanza were not supplied.

### Known risks / TODO

- Do not replace the whole SSH config; append a new uniquely named `Host` stanza and preserve both existing server entries.
- The new TPU might use a different username, key, project, worker, external IP, bastion, or proxy command even when it belongs to the same organization.
- Verify `STATE=READY` and obtain the effective endpoint before testing VS Code.

---
## 2026-07-22 - Clarify reuse of existing Google TPU SSH config

### Scope

- Explained how to add a third TPU entry to an existing Mac `~/.ssh/config` while reusing the established `google_compute_engine` identity.
- Distinguished resource-inventory columns (`DISPLAY_NAME`, `LOCATION`, `STATE`, `ASSET_TYPE`) from the actual queued-resource/node/worker SSH target.
- Documented the purpose and necessity of the additional SSH options present in one older generated host block.
- No experiment code or launcher changes（无代码改动）.

### Changed files

1. `develop.md`

### Validation commands and results

- Confirmed current queued-resource SSH supports `--dry-run`, node/worker selection, the default `~/.ssh/google_compute_engine` key, and optional IAP tunneling.
- Confirmed that reusing one Google Compute Engine SSH identity across multiple authorized TPU hosts is expected; each host still needs its own alias and resolved hostname/IP.
- No local SSH configuration was changed because `~/.ssh/config` is outside the repository and the exact new resource values were not supplied.

### Known risks / TODO

- `StrictHostKeyChecking no` together with an empty or `/dev/null` known-hosts file disables meaningful server identity verification; retain it only when it is an intentional cluster policy or exact `gcloud --dry-run` output.
- Queued resources may contain multiple nodes/workers, so VS Code must target one concrete node/worker, normally node 0 and worker 0 for a single-host experiment.

---
## 2026-07-22 - Explain editing macOS SSH config

### Scope

- Provided safe commands to create, back up, edit, permission-check, and validate `~/.ssh/config` on macOS.
- No experiment code, launcher, or local SSH configuration changes（无代码改动）.

### Changed files

1. `develop.md`

### Validation commands and results

- No commands were executed against the user's home SSH configuration.
- Documented `ssh -G` as a non-connecting syntax/effective-configuration check before attempting login.

### Known risks / TODO

- Preserve existing Host blocks and use the exact hostname, user, identity file, and optional host-key alias returned for the new TPU.

---
## 2026-07-22 - Explain editing an existing Mac SSH config

### Scope

- Provided safe commands to back up, open, edit, validate, and test an existing `~/.ssh/config` when adding a new TPU host.
- No SSH configuration, experiment code, or launcher changes were made（无代码改动）.

### Changed files

1. `develop.md`

### Validation commands and results

- Documented `code ~/.ssh/config` as the VS Code editing path and `nano ~/.ssh/config` as a terminal fallback.
- Documented `ssh -G` for configuration expansion and ordinary `ssh` for connection verification.

### Known risks / TODO

- The new host's exact hostname/IP and optional host-key alias must come from its own `gcloud ... ssh --dry-run` output, not from another server's block.

---
## 2026-07-23 - Diagnose Policy-LOO TPU compile OOM on new server

### Scope

- Inspected the supplied first-step failure log for Batch and Group `dtv_loo_policy_only` runs.
- Traced the failure to the shared Policy-LOO two-gradient compilation path; no code or launcher changes（无代码改动）.

### Changed files

1. `develop.md`

### Validation commands and results

- The fatal exception is `RESOURCE_EXHAUSTED: XLA:TPU compile permanent error`, not the preceding TFLOPs measurement message.
- XLA reports a 39.21 GiB program requirement against 30.75 GiB available HBM, exceeding capacity by 8.46 GiB; 39.20 GiB is HLO temporary storage with only 0.8% fragmentation.
- Largest allocations come from the vmapped JVP/transpose-JVP path for per-token log-probability gradients with shape `bf16[4,4,1,1024,6912]`.
- Confirmed Batch and Group Policy-LOO share the same two vmapped gradient passes; their scope differs only after gradients are produced, so both are expected to have nearly identical compile-time HBM pressure.

### Known risks / TODO

- Compare TPU type/topology, JAX/jaxlib/libtpu/qwix versions, repository commit, mesh, and effective CLI arguments between a successful old server and the new server before attributing the difference to hardware.
- A reduced sequence length or micro-batch can establish an HBM diagnosis, but results from such a run are not directly comparable to the existing full-configuration experiment.
- Long-term same-configuration support may require rematerialization, sequentialized score/update gradient computation, or different sharding; these are code changes and were not attempted.

---
## 2026-07-23 - Refine Policy-LOO OOM diagnosis after smoke success

### Scope

- Incorporated the report that the new TPU server passes smoke testing but fails during the real Policy-LOO run.
- Clarified that smoke success establishes general server health only if it does not compile the exact same Policy-LOO per-step shape and objective.
- No code or launcher changes（无代码改动）.

### Changed files

1. `develop.md`

### Validation commands and results

- The failing real run compiled a Policy-LOO graph with completion activation shape `bf16[4,4,1,1024,6912]` and required 39.21 GiB HBM versus 30.75 GiB available.
- `max_train_examples` and number of optimizer steps do not normally reduce the memory of one identically shaped jitted step; therefore an exact Policy-LOO smoke with the same micro-batch, generations, sequence lengths, mesh, and environment should reproduce the compile result.
- If only baseline or ordinary LOO smoke passed, it does not test the second vmapped policy-score gradient pass responsible for Policy-LOO peak HBM.

### Known risks / TODO

- Retrieve the exact successful smoke command and its first compiled tensor shapes before concluding that smoke and full runs are equivalent.
- Check for argument overrides, environment-variable leakage, different checkout/venv, shorter generation length, smaller micro-batch, or a different Policy/Policy-LOO method between the two runs.

---
## 2026-07-23 - Refine new-server Policy-LOO OOM diagnosis after smoke success

### Scope

- Incorporated the observation that Policy-LOO smoke tests pass on the new TPU while the full run fails, and that the same full experiment succeeds on two older TPU servers.
- No code or launcher changes（无代码改动）.

### Changed files

1. `develop.md`

### Findings

- Smoke success rules out a general TPU/JAX failure but does not establish full-shape HBM capacity unless it compiled the same `[4,4,1,1024,6912]` path with identical flags and environment.
- The full run fails at global step 0 during compilation, so the number of planned steps (691) is not itself consuming memory; the first real rollout batch is triggering a 1024-token worst-case static shape.
- If the smoke used identical nominal CLI arguments, generated completion length or padding/bucketing may still have produced a smaller compiled shape.
- If an old server demonstrably compiles the exact same shape and commit, the leading cause becomes JAX/jaxlib/libtpu/qwix/runtime/XLA configuration drift rather than faulty hardware.

### Validation status

- No server commands were executed locally. A three-server environment and effective-shape comparison remains required.

### Known risks / TODO

- Preserve the failing full-run log and compare its shape, exact invocation, commit, package versions, TPU device kind/count, and XLA-related environment variables with a successful old-server run.
- Do not treat host RAM cleanup or reboot as a primary fix: the report is a permanent compile-time HBM requirement with zero argument memory and negligible fragmentation.

---
## 2026-07-23 - Refine new-server Policy-LOO OOM diagnosis after smoke success

### Scope

- Refined the diagnosis after learning that the new TPU server passes smoke tests and the other two nominally identical servers complete full Policy-LOO training.
- Prepared a three-server fingerprint comparison covering effective command/config, repository state, Python packages, TPU topology, runtime variables, and XLA compilation inputs.
- No experiment code or launcher changes（无代码改动）.

### Changed files

1. `develop.md`

### Validation commands and results

- A Baseline or ordinary-LOO smoke only establishes basic TPU health; it does not exercise Policy-LOO's two-gradient compile graph.
- If a Policy-LOO smoke preserves micro-batch size 4, four generations, and sequence length 1024, changing only total steps should not change the first-step static compile shape. A pass/fail difference therefore indicates a hidden effective-input or environment difference.
- The supplied failing graph is unambiguously `[4,4,1,1024,6912]` and requires 39.21 GiB versus 30.75 GiB available HBM.

### Known risks / TODO

- “Installed from the same instructions” does not prove binary/runtime identity; exact package hashes, TPU runtime image, XLA/libtpu variables, repository diff, and effective launcher arguments still need comparison.
- Compilation-cache reuse can obscure whether an old server is recompiling the same executable; capture fresh logs and exact graph shapes on all servers before drawing a hardware conclusion.

---
## 2026-07-23 - Refine Policy-LOO full-run OOM diagnosis after smoke success

### Scope

- Incorporated the clarification that both Batch and Group Policy-LOO-only smoke tests passed on the new server while full training fails.
- Refined the diagnosis toward smoke/full compile-shape or execution-path differences rather than a universally unsupported method or defective TPU.
- No experiment code or launcher changes（无代码改动）.

### Changed files

1. `develop.md`

### Validation commands and results

- The failing full run compiles a worst-case-looking activation shape `bf16[4,4,1,1024,6912]` and requires 39.21 GiB HBM.
- A passing smoke only proves parity if it actually completed an actor optimizer step with the same method class, 4x4 completion batch, sequence length 1024, mesh, and dependency/runtime build.
- Because JAX specializes compiled programs by input shape, a smoke batch with shorter generated sequences can pass and a later/full batch reaching the 1024-token padded length can trigger a new, larger compilation.

### Known risks / TODO

- Verify the smoke was not training-skipped by an existing checkpoint or zero effective batches and that its log contains a completed Actor Training step plus Policy-LOO selection metrics.
- Capture effective arguments, first compiled sequence shape, TPU device kind/count, runtime build, XLA flags, commit, and dirty diff on all three servers; nominally identical installation instructions do not prove bit-for-bit runtime parity.
- If old full runs truly compiled the identical `[4,4,1,1024,6912]` graph on the same TPU topology and software builds, compare XLA dump/memory reports and environment flags before changing experiment settings.

---
## 2026-07-23 - Identify smoke/full method mismatch

### Scope

- Inspected the supplied successful smoke log and compared its method/launcher with the failing Policy-LOO-only path.
- No experiment code or launcher changes（无代码改动）.

### Changed files

1. `develop.md`

### Validation commands and results

- The smoke genuinely completed one Actor Training optimizer step and model export with exit code 0.
- Its header identifies `Method: group_policy` and `run_dbc_self_inf_group_policy.sh`, selecting `PolicySelfInfTrainer` (ordinary group DTV policy scoring).
- The failing target described by the user is `group_loo_policy_only`/`batch_loo_policy_only`, which selects `PolicyOnlySelfInfLooTrainer` through a different launcher and compiled aggregation graph.
- Therefore the supplied smoke does not establish that either LOO Policy-only method compiles on the new server.

### Known risks / TODO

- Run exact one-step smokes named `batch_loo_policy_only` and `group_loo_policy_only`, then verify the headers and selection JSONL identify LOO Policy-only rather than ordinary Policy-DTV.
- If exact-method smokes pass but full runs fail, compare generated/padded sequence shapes; if they fail with the same 1024-length HBM report, the method mismatch explains the prior apparent contradiction.

---
## 2026-07-23 - Prepare Group Policy-DTV full experiment command

### Scope

- Confirmed the successful smoke maps to `group_policy` and prepared the corresponding seed-0 full-run procedure using the existing seeded launcher.
- No experiment code or launcher changes（无代码改动）.

### Changed files

1. `develop.md`

### Validation commands and results

- Confirmed `run_seeded_full.sh group_policy 0` routes to `my_example/run_dbc_self_inf_group_policy.sh`.
- Confirmed the seeded launcher creates timestamped run/log roots and supplies isolated TensorBoard, checkpoint, merged-model, stdout, and exit-code paths.
- Confirmed no extra smoke-only arguments are needed for the full run; omitting them restores the standard 3,072-example and pre/post evaluation configuration.

### Known risks / TODO

- Verify available disk space and that no other `my_example` Python training process is active before launch.
- Monitor the first Actor step for HBM compilation success and retain the generated `nohup.log`, `exit_code`, checkpoints, model export, TensorBoard, and evaluation metadata.
- Complete seed 0 before dispatching additional seeds so the new server's full-run stability is established.

---
## 2026-07-23 - Confirm Group Policy full-run HBM failure on new TPU

### Scope

- Inspected the full `group_policy` failure after a successful one-step smoke on the same new server.
- Compared the full path with the smoke configuration and current dataset splitting/evaluation order.
- No experiment code or launcher changes（无代码改动）.

### Changed files

1. `develop.md`

### Validation commands and results

- Full pre-train evaluation completed over all 1,319 GSM8K examples before the failure.
- The first Actor step then failed at XLA compile with 39.16 GiB required versus 30.75 GiB available HBM (8.41 GiB over capacity).
- The failing graph again contains `bf16[4,4,1,1024,6912]` vmapped JVP/transpose-JVP activations and only 0.7% fragmentation.
- The earlier smoke completed one real `group_policy` Actor step but skipped pre/post evaluation and used `max_steps=1`; therefore the TPU is functional, while an execution-context or compile-shape/runtime difference remains between smoke and full.
- Current code performs pre-train evaluation with the same model before constructing the RL cluster and compiling the actor training step, making `--skip-eval-before` the smallest no-code isolation test.

### Known risks / TODO

- Compare accelerator type/device kind and HBM across old and new servers; identical source and Python package installation do not imply identical TPU hardware/runtime.
- Re-run full `group_policy` with only `--skip-eval-before`. If it succeeds, pre-evaluation leaves compilation/runtime state that causes the new TPU to cross its HBM limit; if it still fails, compare exact XLA/runtime fingerprints and smoke/full shapes.
- Skipping pre-evaluation does not change the training dataset or optimizer configuration, but the resulting artifact lacks run-local Pre Acc metadata and should use a separately recorded common base-model evaluation if reported.

---
## 2026-07-23 - Explain cross-server divergence under nominally identical setup

### Scope

- Documented why identical source/configuration and similarly installed Python environments can still produce different TPU XLA HBM outcomes across servers.
- No experiment code or launcher changes（无代码改动）.

### Changed files

1. `develop.md`

### Validation commands and results

- The observed failure is below the Python training layer: XLA compiled a 39.16 GiB program for a 30.75 GiB-per-chip target.
- The successful smoke proves the new TPU is operational, while peer-server full success makes a universal source-code failure unlikely.
- Remaining differentiators include accelerator/HBM/topology, TPU runtime and libtpu/XLA build, sharding/compiler flags, actual generated sequence shapes, and pre-evaluation-to-training executable/buffer lifetime.

### Known risks / TODO

- No memory report from a successful peer-server full compile is available, so it is not yet known whether the peer compiled the identical 1024-length graph, used different rematerialization/sharding, or had more per-chip HBM.
- If this server is revisited, capture a side-by-side runtime fingerprint and successful-server XLA shape/memory evidence before changing code or training hyperparameters.

---
## 2026-07-23 - Add server A DTV-Policy seed 5/21 one-shot queue

### Scope

- Recorded the completed Group `dtv_policy` seed-0 result and finalized the
  proposed six-method GRPO main experiment matrix.
- Added an independent one-shot server A queue for Batch/Group DTV-Policy
  seeds 5 and 21.
- No trainer, score, mask, GRPO configuration, or existing launcher changed.

### Seed-0 result and main matrix

- Group `dtv_policy` reached 731/1319 exact answers (55.4208%), 58.3776%
  partial accuracy, and 80.2881% format accuracy.
- The main matrix is Baseline, L2, Batch/Group DTV-Policy, and Batch/Group
  Policy-LOO Full, all with identical hyperparameters and matched seeds.
- Total-score DTV/LOO, keep75, and Policy-Only remain diagnostic ablations.

### Changed files

1. `my_example/run_server_a_dtv_policy_seeds_5_21.sh`
2. `develop.md`

### Queue behavior

- Runs sequentially in this order: `batch_policy/5`, `group_policy/5`,
  `batch_policy/21`, `group_policy/21`.
- Reuses `run_seeded_full.sh` without overriding experiment parameters.
- Refuses to start while another `my_example` Python task is active and stops
  at the first failed run.
- Writes PID, combined log, tab-separated run status, and final exit code under
  `logs/server_a_dtv_policy_seeds_5_21_<timestamp>/`.

### Validation commands and results

- `bash -n my_example/run_server_a_dtv_policy_seeds_5_21.sh`: passed.
- `git diff --check`: passed.
- Confirmed the queue script is executable.

### Known risks / TODO

- The queue does not skip completed runs. After a partial failure, launch only
  the remaining method/seed pairs rather than blindly restarting the queue.
- Four runs can occupy server A for roughly 48 hours and create four complete
  checkpoint/model/log artifact sets; verify disk capacity first.

---
## 2026-07-24 - Clarify preference mismatch noise in DPO versus GRPO

### Scope

- Explained whether online GRPO has a direct analogue of DPO chosen/rejected response mismatch noise.
- Distinguished preference-label corruption from GRPO reward, rollout, grouping, and prompt noise.
- No experiment code or launcher changes（无代码改动）.

### Changed files

1. `develop.md`

### Validation commands and results

- Confirmed the current GSM8K GRPO pipeline samples multiple responses online from each prompt and computes group-relative advantages from their rewards; it does not consume a fixed chosen/rejected preference pair.
- Therefore a DPO-style operation that swaps or mismatches chosen/rejected responses is not natively defined for this experiment.
- Identified the closest GRPO corruption analogues as reward corruption, response-to-prompt/group reassignment, prompt/answer corruption, and rollout-distribution changes; these test different failure modes and should not be labeled preference mismatch without a precise definition.

### Known risks / TODO

- Offline GRPO variants or GRPO implementations trained from stored rollouts can define response/group mismatch corruption, but that remains distinct from DPO preference-label mismatch.
- Any cross-algorithm noise comparison should match the corrupted semantic signal (for example reward correctness) rather than reuse the same mechanical corruption operation.

---
## 2026-07-24 - Add separate seed queues for Baseline/L2 and Batch Policy-LOO

### Scope

- Added one independent queue for Baseline and L2 seed 21.
- Added a second independent queue for Batch Policy-LOO Full seeds 5 and 21.
- Both reuse `run_seeded_full.sh`; no trainer, score, mask, hyperparameter, or
  existing method launcher was modified.

### Changed files

1. `my_example/run_baseline_l2_seed21.sh`
2. `my_example/run_batch_loo_policy_seeds_5_21.sh`
3. `develop.md`

### Queue definitions

- `run_baseline_l2_seed21.sh`: `baseline/21` followed by `l2/21`.
- `run_batch_loo_policy_seeds_5_21.sh`: `batch_loo_policy/5` followed by
  `batch_loo_policy/21`.
- Each queue rejects an already-running `my_example` Python task, executes
  sequentially, stops after the first failure, and records PID, combined log,
  status TSV, and exit code under its timestamped `logs/` directory.

### Validation commands and results

- `bash -n` passed for both new queue scripts.
- `git diff --check` passed.
- Both scripts have executable permissions.
- Static inspection confirmed the exact method/seed arrays and order.

### Known risks / TODO

- Do not launch both scripts concurrently on the same single-task TPU host.
- After a partial failure, run only the unfinished method/seed pair instead of
  restarting a queue and duplicating completed experiments.
- Check disk capacity before each queue because every run exports a full merged
  model plus checkpoints and logs.

---
## 2026-07-24 - Diagnose TPU client initialization hang on second server

### Scope

- Diagnosed a JAX TPU probe hanging in `make_tpu_client()` on the second
  server after it had previously trained successfully.
- No repository code, environment, process, service, or TPU resource was
  changed（无代码改动）.

### Evidence

- JAX imports successfully from `.venv_jax081`; the hang occurs while creating
  the TPU backend client, not while importing the package.
- The narrow process check only excluded Python commands containing
  `my_example`; it did not exclude PPO, JAX, notebook, other-user, or stale TPU
  processes.
- Root disk has 18 GiB free. This is tight for multiple exported runs but does
  not explain a TPU client initialization hang.
- The probe was manually interrupted, so backend health remains unconfirmed.

### Diagnostic order

1. Restore the intended `.venv_jax081` environment and inspect JAX/libtpu
   versions and TPU-related environment variables.
2. Inspect all users' Python/JAX/TPU processes, rather than only
   `python.*my_example`.
3. Run bounded CPU and TPU probes and inspect `/tmp/tpu_logs`.
4. Inspect TPU-related services/runtime only if no process owns the device.
5. Restart a runtime or TPU VM only after confirming no useful task is active.

### Known risks / TODO

- Do not launch a training queue until a bounded TPU probe reports four TPU
  devices.
- Do not kill processes or restart services based only on the narrow grep;
  identify PID, user, elapsed time, and command first.
- 18 GiB free may be insufficient for two complete sequential model/checkpoint
  exports; clean only explicitly verified obsolete artifacts.

---
## 2026-07-25 - Add Group Policy-LOO seeds 5/21 queue

### Scope

- Added an independent sequential queue for Group Policy-LOO Full seeds 5 and
  21, completing the queued seed coverage for both Policy-LOO scopes.
- No trainer, score, mask, retention cap, hyperparameter, or existing launcher
  was modified.

### Changed files

1. `my_example/run_group_loo_policy_seeds_5_21.sh`
2. `develop.md`

### Queue definition

- Runs `group_loo_policy/5` followed by `group_loo_policy/21`.
- Reuses `run_seeded_full.sh`, so the method remains policy-gradient scoring,
  strict LOO without the self term, Full mask, and default minimum keep 25%.
- Refuses to start while another `my_example` Python task is active, stops at
  the first failure, and records PID, combined log, status TSV, and exit code.

### Validation commands and results

- `bash -n my_example/run_group_loo_policy_seeds_5_21.sh`: passed.
- `git diff --check`: passed.
- Confirmed executable permissions and exact method/seed ordering.

### Known risks / TODO

- Do not launch Batch and Group Policy-LOO queues concurrently on the same
  single-task TPU host.
- After a partial failure, launch only the unfinished seed rather than
  restarting and duplicating the completed run.

---
## 2026-07-25 - Design DPO-aligned mismatch noise for online GRPO

### Scope

- Mapped the existing DPO corruption (cross-prompt response mismatch plus chosen/rejected reversal at 20% and 40%) to a principled online-GRPO corruption design.
- Recommended corrupting response-to-reward assignment at the prompt-group level while preserving on-policy rollouts, response log-probabilities, prompts, and clean evaluation.
- No experiment code or launcher changes（无代码改动）.

### Changed files

1. `develop.md`

### Validation commands and results

- In DPO, the corrupted unit is one preference pair; the corresponding GRPO unit should be one prompt response-group rather than an individual token or arbitrary completion count.
- A within-group reward derangement preserves the prompt, sampled completions, reward multiset, group mean/std, batch shapes, and GRPO normalization while assigning each completion another completion's quality signal.
- Reversing reward ranks within selected groups is the closest multi-response analogue of swapping chosen and rejected labels.
- Clean GSM8K evaluation remains unchanged and should use the correct answers/reward computation.

### Known risks / TODO

- Literal cross-prompt completion replacement would make the data off-policy for the destination prompt unless likelihoods and the training formulation are redesigned; it should not be used as the primary online-GRPO noise condition.
- If a cross-prompt component is required, foreign reward-vector assignment can be a secondary ablation, but it changes more than label assignment and is less controlled than within-group derangement/rank reversal.
- Noise masks, permutations, and seeds must be fixed and shared across all compared GRPO methods, and corruption must occur before group-relative advantage normalization.

---
## 2026-07-25 - Assess additive Reward Rank Reversal implementation complexity

### Scope

- Statistically inspected the current GSM8K data, rollout, reward, advantage, trainer-selection, and launcher paths under a strict no-change-to-existing-flow requirement.
- Evaluated an additive 20%/40% group-level Reward Rank Reversal design without implementing it.
- No experiment code or launcher changes（无代码改动）.

### Changed files

1. `develop.md`

### Validation commands and results

- `my_example/data.py` emits only prompt/question/answer records; responses do not exist until online rollout inside `GRPOLearner._generate_and_compute_advantage`.
- Total rewards are computed immediately before the registered group-relative advantage estimator, so rank reversal must occur at that boundary; a standalone replacement data loader cannot implement it by itself.
- An additive learner subclass can preserve prompts, completions, log-probabilities, reward values, batch shapes, GRPO loss, and every existing DBC trainer while reversing only selected training-group reward assignments before advantage normalization.
- Existing clean launchers can remain byte-for-byte untouched by using separate noise entrypoints and launchers; this raises integration duplication but isolates clean behavior completely.

### Complexity assessment

- Core corruption logic: low complexity (group reshape, deterministic group mask, stable rank reversal, train-only guard).
- Reproducible exact-ratio selection, clean/corrupted metrics, checkpoint-resume stability, and all-method launcher integration: medium complexity.
- Strict new-files-only implementation: medium overall, approximately 5-8 new files, 250-450 implementation lines, and 150-300 test lines depending on whether exact dataset-level ratios and JSONL auditing are required.
- Allowing small opt-in branches in existing builder/seeded launcher would reduce duplication, but does not satisfy the strongest interpretation of keeping all current files untouched.

### Known risks / TODO

- Decide whether 20%/40% means exact dataset-level group counts or deterministic Bernoulli rates; exact counts require a stable manifest/preselection step.
- Tied/all-equal reward groups can make rank reversal partially or fully ineffective, so realized effective corruption must be logged separately from selected-group rate.
- Corruption must apply only in TRAIN mode and before advantage normalization; pre/post evaluation must remain clean.
- A new-file-only entrypoint that injects a noisy trainer builder is isolated but more brittle than a small explicit opt-in branch, so it needs an integration test proving every existing method still selects the same trainer.

---
## 2026-07-25 - Refine minimal Reward Rank Reversal design

### Scope

- Refined the design after clarifying that existing files may receive an opt-in import/routing branch, provided every current clean launcher and clean function path remains behaviorally unchanged.
- Adopted deterministic approximate prompt-group selection rather than an exact-ratio manifest and minimized the proposed file count.
- No experiment code or launcher changes（无代码改动）.

### Proposed minimal architecture (not implemented)

- Add one `my_example/reward_rank_noise.py` containing stable prompt hashing, group rank reversal, environment parsing, the opt-in GRPO learner subclass, and noise audit metrics.
- Add one `my_example/run_reward_rank_noise.sh` wrapper that sets noise-only environment variables and delegates to the unchanged `run_seeded_full.sh METHOD SEED` path.
- Add one focused `tests/my_example/reward_rank_noise_test.py`.
- Modify only `my_example/train.py` with a lazy opt-in builder branch; when the noise environment is absent or fraction is zero, instantiate the existing `GRPOLearner` exactly as today.
- Do not add or change the existing Python CLI, `RLTrainingConfig`, clean launchers, method launchers, DBC trainers, reward functions, or evaluation code.

### Reproducibility contract

- Compute a stable uniform score from `SHA-256(schema_version, noise_seed, canonical_question_or_prompt)` and select a training group when the score is below the configured fraction.
- Use the same noise seed for all methods at a given experiment seed; use one score with thresholds 0.2 and 0.4 so the 20% selected prompt set is a subset of the 40% set.
- Apply corruption only in TRAIN mode, after summed clean rewards and before group-relative advantage normalization; evaluation remains clean.
- Across methods, prompt selection and reversal rules remain identical. Exact generated responses/rewards cannot remain identical after methods make different policy updates; enforcing identical rollouts would convert the experiment toward an offline/frozen-rollout design.

### Complexity assessment

- Revised complexity: low-to-medium, approximately one small existing-file routing edit, two new runtime files, one new test file, 150-250 implementation lines, and 120-200 test lines.
- No additional TPU-heavy computation or shape change is expected; corruption is host-side reward-array permutation.

### Known risks / TODO

- Rank reversal is ineffective for all-equal reward groups and partially ineffective under ties; log selected-group rate, effective-group rate, and changed-completion rate separately.
- Decide whether training `rewards/sum` should represent clean diagnostic reward or corrupted optimization reward; recommended logging is corrupted `rewards/sum` plus explicit `rewards/clean_sum` and noise metrics.
- Use stable cryptographic hashing, not Python `hash()`, and avoid mutable RNG state so asynchronous loading and checkpoint resume do not change prompt selection.

---
## 2026-07-25 - Reconfirm the six-method GRPO experiment scope and semantics

### Scope

- Re-inspected the implemented trainer formulas, policy/total loss split, routing, launchers, and focused unit tests for the six methods now declared in scope: Baseline, L2 Outlier, DTV Policy Batch/Group, and DTV LOO Policy Batch/Group.
- No experiment code or launcher changes（无代码改动）.

### Confirmed method contract

- `baseline`: standard GRPO update over every completion.
- `l2`: score by per-completion full-objective gradient L2 norm; drop norms above mean plus 3 standard deviations; update with the kept full gradients.
- `batch_policy` / `group_policy`: compute ordinary DTV scores from KL-free policy-objective gradients, including each sample's self term in the batch/group mean; threshold at score >= 0; update with the masked full configured GRPO gradients.
- `batch_loo_policy` / `group_loo_policy`: compute policy-gradient score `g_i dot mean(g_j, j != i)` over the full completion batch or within each prompt's generation group; update with the masked full configured GRPO gradients.
- Policy scoring is wired by cloning the GRPO algorithm config with `beta=0.0`; the regular update loss retains the configured beta.

### Important qualifications

- LOO uses a default minimum keep fraction of 0.25. If fewer than that many scores are nonnegative, the highest-scoring quarter is retained, including negative scores when necessary; Group applies this cap independently within each prompt group.
- “Full masking” removes a dropped completion's own total-objective gradient contribution (policy plus KL) and averages retained gradients by the number kept. It does not undo that completion's earlier contribution to group reward mean/std and GRPO advantage normalization.
- With the current 4 prompts x 4 generations setup, Batch scope scores across 16 completion gradients; Group scope scores separately across each contiguous group of 4 completions.
- Existing Policy-only mask-application variants and total-loss DTV/LOO variants exist in the repository but are not part of the newly fixed six-method experiment scope.

### Validation commands and results

- Static implementation and focused test inspection confirmed the formulas and distinct policy-score/full-update behavior.
- Focused tests could not be executed in the local host environment: `python` is unavailable and `/usr/local/bin/python3` does not have `pytest`. Run them in `.venv_jax081` on a configured TPU worker if runtime reconfirmation is required.

### Known risks / TODO

- The future mismatch implementation and launcher should expose only these six method aliases for the stated experiment matrix, even though the general seeded launcher supports additional historical variants.
- Noise must be applied before advantage computation so all six methods receive the corresponding corrupted training gradients, while clean evaluation remains unchanged.

---
## 2026-07-25 - Implement opt-in GRPO Reward Rank Reversal noise

### Scope

- Added deterministic prompt-group Reward Rank Reversal for online GRPO training.
- Preserved the existing clean path: when `TUNIX_REWARD_RANK_NOISE_FRACTION` is absent or `0`, `build_trainer` still instantiates the original `GRPOLearner`.
- Added a sequential seed suite covering exactly Baseline, L2 Outlier, DTV Policy Group/Batch, and DTV LOO Policy Group/Batch.
- Did not change `RLTrainingConfig`, the Python CLI, existing method launchers, DBC trainer implementations, reward functions, or evaluation behavior.

### Modified files

- `my_example/reward_rank_noise.py` (new): environment parsing, SHA-256 prompt selection, reward-rank reversal, TRAIN-only learner subclass, and audit metrics.
- `my_example/run_reward_rank_noise_suite.sh` (new): sequential six-method launcher for one seed and one noise fraction.
- `my_example/train.py`: small opt-in learner-selection branch.
- `my_example/run_seeded_full.sh`: noise-only run-name suffix and configuration header; clean run naming remains unchanged.
- `tests/my_example/reward_rank_noise_test.py` (new): deterministic selection, nested 20%/40% sets, rank reversal, tie handling, input validation, and TRAIN/EVAL isolation tests.
- `develop.md`: this development record.

### Behavior and reproducibility

- Select a prompt group when its stable SHA-256 score under `(schema, noise_seed, prompt)` is below the configured fraction. The realized ratio is deterministic and approximate.
- With the same noise seed, every method uses the same prompt-selection rule, and the 20% selected set is a subset of the 40% set.
- Reverse the assignment of the observed summed reward values inside each selected generation group. The reward multiset, group mean, and group standard deviation are preserved, while completion-to-reward assignments are reversed.
- Corruption is returned only from TRAIN reward computation and therefore occurs before GRPO advantage normalization. EVAL returns the clean rewards.
- Existing `rewards/sum` remains the clean reward metric emitted by the base learner for compatibility. Added `rewards/clean_sum`, `rewards/corrupted_sum`, configured/selected/effective group rates, changed-completion rate, and mean absolute reward-assignment delta.

### Validation commands and results

- `python3 -m py_compile my_example/reward_rank_noise.py my_example/train.py tests/my_example/reward_rank_noise_test.py`: passed.
- `bash -n my_example/run_reward_rank_noise_suite.sh my_example/run_seeded_full.sh`: passed.
- `git diff --check`: passed.
- Independent SHA-256 selection check: seed 0 selected 194/1000 prompts at 20% and 396/1000 at 40%; the 20% set was a subset of the 40% set.
- Runtime unit tests were not executable on the Mac host because its `python3` environment does not contain `pytest` or the TPU/JAX project dependencies. Run the focused test in `.venv_jax081` on the TPU worker before the full suite.

### Known risks / TODO

- Selected groups with tied or all-equal rewards can be partially or completely unchanged; use the effective-group and changed-completion metrics when reporting realized corruption.
- Different methods share deterministic prompt selection but cannot be guaranteed to generate identical online completions after their policies diverge.
- Run a one-step TPU smoke suite before the full seed0 20% and 40% experiments.

---
## 2026-07-28 - Fix three-seed audit execution and embedded Python syntax

### Scope

- Fixed `scripts/grpo_three_seed_audit.sh` after its first server execution
  failed.
- No training method, trainer, score, mask, dataset, or experiment result was
  changed.

### Root causes and fixes

- The script lacked a Bash shebang and was invoked with `sh`, where `source`
  is unavailable. Added `#!/usr/bin/env bash` and strict shell mode.
- Multiline conditional expressions were embedded directly inside f-strings,
  producing an unterminated-string `SyntaxError` on Python 3.11. Computed the
  filter and keep percentages before formatting them.
- Strict shell mode now stops immediately if the embedded Python audit fails,
  rather than printing misleading `Wrote` messages for missing output files.

### Validation commands and results

- `bash -n scripts/grpo_three_seed_audit.sh`: passed.
- Extracted embedded Python compiled successfully with `compile(..., "exec")`.
- `git diff --check`: passed.
- Confirmed executable permissions.

### Known risks / TODO

- Run the script as `bash scripts/grpo_three_seed_audit.sh` or execute it
  directly; do not run it as `sh ...`.
- Full data validation still requires the server logs and TensorBoard package.

---
## 2026-07-28 - Summarize six methods as mean plus one standard deviation

### Scope

- Calculated three-seed mean ± one sample standard deviation (`ddof=1`) for
  the six finalized clean GSM8K methods.
- Metrics include pre/post exact accuracy, improvement, correct count,
  partial accuracy, and format accuracy.
- No repository code, script, configuration, or experiment artifact was
  changed（无代码改动）.

### Validation

- Used all 18 CSV rows: six methods × seeds 0, 5, and 21.
- Confirmed all run exit codes are zero and the audit reports `COMPLETE`.
- Cross-checked calculated post-accuracy means/SDs against the generated audit
  output.

### Statistical convention

- Standard deviations are sample SDs across the three matched seeds
  (`statistics.stdev`, `ddof=1`).
- Correct is summarized as the mean ± SD of each seed's correct count, with
  the common evaluation denominator 1319.

---
## 2026-07-28 - Explain identical pre-training accuracy across seeds

### Scope

- Verified why all 18 clean GSM8K runs report the same pre-training result
  (623/1319, 47.2328%).
- No repository code, script, configuration, or experiment artifact was
  changed（无代码改动）.

### Findings

- Every run evaluates the same downloaded base Gemma model and untrained LoRA
  policy before constructing the trainer or performing an optimizer update.
- Pre-evaluation uses greedy generation (`temperature=None`, `top_k=1`) and
  `evaluate()` passes the deterministic generation seed `p`; with one
  evaluation pass this is always seed 0, independent of experiment seed.
- Experiment seed controls dataset shuffle (`42 + seed`) and the training
  rollout PRNG key. Those differences affect training, not the initial model.
- The test dataset is shuffled, but all 1319 test examples are evaluated, so
  changing order cannot change aggregate correct/partial/format counts.

### Statistical implication

- A pre-accuracy sample SD of zero is expected for this controlled design.
- Because every run subtracts the same pre value, Delta has the same SD as
  Post Acc.
- Different post-training metrics and filtering rates confirm that experiment
  seeds are active during training.

---
## 2026-07-28 - Assess conference suitability of deterministic pre-evaluation

### Scope

- Assessed whether the fixed deterministic pre-training evaluation and
  three-seed matched experimental design are suitable for a top-tier ML
  conference submission.
- No repository code, script, configuration, or experiment artifact was
  changed（无代码改动）.

### Conclusion

- Identical pre-training accuracy is valid because every run starts from the
  same checkpoint and uses deterministic full-test-set evaluation.
- The main claims must rely on post-training matched-seed comparisons, clearly
  defined uncertainty, complete hyperparameter/seed disclosure, and avoidance
  of test-set-driven method selection.
- Three seeds are defensible for an initial/full-cost LLM study but relatively
  weak for a narrow sub-one-point superiority claim; five matched seeds or a
  paired uncertainty analysis is preferable.

### Known risks / TODO

- Current DTV-Policy Batch versus L2 mean gap is 0.9351 percentage points over
  three seeds. Do not claim statistically established superiority from
  overlapping mean ± SD intervals alone.
- Method development used observed GSM8K test outcomes; the final paper should
  disclose the development protocol and validate the frozen method on
  additional tasks or a held-out development benchmark.

---
## 2026-07-28 - Clarify held-out validation after GSM8K-guided development

### Scope

- Clarified how to address test-set adaptation after using GSM8K results to
  compare and refine GRPO DTV variants.
- No repository code, script, configuration, or experiment artifact was
  changed（无代码改动）.

### Recommendation

- Treat the current GSM8K study as method development and mechanism analysis.
- Freeze the selected method, hyperparameters, filtering rule, and reporting
  protocol before evaluating on a previously unused confirmation benchmark.
- Do not tune again on the confirmation benchmark; otherwise it becomes a
  second development set and a third held-out test is required.

### Alternatives

- If additional full training is infeasible, create a validation split from
  training data for method selection and reserve the official test set for the
  frozen comparison, though prior repeated official-test inspection cannot be
  retroactively undone.
- Cross-algorithm DPO/PPO evidence strengthens breadth but does not fully
  replace a held-out GRPO confirmation task for a GRPO-specific claim.

---
## 2026-07-28 - Summarize preliminary reward-rank-reversal results

### Scope

- Organized preliminary mismatch20 and mismatch40 GSM8K results into
  per-seed and available-seed aggregate metric tables.
- Analyzed the results against the implemented prompt-group reward rank
  reversal mechanism.
- No repository code, script, configuration, or experiment artifact was
  changed（无代码改动）.

### Coverage

- mismatch20: seed 0 for all six methods; seed 5 for five methods, with
  Baseline seed 5 still missing.
- mismatch40: seed 0 only for all six methods.

### Main observations

- At mismatch20, Batch DTV-Policy is stable across seeds 0 and 5
  (55.6861 ± 0.3753 exact accuracy); Batch Policy-LOO is close
  (55.4587 ± 0.9114) but has highly variable format accuracy.
- mismatch20 L2 seed 5 collapses to 3.2600% despite seed 0 reaching 54.6626%;
  this must be audited as a possible seed-specific optimization collapse and
  not treated as ordinary variance.
- At mismatch40 seed 0, Group Policy-LOO is best (52.9947%), followed by Group
  DTV-Policy (50.6444%), while both Batch directional methods collapse.

### Mechanistic caveat

- The implementation does not negate rewards. For deterministically selected
  prompt groups, it preserves the reward multiset but reassigns ascending
  values to samples in descending rank, so best and worst completions exchange
  reward assignments.
- Because corruption is prompt-group-local, Group filtering is structurally
  aligned with the corruption unit; the mismatch40 seed-0 result is consistent
  with this hypothesis but requires additional seeds.

### Known risks / TODO

- Complete mismatch20 Baseline seed 5 before computing fair paired
  improvements over Baseline.
- Audit L2 seed 5 for exit code, 691 optimizer steps, fresh checkpoint path,
  actual selected/effective/changed noise fractions, filtering rate, and
  nonfinite/gradient anomalies.
- mismatch40 needs matched seeds 5 and 21 before making robustness claims.

---
## 2026-07-29 - Select one DTV scope and plan random/reward filter controls

### Scope

- Assessed whether Batch or Group Policy-DTV should remain after removing the
  L2 outlier comparator and adding Random Filter 10/20% and Reward Filter
  10/20% controls.
- No repository code, script, configuration, or experiment artifact was
  changed（无代码改动）.

### Evidence

- Clean three-seed Post Acc: Batch 55.9768 ± 0.3502; Group
  55.0670 ± 0.8177.
- mismatch20 two-seed Post Acc: Batch 55.6861 ± 0.3753; Group
  54.4731 ± 1.7691.
- mismatch40 seed 0: Batch 26.7627; Group 50.6444.
- Group remains above Baseline in every currently observed clean/noisy
  condition, whereas Batch collapses under mismatch40 seed 0.

### Recommendation

- For a reward-noise robustness paper, retain Group Policy-DTV because its
  scope matches the prompt-group unit where rank reversal is applied and its
  worst-case behavior is substantially stronger.
- Treat the decision as provisional until at least mismatch40 seed 5 is
  available; mismatch40 currently has only one seed.

### Comparator design constraints

- Implement one parameterized Random Filter and one parameterized Reward
  Filter, with 0.10/0.20 ratios supplied at launch rather than duplicating
  trainer logic.
- Reward filtering under mismatch must use the reward visible to the learner
  after corruption; using the hidden clean reward would be an unfair oracle.
- Keep tensor shapes static, apply Full masks, renormalize by retained samples,
  use matched seeds, and log configured and realized filter fractions.

### Known risks / TODO

- With four completions per prompt, exact 10% or 20% per-group filtering is not
  directly representable; the filtering population and rounding/stochastic
  policy must be specified before implementation.
- Fixed 10/20% controls filter much more than clean Policy-DTV (~1.5% Group),
  so report actual rates and consider a rate-matched control in the appendix.

---
## 2026-07-29 - Restate current DTV and DTV-LOO filtering rules

### Scope

- Restated the Batch/Group selection rules for current Policy-score DTV and
  Policy-LOO Full methods from the established experiment design.
- No repository code, script, configuration, or experiment artifact was
  changed（无代码改动）.

### Rules

- Batch DTV compares each policy gradient with the full 16-completion batch
  mean, including the sample's own gradient.
- Group DTV compares against the four-completion same-prompt mean, including
  self.
- Batch LOO compares against the other 15 completion gradients.
- Group LOO compares against the other three completions from the same prompt.
- Scores below zero are filtered. Policy gradients define the mask, while the
  mask is applied to the full Policy+KL update.
- LOO uses a default 25% minimum-retention cap; Group applies it independently
  per prompt and restores negative scores closest to zero first. Ordinary DTV
  has no minimum-retention cap.

---
## 2026-07-29 - Clarify filtering relative to GRPO group reward statistics

### Scope

- Clarified the established execution order between GRPO group reward
  normalization and DTV/LOO gradient masking.
- No repository code, script, configuration, or experiment artifact was
  changed（无代码改动）.

### Execution order

1. Generate all completions for every prompt group.
2. Score every completion and compute group reward mean/std and advantages
   using the complete group.
3. Build per-completion policy/total losses and gradients from those fixed
   advantages.
4. Compute Batch or Group DTV/LOO scores once using all relevant gradients.
5. Apply the resulting fixed-shape mask only when aggregating the optimizer
   update.

### Consequences

- Filtered completions still influence the reward mean/std and therefore the
  advantages assigned to the other completions in their prompt group.
- Under Full masking, the filtered completion's own Policy and KL gradient
  contribution is removed from the optimizer update.
- Advantages and DTV scores are not recomputed after masking; this avoids a
  circular filter/re-normalize loop and preserves static JAX/TPU shapes.

---
## 2026-07-31：AIME 复用 GSM8K DTV/固定过滤实验的只读评估

- 改动范围：仅静态盘点 GSM8K 分支中 Policy-DTV、Policy-DTV-LOO、random/reward fixed filter 的实现、测试和启动脚本，形成 AIME Agentic/vLLM 分支迁移建议。
- 修改文件：`develop.md`（按项目记录要求追加本条）；无 Python、Shell 或训练逻辑改动。
- 验证命令：使用 `rg` 查询 trainer、learner、cluster 和 `my_example` 启动脚本中的方法入口、配置字段及调用关系；未运行训练或测试。
- 结果：确认新 trainer 文件可作为移植来源；`tunix/rl/rl_cluster.py`、learner 和启动入口只能在 AIME 代码上逐段合并，不能用 GSM8K 版本整文件覆盖。
- 已知风险/待办：AIME 使用 Agentic GRPO、分布式 vLLM 和不同的 `TrainExample`/trainer 调用契约；迁移前应在 AIME 项目中先建立接口对照和最小单元测试。
## 2026-08-01：AIME Policy-DTV 迁移文件清单复核

- 改动范围：只读复核 GSM8K 中 Policy-DTV、Policy-DTV-LOO、random/reward、seed、clean/mismatch 与训练入口相关文件，并整理 AIME 开发清单；明确排除所有 non-policy DTV score 方案。
- 修改文件：`develop.md`（按项目记录要求追加本条）；无 Python、Shell 或训练逻辑改动。
- 验证命令：使用 `rg --files`、`rg` 和 `git show --name-only` 核对相关实现、测试、入口脚本及历史提交文件范围。
- 结果：确认核心迁移不仅包含四种 Policy-DTV scope 和 fixed filter，还包括 learner/cluster 接线、seed、decision logs、结果命名、测试及 baseline 对照；AIME 主实验暂不迁移 mismatch。
- 已知风险/待办：AIME 的 Agentic GRPO/vLLM 接口不同，公共文件必须逐段适配；reward filter 当前 GSM8K 实现使用 advantage 排序，AIME 开发前需固定实验定义。
## 2026-08-01：新增 AIME Policy-DTV 迁移源码参考清单

- 改动范围：整理当前 GSM8K 已实现的 Policy-DTV、Policy-DTV-LOO、random/reward、seed、clean/mismatch、训练入口和测试文件，供 AIME `for_GRPO_vLLM` 新项目直接参考。
- 修改文件：新增 `AIME_POLICY_METHOD_PORT_REFERENCE.md`；更新 `develop.md`。无 Python、Shell 或训练逻辑改动。
- 验证命令与结果：使用 `git show --name-only` 核对功能提交 `bedb18c`、`8b5396f`、`db67150`、`2d13863`、`86445a5`、`66659ad`、`8e119d8` 的实际文件范围；清单与提交记录一致。
- 已知风险/待办：AIME 为 Agentic GRPO + distributed vLLM，公共 learner/cluster/CLI 文件只能逐段适配；不能用 GSM8K 文件整文件覆盖。

## 2026-08-03：确定 Clean 五 Seed 补充方案

- 改动范围：将 Clean 主实验的五个 matched seeds 固定为 `0, 5, 13, 21, 42`；建议按单个 seed、三个方法顺序运行，以便在两个 seed 之间核验并释放模型空间。
- 修改文件：仅更新 `develop.md`；无代码改动。
- 验证命令与结果：未启动训练；确认现有 suite 支持 `--seeds`、`--mismatch`、`--methods` 参数。
- 已知风险/待办：所有后续 Baseline、DTV、Random、Reward 方法必须复用相同 seed 集；删除模型/checkpoint 前必须确认训练成功且结果日志完整。

## 2026-08-04：核对 Reward Filter 与 DTV Scope 的当前实现

- 改动范围：定点核对 Group/Batch DTV、Group/Batch Reward Filter 和 LOO 的公式、排序范围及 Full-mask 更新流程。
- 修改文件：仅更新 `develop.md`；无代码改动。
- 验证命令与结果：确认 Reward Filter 使用完整 prompt group 计算得到的 observed advantage；Group scope 独立对每组 Bottom-K，Batch scope 对当前训练 batch 全体 advantage Bottom-K；LOO 仅改变 DTV 参考梯度，不参与 Reward Filter。
- 已知风险/待办：固定比例使用随机舍入，因此单步实际过滤数可波动，但长期期望比例等于配置值。

## 2026-08-23：确认 Reward Filter 与 DTV Scope 的关系

- 改动范围：确认当前 Reward Filter 使用完整 prompt group 计算的 observed advantage，并分别在 Group 或 Batch 范围内执行固定期望比例的 Bottom-K；DTV-Loo 仅改变梯度参考方向，不影响 Reward Filter。
- 修改文件：仅更新 `develop.md`；无代码改动。
- 验证命令与结果：复用 2026-08-04 已完成的定点代码核对结果，本轮未重新搜索或执行训练。
- 已知风险/待办：Group 固定比例因每组仅四个 completion 而采用随机舍入，单组实际比例会离散波动。

## 2026-08-16：GRPO/GSM8K 论文资料的代码与结果证据核对

- 改动范围：只读核对 GSM8K 最终训练入口、配置、数据/评估协议、Policy-DTV/Policy-DTV-LOO、Random/Reward fixed filter 与 clean/mismatch 实现，并盘点本地可用结果证据；无训练代码或脚本改动（无代码改动）。
- 修改文件：`develop.md`。
- 验证命令与结果：使用 `rg`、`sed`、`find` 检查 `my_example/`、`tunix/rl/`、`scripts/grpo_three_seed_audit.sh`、`develop.md` 及 AIME 姐妹工作区；确认当前 GSM8K 实际入口为 Gemma-3-1B-IT、4 prompts × 4 completions、691 updates、beta 0.08、Policy-score/Full-mask 主方法路径；确认 filtering unit 是单条 completion gradient，Group 仅定义打分参照集。
- 结果证据：本地无 `logs/`、`runs/` 或服务器导出的 raw CSV/JSON/TensorBoard/figure artifacts；仅 `develop.md` 保留部分已接受的 seed-0、clean three-seed aggregate 和 preliminary mismatch 摘要，因此不将未保存的 raw 表、显著性、convergence 图或 timing 结论补猜为论文事实。
- 已知风险/待办：论文冻结前需从服务器导出最终 5-seed clean/mismatch 的 raw `eval_accuracy_meta.json`、selection JSONL、TensorBoard scalars 与作图产物；当前本地证据不足以确认最终实际跑齐的 Random/Reward ratios、显著性、fidelity/convergence 命名或当前 AIME 方法结果。

## 2026-08-16：新增 GRPO/GSM8K 论文实验交接文档

- 改动范围：将已核对的 GRPO setup、GSM8K 数据/评估协议、DTV/LOO/fixed-filter/mismatch 实现、可用历史结果和缺失资料整理为独立 Markdown 交接文档；无训练代码或脚本改动。
- 修改文件：新增 `GRPO_GSM8K_PAPER_HANDOFF.md`；更新 `develop.md`。
- 验证命令与结果：运行 `git diff --check`，并检查文档标题、主要章节和源文件列表；Markdown 文档已生成。
- 已知风险/待办：文档中的数值部分仍受本地缺少服务器 raw logs/results/figures 限制；收到最终五-seed 原始产物后需再更新结果表、显著性、convergence 和 AIME 章节。

## 2026-08-22：评估 GSM8K Group Policy-DTV-LOO JSONL 的 self/cross 作图可行性

- 改动范围：只读审计用户提供的 DPO 诊断绘图脚本和一份 GSM8K Group Policy-DTV-LOO selection JSONL，评估是否能在不重跑梯度的前提下生成 DTV self/cross 分解、冲突样本和 filtering-region 图；无训练代码、脚本或绘图文件改动（无代码改动）。
- 修改文件：`develop.md`。
- 验证命令与结果：使用 Python 标准库逐行解析 `selfinf-group_loo_policy__grpo_20260803_234541__selection.jsonl`；确认 691 条记录对应 steps 1--691，每步 16 个样本，group/generation indices 严格为 4 prompts x 4 completions，元数据为 `scope=group`、`num_generations=4`、`min_keep_fraction=0.25`、`score_objective=policy`；所有必要数组长度正确，无 NaN/Inf，threshold/cap masks 与公式一致。
- 数据结论：JSONL 直接包含 `raw_self`、`raw_cross_sum`、standard self/cross/DTV score、strict LOO score、threshold mask 和 cap 后 final mask，足以支持 DPO 图 01/03/04 的 GRPO 版本并可额外生成 02 drop-ratio 图。当前文件不包含 advantage/reward，因此不支持 advantage-conditioned 分层或相关性图；但这不阻塞原三张 self-protection 图。
- 已知风险/待办：附件只有一个 seed，最终 5-seed 图需其余四份同 schema JSONL 及明确 seed/path 映射；GRPO self term 有极大尖峰（单个样本最大约 `1.57e7`），不能直接复用 DPO 的固定 y 轴，需在不改变原始统计口径的前提下明确 robust display/inset 方案；主图的 DTV-LOO decision region 建议使用 raw threshold mask，将 25% cap 后 actual mask 单独报告，避免与 `cross=0` 理论边界混淆。

## 2026-08-22：新增 GSM8K GRPO DTV self/cross 五-seed 绘图脚本

- 改动范围：根据用户确认的方案，新增一个仅面向 GSM8K Group Policy-DTV-LOO selection JSONL 的绘图脚本；直接接收五份 JSONL 路径，不读取或分析 advantage/reward，不修改训练实现。
- 修改文件：新增 `scripts/plot_grpo_dtv_storyline_diagnostics.py`；更新 `develop.md`。
- 实现要点：使用 `standard_self_term`、`standard_cross_term` 和二者之和构造可加的 DTV decomposition；DTV-LOO 决策使用 raw `loo_score >= 0`，不使用 cap 后 final mask；01/04 的 mean 和 sample std 使用全量原始数值；03 scatter 仅在显示层按中心分位数自动设置横纵轴，不影响任何统计或 CSV。
- 输出：生成风格与 DPO 图一致的 01 score decomposition、02 drop-ratio、03 decision-region scatter、04 self-protected-conflict mean/std PNG/PDF，并输出 samples、per-seed-step、five-seed per-step、conflict 和 overall summary CSV 以及 input validation JSON。
- 验证命令与结果：`python3 -m py_compile scripts/plot_grpo_dtv_storyline_diagnostics.py` 通过；`git diff --check` 通过；脚本已设为可执行。当前本地 Python 缺少 NumPy，未伪造五份输入运行绘图；最终五-seed 验证需在服务器使用五份真实 JSONL 执行。
- 已知风险/待办：当前本地 Python 环境未安装 NumPy/Pandas/Matplotlib，因此本地只能执行语法/静态验证；服务器 DPO 环境需包含这三个已有作图依赖。用户提供的单 seed JSONL 实际记录了 cap 触发，但本脚本按理论决策边界要求明确忽略 final cap mask。

## 2026-08-22：诊断 GRPO 五-seed 绘图启动路径错误

- 改动范围：只读诊断服务器上 `plot_grpo_dtv_storyline_diagnostics.py` 的 `FileNotFoundError`；无代码或脚本改动（无代码改动）。
- 修改文件：`develop.md`。
- 验证与结果：对照 `run_seeded_full.sh` 和各 method launcher 的输出结构，确认 selection JSONL 存放在 `results/` 而不是 `result/`；用户命令中 `JSON21` 误指 seed42 目录，`JSON42` 误指 seed5 目录，两者目录 seed 与文件 timestamp 也不一致。
- 已知风险/待办：应先用 `find` 在每个明确 run directory 内解析唯一 `*selection.jsonl`，逐个执行 `test -f` 后再绘图；当前五份数据均为 `mismatch0p2`，图标题与输出目录不应标为 Clean。

## 2026-08-22：改善 GRPO DTV storyline 图的异常值与密集 step 显示

- 改动范围：仅调整 GSM8K GRPO DTV 诊断图的显示层，不改变 self/cross/DTV 的全量均值、标准差、decision 分类或 CSV 数据。
- 修改文件：`scripts/plot_grpo_dtv_storyline_diagnostics.py`；更新 `develop.md`。
- 实现要点：01/04 默认固定 score y 轴为 `[-10, 30]`，极端值仍参与 mean/std 但在图外裁切；03 默认固定 x 轴 `[-45, 90]`、y 轴 `[0, 500]` 并使用稀疏刻度；02 默认将相邻 20 个 training steps 的 drop ratio 平均为一个 stacked bar，降低 691 根细线造成的视觉噪声。以上范围和 bin size 均可由 CLI 覆盖；旧 `--scatter-quantile` 参数保留兼容但不再控制坐标。
- 验证命令与结果：`python3 -m py_compile scripts/plot_grpo_dtv_storyline_diagnostics.py` 与 `git diff --check` 均通过；本机直接执行 `--help` 因未安装 Matplotlib 而停止，未进行本地渲染。
- 单 seed 辅助核对：对现有 691-step JSONL 用标准库重新统计 raw threshold decisions，共 11,056 completions，其中 both-keep 78.98%、DTV-only keep 19.26%、both-drop 1.76%、LOO-only keep 0%；这说明该 seed 上 DTV 与 LOO 的主要差异同时包含显著的 retention-rate 差异，不能只凭 self-term 大小推断最终 accuracy 原因。
- 已知风险/待办：本地环境仍缺少 NumPy/Pandas/Matplotlib，无法用五份服务器 JSONL 完成渲染验收；固定坐标之外的点仅从图面裁切，仍完整保留在统计和导出文件中。

## 2026-08-22：拆分 GRPO mean/std 坐标并增加显示平滑

- 改动范围：继续改善 GSM8K GRPO DTV 诊断图的显示控制，并静态复核五-seed std 聚合口径；不改变原始 score、raw threshold decision 或 CSV 数据。
- 修改文件：`scripts/plot_grpo_dtv_storyline_diagnostics.py`；更新 `develop.md`。
- 实现要点：decision 图横纵刻度改由 Matplotlib 根据任意 CLI axis limits 自动生成；drop-ratio y 轴固定为 `[0, 0.4]`；01 decomposition 和 04 conflict 分别使用 `--decomposition-y-limits` 与 `--conflict-y-limits`，旧 `--score-y-limits` 仅作为兼容 alias；新增 `--smooth-window`，默认 1 保留单步曲线，2 以上仅对绘图 mean/std 作 centered rolling average，raw CSV 不变。
- std 核对：01 先在每个 seed/step 内对 16 completions 求 mean，再对同一 step 的五个 seed means 求 sample std，口径正确；04 仅对当步实际存在 self-protected conflict 的 seeds 求 std，因此 `seeds_with_conflicts` 随 step 变化，不能解读为每一步固定五-seed uncertainty。
- 验证命令与结果：运行 `python3 -m py_compile scripts/plot_grpo_dtv_storyline_diagnostics.py` 与 `git diff --check`。
- 已知风险/待办：平滑是展示层处理，不应用于显著性或数值报告；极端 self-term 仍进入原始 mean/std，较大的平滑窗口可能掩盖短期事件，论文图应同时保留未经平滑的 CSV 和明确披露窗口宽度。

## 2026-08-22：修复 GRPO mean/std 实线并采用有效梯度分母

- 改动范围：修复绘图回归，明确 inactive completion 的统计口径，并微调所有图的 y 轴视觉格式；不修改训练实现或 JSONL 原始数据。
- 修改文件：`scripts/plot_grpo_dtv_storyline_diagnostics.py`；更新 `develop.md`。
- 修复内容：恢复 `_draw_mean_std` 中因上一轮重构误置到 `return` 后的 mean line 绘制；此前浅色输出只有 fill band、没有实线，属于绘图代码错误。drop-ratio y 上限改为 0.35；所有图隐藏最高可见 y tick 的数字但保留边框/网格。
- 有效分母：以严格的 `raw_self > 0` 标记 nonzero policy-gradient signal；per-step score mean/std、drop ratio、decision scatter 和 overall summary 排除 `raw_self == 0`，samples CSV 保留全部记录并新增 `active_gradient` 字段，validation report 同时报告 active/inactive 数量。
- 单 seed 核对：11,056 completions 中 6,376 个 active、4,680 个严格零梯度；在 active 分母下 DTV raw-threshold drop ratio 为 3.06%，DTV-Loo 为 36.45%，修正了此前包含零梯度项所得的 1.76%/21.02%。
- 验证命令与结果：运行 `python3 -m py_compile scripts/plot_grpo_dtv_storyline_diagnostics.py` 与 `git diff --check`。
- 已知风险/待办：`raw_self == 0` 是当前日志中可直接验证的零 policy-gradient 判据，但它不能区分 advantage 为零、token mask 为空或其他导致梯度为零的具体来源；需要额外 advantage/reward 日志才能细分原因。

## 2026-08-22：最小调整 GRPO 图例与自然坐标刻度

- 改动范围：按用户要求仅调整标签和 tick 行为，并只读统计放在仓库同级目录的五份 selection JSONL；未加入 winsorization、log scale 或新的数据变换。
- 修改文件：`scripts/plot_grpo_dtv_storyline_diagnostics.py`；更新 `develop.md`。
- 显示调整：04 图例改为 Unicode `mean ± 1 std`；移除手工隐藏最高 y tick label 的逻辑，恢复 Matplotlib 根据 axis upper limit 与 locator 自然决定最后一个可见刻度。drop-ratio 仍为 DTV + `max(LOO-DTV, 0)` 的 stacked bars，`--smooth-window` 从未应用于该图，y 上限保持 0.35。
- 五 seed 数据核对：发现并解析 `tunix` 同级目录五份 `*selection*.jsonl`，合计 33,553 个 active-gradient completions；所有统计仅排除严格 `raw_self == 0`，未排除任何非零极值。
- 验证命令与结果：`python3 -m py_compile scripts/plot_grpo_dtv_storyline_diagnostics.py` 与 `git diff --check` 均通过；分位数由 Python 标准库直接从五份 JSONL 计算。
- 已知风险/待办：raw score 分布为重尾且 cross-term 可为负，不适合普通 log y 轴；是否采用裁剪/稳健统计应由论文想表达的 estimand 决定，不能仅为美观静默删除极值。

## 2026-08-22：评估 GRPO GSM8K 三联分析图新规格

- 改动范围：只读评估用户提供的 figure specification 与五份 selection JSONL/当前绘图脚本的兼容性；无绘图代码改动。
- 修改文件：仅更新 `develop.md`；无代码改动。
- 可行性结论：固定线性坐标、off-scale 点转 NaN 断线、50-step overflow markers、conflict-conditioned log-log scatter、固定 20-step drop bins 及完整统计导出均可由现有 self/cross/raw-self 字段实现，无需重跑训练或梯度。
- 口径核对：active-only 聚合并非每一步都有五个有效 seed；691 steps 中 598 steps 有 5 个 active seeds、88 steps 有 4 个、5 steps 有 3 个。因此规格中的固定 `1/5` 公式必须在“只保留五 seed 均有效的 step”与“按当步有效 seed 数聚合并报告 n”之间先作选择，不能把缺失 seed 当作零。
- 验证命令与结果：使用 Python 标准库解析仓库同级五份 JSONL，逐 seed 检查每步是否至少有一个 `raw_self > 0` completion；各 seed 分别有 25、21、15、19、18 个全零梯度 step。
- 已知风险/待办：overflow marker 的统计单位、std band 的 off-scale 判定、主图是否加入 log-log inset、raw-threshold 与 post-cap drop ratio 必须在实现前明确；当前规格中的 lower-overflow LaTeX 分母多一个花括号，仅为文档排版错误。

## 2026-08-22：细化 GRPO 分解图 percentile、band 与 DPO 样式方案

- 改动范围：根据用户反馈进一步冻结 Figure 1/2 的统计和显示方案；无绘图代码改动。
- 修改文件：仅更新 `develop.md`；无代码改动。
- 拟定方案：明确 two-stage aggregation（每 seed/step 先在 active completions 内求 mean，再对当步 seed means 等权聚合）；Figure 1 percentile 作为可调显示参数而非数据裁剪；overflow 三角使用 DTV/Self/Cross 原色并按阈值显示一位小数比例；band 支持 `std/sem/none`；Figure 2A 仅使用 active-gradient conflicts；新增独立 log-log conflict scatter。
- 样式约束：所有输出继续是单独的 5.9 x 5.2 inch 图，复用最初 DPO 图的 serif 字体、字号、axes position、线宽、颜色、300 DPI PNG/PDF，不在 Python 中拼三联图。
- 验证：本轮为方案讨论，未运行绘图或修改 Python；`git diff --check` 在记录前一轮已通过。
- 已知风险/待办：实现前仍需用户确认 percentile 的默认值、band 默认值、93 个非完整五-active-seed steps 的聚合口径，以及 raw/post-cap ratio 的主图选择。

## 2026-08-22：核对 GRPO Figure 1 下尾与 quantile 默认参数语义

- 改动范围：只读检查五份 JSONL 的 five-seed aggregated step-mean 下尾，并澄清 off-scale NaN 仅用于绘图副本；无绘图代码改动。
- 修改文件：仅更新 `develop.md`；无代码改动。
- 下尾结果：Cross step mean 的 min/q0.1/q0.5/q1/q2.5/q5 分别约为 `-43.02/-19.89/-7.12/-5.16/-1.51/-0.96`；Self 与 DTV step mean 下尾均为正，因此 Figure 1 的负下界主要由 Cross 决定。固定 `-10` 约覆盖 99.5% 的 Cross step means，仍需用 lower-overflow markers 显示更负事件。
- 参数建议：upper/lower quantile 独立设置，默认 `upper=0.95`、`lower=0.005`，再分别向外 nice-round；显式 `--decomposition-y-limits` 可覆盖自动范围。参数未在启动命令提供时使用 parser 默认值，而非要求用户每次传入。
- 可视化语义：off-scale 原值完整保留在 samples/per-step CSV 和 overflow 统计；只有传给 `ax.plot` 的临时数组相应位置设为 NaN，从而断线，边界三角负责显式提示该时间窗存在不可见极值。
- 验证命令与结果：使用 Python 标准库解析仓库同级五份 JSONL 并计算 active-only per-seed step means 及 available-seed aggregated step means；未修改或运行绘图脚本。
- 已知风险/待办：独立上下 quantile 是显示策略而非中央置信区间；论文中必须分别称为 lower/upper display quantiles，避免称为 central 95% interval。

## 2026-08-22：实现 GRPO 重尾三联分析图方案

- 改动范围：将已确认的 active-only 聚合、quantile 自动显示范围、overflow 显示、可选 uncertainty band 与 log-log self-protection 分析落实到 GSM8K GRPO 绘图脚本；不修改训练逻辑或 JSONL。
- 修改文件：`scripts/plot_grpo_dtv_storyline_diagnostics.py`；更新 `develop.md`。
- Figure 1：默认由 lower q0.5 与 upper q95 的 five-seed available-active-seed step means 计算 nice-rounded 线性范围；越界 mean 仅在绘图副本置 NaN 断线，原值继续进入 CSV/JSON；每 50 steps 输出并绘制 DTV/Self/Cross 同色上下 overflow 三角，达到 5% 才显示至多一位小数比例；band 支持 `std/sem/none`。
- Figure 2/其他图：04 conflict 图限定 active DTV-only conflicts 并支持独立 `std/sem/none`；新增 05 conditioned `Cross<0` 的 `|Cross|` 对 Self log-log scatter 与 `S=|C|` boundary；decision region 保持线性主体视图；drop ratio 保持 20-step stacked 定义并在未显式设 y 轴时自动选择不裁柱子的上限。
- 统计输出：per-step CSV 新增 `active_seed_count`，overflow bin CSV、drop bin CSV、completion/per-seed-step/aggregated-step quantile JSON、log-scatter samples/ratio summary 与实际绘图配置均一并导出；effective conflict/drop 分母使用 active-gradient completions。
- 样式：继续使用 DPO 的 5.9 x 5.2 inch 单图、固定 axes position、serif 字体、字号、线宽、配色及 300 DPI PNG/PDF；不在脚本中拼接三联图。
- 验证命令与结果：`python3 -m py_compile scripts/plot_grpo_dtv_storyline_diagnostics.py` 与 `git diff --check` 通过；尝试使用本地 bundled Python 和五份真实 JSONL 做渲染 smoke test，但该 runtime 同样缺少 Matplotlib，脚本在导入阶段停止，未生成部分产物；待服务器 DPO 环境完成渲染验证。
- 已知风险/待办：overflow marker rows 在高比例且开启文字时可能与 legend 竞争空间；第一轮真实渲染后应只调整 marker row offset/legend placement，不改变统计口径。

## 2026-08-22：讨论 GRPO 50-step robust decomposition 方案

- 改动范围：根据首轮真实渲染结果讨论 Figure 1/Conflict 在聚合前处理 completion-level 极值的方案，以及 ratio/decision 坐标调整；无绘图代码改动。
- 修改文件：仅更新 `develop.md`；无代码改动。
- 核心判断：若 Self/Cross/DTV 分别独立按各自 quantile 删除样本，会使用不同 completion 集合并破坏 `mean(DTV)=mean(Self)+mean(Cross)`；正确 robust decomposition 必须对 tuple `(Self,Cross,DTV)` 使用同一个共同 mask，再由保留样本计算三个分量。
- 建议方案：每 seed、每 50-step bin 汇集 active completions；使用从全训练数据预先确定且跨时间固定的 joint quantile mask，先删 completion outliers，再求每 seed/bin mean，最后对五个 seed/bin means 求 mean 与 std/SEM。优先试 central 98% joint mask，并以 central 95% 作敏感性对照；不能在每个 bin 重新估计边界，否则不同时段口径不可比。
- 公式注意：日志中的 strict LOO score 为 `raw_cross/(G-1)`，decomposition Cross 为 `raw_cross/G`；在 G=4 时 `Cross=(3/4)LOO`，因此不能直接把 LOO score 当 Cross 后仍声称 `DTV=Self+Cross`。
- 其他拟定调整：drop y 上限设为 binned maximum 向上取整后再额外留 0.05；decision 固定 x `[-250,450]`/100 刻度与 y `[0,850]`/200 刻度；conflict 使用其自身 global fixed joint quantile mask 和 50-step bins，不复用 decomposition 阈值。
- 验证：本轮只讨论统计设计，未修改或运行绘图代码。
- 已知风险/待办：实现前需确认 joint mask 是 `(Self 与 Cross 均在区间内)` 的交集规则、默认 central coverage 选 98% 还是 95%，以及 robust 版本是否替代 raw 图还是作为附录敏感性图。

## 2026-08-22：澄清 Figure 1 全局区间与 50-step outside ratio 目标

- 改动范围：对照当前脚本说明用户希望的 completion-level global interval 与现有 aggregated-step-mean interval 的差异；无代码改动。
- 修改文件：仅更新 `develop.md`；无代码改动。
- 当前实现：自动 y 轴从 691 个 available-seed aggregated step means 的 lower q0.5/upper q95 计算；50-step overflow fraction 的统计对象也仍是这些 aggregated step means。它不从全部 active completion scores 计算 central 95%/98% component intervals，也不统计每 50 steps 内 completion-level outside fraction，更不会在求 step mean 前删除 completion outliers。
- 用户目标：先用全训练、五 seed 的 active completion-level DTV/Self/Cross 分别确定固定 global central coverage boundaries，再逐 step 画 decomposition，并按 50-step bin 报告各 component completion scores 落在固定区间外的比例。该目标与当前实现不同，后续修改前需确认 outside 点只统计/标记，还是也从 step mean 计算中排除。
- 验证：本轮为口径澄清，未修改或运行绘图代码。
- 已知风险/待办：若三个 component 使用各自区间并分别删除 outside samples，会破坏 decomposition identity；若只统计 outside ratio 而不删除，则不影响 identity，但 raw step mean 仍可能剧烈波动。

## 2026-08-22：核对 active completion 与零 Policy-score 梯度的训练语义

- 改动范围：只读核对 Policy-DTV/Policy-DTV-LOO trainer 的 score gradient、threshold mask、minimum-retention cap 与 full-update 聚合；无代码改动。
- 修改文件：仅更新 `develop.md`；无代码改动。
- 定义结论：当前分析中的 `active_gradient` 精确指 `loo_raw_self > 0`，即用于 valuation 的 KL-free policy score gradient 非零；它不等价于“total optimizer gradient 必然非零”。Policy trainer 用 policy-only gradients 计算 DTV/LOO score，但对保留 completion 聚合 total loss gradients（Full mask）。
- Threshold 语义：ordinary DTV 与 LOO raw threshold 都使用 `score >= 0`，因此严格零分 completion 被判为 keep，不会被 threshold 自动过滤；Group LOO 的 25% minimum-retention cap 只在 raw threshold 保留不足 1/4 时补回 top score，零分全 keep 时不会触发。
- 数据核对：五份日志的 13,820 个 prompt groups 中，8,370 组无零 policy-gradient completion、5,416 组四个 completions 全零、另有 5 组仅一个为零、29 组两个为零；所以零梯度通常但并非总是整组出现。
- 已知风险/待办：`raw_self == 0` 的直接含义只限 policy valuation gradient；其成因可能是 group advantage 为零、token/loss mask 或其他路径，且 total update 中仍可能存在 KL gradient。若论文要称“无任何 gradient contribution”，需额外记录/验证 total-gradient norm，现有 JSONL 不足以支持该表述。

## 2026-08-22：讨论 threshold-faithful population 与 GSM8K/AIME 机制差异

- 改动范围：纠正零梯度 group 表格解读，评估按训练 `score >= 0` 口径做 robust decomposition 的统计设计，并讨论 GSM8K 与 AIME 的任务/group/reward差异；无代码改动。
- 修改文件：仅更新 `develop.md`；无代码改动。
- 零组结论：五 seed 共 13,820 prompt groups，其中 8,370 组没有零 policy-gradient completion，5,416 组四个 completions 全零，34 组部分为零；全零组占 `39.19%`，不是 8,370 组或约 4/7。全零 score 由 `>=0` raw threshold 全部 keep，但是否产生 total update 仍取决于 Full-update 中 KL/total gradient。
- 当前脚本差异：脚本当前排除 `raw_self==0` 后聚合，并从 aggregated step means 计算显示 quantile；它既不忠实复现 threshold population（零分应 keep），也没有在 completion-level 用 global common mask 先去极值再求 mean/std/SEM。
- 论文建议：训练口径主统计应包含所有 finite completions（含零分），另报告 conditional-on-nonzero-policy-gradient 结果；重尾图若用 robust trimming，应采用全局固定 common tuple mask、默认可先试 central 98%，并同时保留 raw 与 central 95% sensitivity，明确披露 retained fraction。std 优先于 SEM展示 seed variability。
- 机制限制：仅凭 Self/Cross geometry 只能证明 DTV 与 LOO 的 disagreement/retention 机制，不能证明 DTV-only 样本对 GSM8K accuracy 有益。需要 disagreement subset 的 reward/advantage/correctness 质量分析或 matched-retention ablation，才能区分“self-term 保留有价值困难样本”和“DTV 只是过滤更少”。
- 跨任务因素：GSM8K 为 4 completions 且 reward 更细粒度，AIME 为 8 completions 且 binary correctness；G=4 时 decomposition Cross=`3/4 LOO`，G=8 时为 `7/8 LOO`，self 权重及 mixed/all-equal reward group 频率不同，不能把 GSM8K 的 self-term结论直接外推到 AIME。
- 验证：本轮为统计与机制讨论，未修改或运行绘图代码。

## 2026-08-22：重算 threshold-faithful quantiles 并审计 TensorBoard 可恢复信息

- 改动范围：只读重算包含零分 completion 的全局 central quantile ranges，并静态检查 GRPO reward/advantage/TensorBoard logging；无代码改动。
- 修改文件：仅更新 `develop.md`；无代码改动。
- Quantile 结果：在全部 55,280 个 finite completions（含零 policy-score）上，central 98% 区间为 Self `[0,133.564]`、Cross `[-8.023,28.496]`、DTV `[-0.460,161.678]`，三者共同 mask 实际删除 `3.19%`；此前 active-only 区间 `[0.082,263.863]`、`[-12.341,45.686]`、`[-1.306,310.612]` 与 joint 删除 `4.18%` 属于不同条件口径。
- Cross 风险：对 Cross 使用 central 98% 会按定义删除最负 1% 与最正 1%，可能削弱论文最关心的 negative peer-conflict tail。更保守的趋势图方案是只使用 Self 与 DTV 的单侧 upper-q99 common mask，保留所有 Cross 和负 DTV tail；该 mask 在 threshold population 上实际删除约 `1.12%`。
- TensorBoard 审计：GRPO learner 写入 `rewards/sum`、`rewards/min/max` 和各 reward function scalar，但 metrics buffer 会按 op 聚合成每 step scalar；GRPO 未写入 per-completion advantages，prompt/completion 字符串也被 monitoring logger跳过。`actor/train/skipped_samples` 是每步过滤数量 scalar，对实际 drop dynamics 有意义，但不能恢复哪些 completion 被过滤或其 reward/advantage。
- 数据可恢复性：若 event tags 只有聚合 reward 与 skipped count，无法事后把 DTV-only completion 与 reward/advantage/correctness 对齐；需要已有 per-completion sidecar/CSV，或新增按 `step/group/generation` 对齐的 reward/advantage日志后重跑相关 DTV-LOO runs。
- 验证命令与结果：使用 Python 标准库解析五份 JSONL 计算全部 finite completion quantiles；使用 `rg`/`sed` 核对 `rl_learner.py`、`grpo_learner.py`、`rl_cluster.py` 与 trainer metric tags。当前本地未发现用户服务器保存的 TensorBoard event files，无法列出该 run 的实际 tags。
- 已知风险/待办：趋势图 outlier policy 尚未冻结；若要解释“保留 self 有益”，优先确认服务器是否另有 completion-level reward/advantage artifact，再决定是否重跑。

## 2026-08-22 — GRPO GSM8K storyline threshold-faithful robust trends

- 改动范围：更新 GRPO DTV/DTV-Loo 诊断绘图的统计总体、极值处理、冲突图、drop ratio 与 decision-region 坐标。
- 修改文件：
  - `scripts/plot_grpo_dtv_storyline_diagnostics.py`
  - `develop.md`
- 关键口径：
  - threshold 统计保留 finite 的零分 completion；drop ratio 与 decision region 不做分位裁剪。
  - Figure 01 先在全训练 completion 上计算可调 central coverage（默认 98%）边界，再仅按 Self/DTV 上尾共同 mask 剔除极端 tuple；之后在每个 seed/step 内求均值，最后跨 seed 求 mean/std/SEM。
  - Cross-term 下尾不参与趋势剔除，避免删掉与 DTV-Loo 过滤机制直接相关的负 Cross-term。
  - conflict 图对 active self-protected conflicts 使用同一类稳健上尾 mask；drop ratio 上界在数据最大值之上额外留 0.05。
  - decision region 默认范围为 x=[-250,450]、y=[0,850]，显示内部整百/整两百刻度。
- 验证命令与结果：
  - `python3 -m py_compile scripts/plot_grpo_dtv_storyline_diagnostics.py`：通过。
  - `git diff --check`：通过。
- 已知风险/待办：本机 Python 环境缺少 Matplotlib，未在本机完整渲染；需在服务器 DPO 环境运行后检查 legend、band 和极端点标记的最终视觉效果。
## 2026-08-22 — 服务器绘图启动路径诊断

- 改动范围：无代码改动；确认本次 `FileNotFoundError` 来自 JSONL 输入路径错误，而非绘图统计逻辑。
- 修改文件：`develop.md`。
- 验证建议：先在服务器 `/home/jason_chia925_gmail_com/Project/tunix` 范围内按精确文件名定位五个 JSONL，再将定位结果传给 `--selection-files`。
- 已知风险/待办：若文件尚未上传到服务器，`find` 结果会为空，需要先复制文件。
## 2026-08-22 — Figure 01/04 纵轴与极值诊断

- 改动范围：无绘图代码改动；使用本地五份 GSM8K JSONL 对 threshold 原始 step mean、robust Figure 01 step mean 和 robust conflict step mean 做复算。
- 修改文件：`develop.md`。
- 验证结果：确认 Figure 01 当前较小纵轴来自“包含零分 completion + Self/DTV 上尾 mask + 基于跨 seed step mean 的自动显示分位”；Figure 04 不包含零梯度 completion，其范围变化主要来自 conflict 子集的上尾 mask。
- 已知风险/待办：当前 overflow marker 对任何非零越界比例都画三角，因此几乎每个 50-step bin 都有标记；后续应考虑只显示超过阈值的 bin，或只显示实际 trend mask 对应的 Self/DTV 上尾比例。
## 2026-08-23：生成论文级 GSM8K GRPO Group 实验设定文档

- 改动范围：以 `GRPO_AIME_setup.md` 的组织和细节水准为参考，定点核对当前 GSM8K 数据、Gemma-3-1B-IT/LoRA、rollout、reward、GRPO loss、Group Random/Reward、Group Policy-DTV/Policy-DTV-Loo、Clean/Mismatch-20、五 seed、checkpoint 与最终 evaluation 实现；新增只覆盖最终 Group-level 论文方法的详细实验设定文档，不包含历史 Batch methods 或 L2 ablation；无训练代码或启动脚本改动。
- 修改文件：新增 `GRPO_GSM8K_setup.md`；更新 `develop.md`。
- 验证命令与结果：使用 `sed`/`rg` 定点检查 `my_example/run_grpo_gemma.sh`、`config.py`、`main.py`、`data.py`、`model.py`、`prompts.py`、`rewards.py`、`eval.py`、`train.py`、`reward_rank_noise.py`、seed/suite launchers，以及 `tunix/rl/grpo/grpo_learner.py`、`fixed_filter_trainer.py`、`self_inf_trainer.py`、`self_inf_loo_trainer.py`、policy trainer 和 `rl_cluster.py`；确认 4 prompts × 4 completions、691 updates、LoRA rank/alpha 64/64、Policy-score/Full-mask、Group LOO 25% minimum retention、Random/Reward stochastic-rounding 和 full-test greedy evaluation 等文档事实。
- 已知风险/待办：仓库只能确认单 worker 四 TPU devices 和 `(fsdp=4,tp=1)` mesh，不能确认 TPU 产品型号；论文冻结前应从 runtime metadata 补充硬件型号，并用服务器最终 artifacts 确认 Clean/Mismatch-20 下七个训练方法均完成五个 matched seeds `0,5,13,21,42`。Mismatch-40 若保留应作为 appendix stress test 明确报告，避免按结果选择性省略。
## 2026-08-23 — 98% trend口径与50-step bin复核

- 改动范围：无绘图代码改动；澄清 completion-level 98% 边界、实际单侧共同 mask、step-mean 显示分位三层口径，并复算14个50-step bin的实际剔除比例。
- 修改文件：`develop.md`。
- 验证结果：默认 q99 为 Self=133.564、DTV=161.678；实际仅删除超过任一上界的 completion tuple，整体删除1.118%。14个 bin 的联合删除比例为0.450%–3.550%，bin 分布 p95=2.4775%，仅1–50步超过该值。
- 已知风险/待办：14个 bin 上估计 p95 较不稳定；若采用该规则，三角只会出现一次。后续需确定使用 bin-p95、固定比例阈值，还是直接不显示 overflow marker。
## 2026-08-23 — 连续趋势线的预聚合极值方案分析

- 改动范围：无绘图代码改动；比较当前单侧 Self/DTV 上尾 mask 与 DTV/Self/Cross 共同 central coverage tuple mask 对完整 step-mean 范围的影响。
- 修改文件：`develop.md`。
- 验证结果：共同 central-98% mask 保留96.805%，完整 step mean 范围为 Self[1.319,12.323]、Cross[-0.253,2.842]、DTV[1.408,14.633]；共同 central-99% mask 保留98.410%，范围为 Self[1.319,21.074]、Cross[-0.621,4.734]、DTV[1.408,23.136]。当前单侧 mask 则因保留 Cross 极端下尾而产生 Cross=-34.568、DTV=-29.950 的 step mean。
- 已知风险/待办：共同双侧 mask 会删去一部分负 Cross-term，而负 Cross-term 与 DTV-Loo 机制相关；采用前需明确 Figure 01 是稳健趋势展示还是完整机制分布展示。
## 2026-08-23 — central-99坐标、band与coverage marker分析

- 改动范围：无绘图代码改动；核对 joint central-99 后 Figure 01 mean/std 完整范围，并评估 coverage marker 与 conflict 独立coverage。
- 修改文件：`develop.md`。
- 验证结果：Figure 01 central-99 的 mean 完整范围为 Self[1.319,21.074]、Cross[-0.621,4.734]、DTV[1.408,23.136]；mean±std 完整范围约[-7.257,41.602]，99% band范围约[-4.857,34.011]。Conflict central-99仍有 Self mean 最大140.873；central-97.5保留94.841%的 conflict completion，Self/Cross mean完整范围分别为[1.504,34.858]与[-4.795,-0.151]。
- 已知风险/待办：score轴不能直接承载coverage百分比位置；若用绿色三角表示coverage，宜放固定顶部注释带并标百分比，或使用独立小轴。Figure 01与conflict应允许独立coverage参数。
## 2026-08-23 — band显示范围与coverage右轴方案

- 改动范围：无绘图代码改动；评估 Figure 01/Conflict 的 band 可见范围，并确定50-step retained coverage可使用独立右侧百分比轴。
- 修改文件：`develop.md`。
- 验证结果：Figure 01 central-99 的99% band约[-4.857,34.011]，适合先试[-6,35]。Conflict central-97.5 的完整mean范围Self[1.504,34.858]、Cross[-4.794,-0.151]；98% band约[-9.293,55.223]，99% band约[-15.216,70.678]。
- 已知风险/待办：双轴必须明确标注单位，coverage marker只绑定右轴；避免把coverage与score曲线连成容易暗示因果的折线。
## 2026-08-23 — Conflict central-99与GRPO异质性解释

- 改动范围：无绘图代码改动；复核 conflict joint central-99 的mean/std范围，并评估其对GRPO异质性论点的支持边界。
- 修改文件：`develop.md`。
- 验证结果：conflict central-99联合保留97.841%；Self mean[1.504,140.873]、Cross mean[-7.885,-0.170]；Self mean±std完整[-128.552,410.297]、99%范围[-40.705,163.015]；Cross完整[-19.981,5.751]、99%范围[-16.998,4.097]。建议先试y=[-50,180]。
- 已知风险/待办：宽std与重尾可支持“GRPO/GSM8K conflict scores高度异质”的观察，但不能单凭该图证明异质性导致DTV优于DTV-Loo；需结合过滤率、decision disagreement及跨任务结果验证。
## 2026-08-23 — 实现joint coverage趋势、coverage右轴与可调坐标

- 改动范围：按讨论更新GRPO GSM8K storyline绘图实现。
- 修改文件：
  - `scripts/plot_grpo_dtv_storyline_diagnostics.py`
  - `develop.md`
- 核心改动：
  - Figure 01默认使用可调joint central-99% DTV/Self/Cross completion tuple mask；mask后先按seed/step求mean，再跨seed求mean/std/SEM。
  - 移除超界mean/band转NaN的逻辑，改为Matplotlib自然裁切，保证中心线连续。
  - Figure 01默认score轴[-6,35]及显式ticks；新增50-step retained coverage绿色下三角与独立右百分比轴，范围/ticks/alpha/bin/开关均可调。
  - Conflict新增独立`--conflict-central-coverage`（默认0.99）、默认轴[-50,180]和显式ticks。
  - Decision默认y轴[0,1100]，x/y均每200显示内部刻度。
  - Drop ratio和decision region继续使用未经quantile mask的raw threshold数据。
  - 新增`grpo_dtv_retained_coverage_by_step_bin.csv`；删除旧overflow marker绘图路径。
- 验证命令与结果：
  - `python3 -m py_compile scripts/plot_grpo_dtv_storyline_diagnostics.py`：通过。
  - `git diff --check`：通过。
- 已知风险/待办：本机缺少NumPy/Pandas/Matplotlib，无法完整渲染；需在服务器DPO环境检查双轴标签、legend和论文画布视觉后微调参数。
## 2026-08-24 — Coverage右轴修正与Conflict截断标记

- 改动范围：修正Figure 01双轴视觉，并为Conflict增加可解释的上界隐藏与50-step overflow统计。
- 修改文件：
  - `scripts/plot_grpo_dtv_storyline_diagnostics.py`
  - `develop.md`
- 核心改动：
  - Figure 01右轴spine、ticks和title改为黑色，仅retained-coverage下三角保留绿色。
  - 隐藏右轴top/bottom/left spines并同步box aspect，避免双轴产生额外横轴/错位边框。
  - 新增`--coverage-marker-max`（默认0.99），只画coverage低于阈值的绿色三角。
  - Conflict默认y轴改为[-10,40]及ticks[-10,0,10,20,30]。
  - 新增`--conflict-hide-above-limit`：高于上界的mean点设为NaN，不连接折线。
  - 每50步统计Self-term跨seed step mean超过上界的比例，以黄色上三角和百分比标注；bin size与最小显示比例可调。
  - 新增`grpo_dtv_conflict_upper_overflow_by_step_bin.csv`。
- 数据复核：central-99 conflict在ymax=40时，发生超界的bin比例依次为1–50:8%、51–100:6%、101–150:10%、151–200:2%、251–300:2%、351–400:2%、401–450:2%、451–500:2%、601–650:2%、651–691:2.4%。
- 验证命令与结果：
  - `python3 -m py_compile scripts/plot_grpo_dtv_storyline_diagnostics.py`：通过。
  - `git diff --check`：通过。
- 已知风险/待办：本机缺少Matplotlib，需在服务器检查双轴spine是否完全重合以及Conflict百分比标签是否拥挤；可用marker threshold减少黄色标记。
## 2026-08-24 — 论文级趋势图降噪与截断呈现方案分析

- 改动范围：无代码改动；评估当前Figure 01/Conflict的视觉拥挤、双轴、逐step尖峰、std band和overflow标记。
- 修改文件：`develop.md`。
- 结论：主图应优先采用“每seed先平滑/分箱，再跨seed聚合”的统计顺序；Figure 01建议使用10–20 step平滑与SEM/CI，coverage移至共享x轴的窄子图；Conflict建议将tail rate放入独立窄子图，主线不再逐bin标百分比。完整raw/std/central-99敏感性图放appendix。
- 已知风险/待办：平滑窗口、band语义和主图coverage需在修改前冻结；若保留双轴或截断，caption必须明确统计顺序与超界定义。
## 2026-08-24 — Per-step DTV score图的非平滑呈现口径澄清

- 改动范围：无代码改动；根据用户目标重新限定Figure 01/Conflict为逐step score诊断，而非convergence曲线。
- 修改文件：`develop.md`。
- 结论：主线不应做时间平滑；应通过completion-level共同阈值在求seed/step mean前控制极值，并选择能覆盖全部处理后mean的坐标。Figure 01 central-99已可让全部mean落入[-6,35]；Conflict若要求全部mean落入[-10,40]，现有数据应优先使用central-97.5（Self mean最大约34.86），而非central-99后再用NaN截断。
- 已知风险/待办：coverage应通过预先定义与敏感性分析说明，不能纯粹按美观选择；逐step主图可弱化或移除连续std band，把完整uncertainty放appendix或稀疏checkpoint whiskers中。

## 2026-08-24 — GSM8K与DPO的self-protection机制对比复核

- 改动范围：无画图代码改动；核对现有Figure 01/Conflict/Decision Region的实际实现，并用五份GSM8K JSONL复算active-gradient口径下的threshold决策与conflict分布。
- 修改文件：`develop.md`。
- 验证结果：55,280个completion中33,553个为active-gradient；active口径DTV与DTV-Loo分别按阈值丢弃3.11%与38.86%，35.76%为“DTV保留/LOO丢弃”conflict。这些conflict的cross-term中位数为-0.394，73.83%位于[-1,0)，85.998%位于[-2,0)；说明GSM8K的额外LOO过滤大量由近零负cross证据触发。
- 已知风险/待办：当前Decision Region尚包含inactive zero-gradient样本；Conflict的`--conflict-hide-above-limit`会将越界mean/std改为NaN。现有记录可支持“GSM8K近零cross下LOO更激进”的机制观察，但不足以单独证明其导致最终accuracy差异；需reward/advantage或跨任务归一化证据做进一步验证。

## 2026-08-24 — GSM8K论文图精简与无量纲Conflict ECDF

- 改动范围：将逐step storyline主图改为active-gradient口径的论文默认版本，并新增可直接与DPO扩展比较的无量纲conflict-strength ECDF；保留原有全量诊断开关和CSV输出。
- 修改文件：
  - `scripts/plot_grpo_dtv_storyline_diagnostics.py`
  - `develop.md`
- 核心改动：
  - 新增`--analysis-population {active,all}`，默认只使用有policy-gradient信号的completion；drop ratio、decision fraction与score decomposition现在共享这一口径，inactive样本仍保存在总样本统计中。
  - Figure 01默认joint central-98%、不画连续band/coverage双轴，纵轴[-5,45]；Conflict默认central-97.5%、不做NaN截断、不画连续band，纵轴[-10,40]，保证逐step中心线连续。
  - Decision Region默认展示[-100,200]×[0,500]，覆盖99.17%的active样本；类别百分比由完整active population计算，红色DTV-only conflict提高z-order，绿色背景点减小并降低透明度。
  - Drop ratio使用active completion作为分母并维持stacked DTV + additional DTV-Loo定义。
  - 新增`06_normalized_conflict_strength_ecdf.png/.pdf`，对未经quantile裁剪的active DTV-keeps/LOO-drops conflicts绘制`|C|/(S+|C|)` ECDF；同步输出逐样本CSV和summary JSON。
  - 缩短log-log与ECDF坐标标签，避免固定DPO画布下的文字裁切。
- 验证命令与结果：
  - `python3 -m py_compile scripts/plot_grpo_dtv_storyline_diagnostics.py`：通过。
  - `git diff --check`：通过。
  - 使用`/tmp/grpo_plot_verify_venv`中的隔离NumPy/Pandas/Matplotlib环境，对五份本地JSONL完整生成01–06 PNG/PDF及CSV/JSON：通过；未修改项目或用户现有Python环境。
  - active completion共33,553个；Decision Region完整active口径为both keep 61.14%、DTV keeps only 35.76%、both drop 3.11%，显示窗口覆盖99.17%。无量纲conflict样本11,998个，中位数0.113；46.03%不超过0.1，70.20%不超过0.2。
- 已知风险/待办：当前ECDF只有GRPO–GSM8K曲线，跨任务机制结论应表述为“与弱负cross证据一致”，不能作为最终accuracy差异的单独因果证明；后续应对DPO使用相同active/conflict定义叠加曲线，并视需要补录reward/advantage。

## 2026-08-24 — 恢复DTV/DTV-Loo全threshold population口径

- 改动范围：纠正此前将paper-facing图默认限制为active-gradient completion的口径；所有主图恢复为DTV/DTV-Loo实际`score >= 0`阈值决策总体，仅允许completion-level joint quantile mask为趋势均值控制outlier。
- 修改文件：
  - `scripts/plot_grpo_dtv_storyline_diagnostics.py`
  - `develop.md`
- 核心改动：
  - `--analysis-population`默认从`active`改为`all`；21,727个exact-zero completion按DTV与DTV-Loo阈值规则计入`both keep`，`active`仅保留为敏感性诊断选项。
  - Figure 01、drop ratio、decision region及总体CSV统计均默认使用全部55,280个completion；quantile mask只用于Figure 01趋势mean/std/SEM，不改变raw drop/keep decision。
  - Figure 01继续支持`--decomposition-band-mode std|sem|none`，默认恢复为`std`。
  - Conflict、negative-cross log scatter和无量纲ECDF不再显式套用`active_gradient`过滤；它们直接由raw threshold disagreement或`cross_term < 0`定义。exact-zero样本因两种方法均保留，自然不会成为conflict。
- 验证命令与结果：
  - 使用五份本地JSONL和`--analysis-population all --decomposition-band-mode std`完整生成01–06图：通过。
  - 总体55,280个completion；raw threshold decision为both keep 42,240（76.41%）、DTV keeps only 11,998（21.70%）、both drop 1,042（1.88%），与21,727个zero completion全部进入both-keep一致。
  - central-98 joint trend mask保留96.805%；Decision Region显示窗口覆盖99.50%的完整threshold population。
- 已知风险/待办：全零样本在decision scatter中重合于(0,0)，单点面积不能表达其数量，因此图例百分比必须继续按未采样完整population计算；若论文需要展示zero mass，可另加计数注释，但不能从分母删除。

## 2026-08-24 — Decision坐标与coverage作用域复核

- 改动范围：无绘图代码改动；只读核对Figure 01、Conflict和Decision Region的参数作用域，并分析当前坐标范围变化来源。
- 修改文件：仅更新`develop.md`，无代码改动。
- 复核结果：
  - `--completion-central-coverage`只生成Figure 01的joint DTV/Self/Cross `trend_inlier` mask；Decision Region直接读取未做trend mask的完整`analysis_samples`，因此central coverage从0.99改为0.98不会改变Decision点或坐标。
  - 当前Decision范围缩小来自显式`--decision-x-limits -100 200 --decision-y-limits 0 500`；该窗口仍覆盖55,280个threshold样本中的55,003个（99.50%）。
  - full-population central-98对应completion bounds为DTV[-0.460,161.678]、Self[0,133.564]、Cross[-8.023,28.496]，joint保留96.805%；这些值仅用于Figure 01趋势聚合。
  - Conflict没有band是因为启动参数为`--conflict-band-mode none`；设为`std`后现有legend逻辑会自动显示`Self-term mean ± 1 std`与`Cross-term mean ± 1 std`。
- 已知风险/待办：Conflict central-97.5下部分Self mean±std会高于40；若固定y=[-10,40]，band会被坐标自然裁切。正式汇报时应扩大上界或在caption明确显示窗口，不应让读者误以为完整std都位于40以内。

## 2026-08-24 — Decision旧新点云尺度差异复核

- 改动范围：无绘图代码改动；只读对比历史版本与当前版本的Decision Region数据构造、总体口径和抽样设置。
- 修改文件：仅更新`develop.md`，无代码改动。
- 复核结果：
  - 历史与当前代码均直接读取JSONL中的`loo_standard_self_term`和`loo_standard_cross_term`；恒等式始终为`self=raw_self/4`、`cross=raw_cross/4`，没有新增二次除法或约2倍缩放。
  - 较早版本在`plot_decision_regions`入口显式删除`raw_self==0` completion，只画33,553个active completion；当前默认按用户要求使用全部55,280个threshold completion，其中21,727个inactive exact-zero点位于`(0,0)`。
  - 完整总体的cross q0.5%/q99.5%约为[-14.73,54.69]、self q99.5%约325.93；active总体对应约[-24.19,88.77]和762.82。两者在视觉有效范围上约有1.6–2.3倍差异，与旧新截图观察一致，但并非同一completion的score被缩放。
  - 旧命令常用`--sample-limit 50000`，当前默认15,000；对全总体均匀抽样时只有约60.7%点为active，进一步降低尾部点在scatter中的可见密度。
- 已知风险/待办：若既要保留完整threshold population又要与旧active-only点云比较，应保持全部点参与decision比例，并在scatter显示层采用分层抽样或单独标注`(0,0)`质量；不能通过删除inactive completion恢复旧视觉尺度。

## 2026-08-24 — Decision散点统计单位澄清

- 改动范围：无绘图代码改动；澄清Decision Region中单点含义，以及exact-zero completion对点云的真实影响。
- 修改文件：仅更新`develop.md`，无代码改动。
- 复核结果：
  - Decision Region不计算step mean；每个散点对应一个`seed × train_step × prompt group × generated completion`，每个seed/step的4个prompt各生成4个answer，因此贡献16个completion-level点。
  - 单点坐标为该completion的`(cross_term, self_term)`；DTV判定由`self+cross>=0`给出，DTV-Loo判定与`cross>=0`同号。
  - inactive exact-zero completion只是在`(0,0)`重复叠加，不会缩放其他active completion的坐标，也不会“压低Decision mean”，因为该图不存在mean聚合。
  - 在新旧命令均为`sample-limit=50000`时，抽样上限不是约2倍视觉差异的主要原因；当前较窄的显式Decision窗口会在抽样前删除窗口外点，all-population零点质量则改变原点附近的视觉密度。
- 已知风险/待办：若同一JSON输入、同一坐标窗口和同一population仍显示约2倍数值差异，需要直接对比两次输出的scatter CSV/代码版本，优先排查旧图是否使用raw term或不同输入文件；不能归因于central coverage。

## 2026-08-24 — Decision点云视觉密度差异定位

- 改动范围：无绘图代码改动；对比历史与当前Decision Region的marker渲染参数，解释共同坐标区间内高密度带看似收缩的问题。
- 修改文件：仅更新`develop.md`，无代码改动。
- 复核结果：
  - 旧版所有类别统一使用`size=9, alpha=0.85`；当前绿色both-keep改为`size=4, alpha=0.24`，红色/灰色改为`size=5, alpha=0.48`。
  - 以`size×alpha`近似单点视觉权重，绿色从7.65降到0.96（约降8倍），红/灰从7.65降到2.4（约降3.2倍）；低密度尾部仍存在，但显著变淡，只有靠近原点的高密度区域会叠加饱和，因此视觉上从约±100收缩为约±50。
  - `completion-central-coverage`仍不参与Decision散点；在新旧均为`sample-limit=50000`时，当前观察主要是marker样式差异，而非score缩放或抽样上限。
- 已知风险/待办：若要与DPO进行论文级直接比较，两个任务必须冻结相同的population、坐标范围、marker size、alpha、sampling和z-order；否则“点云更集中”的视觉结论会混入渲染参数影响。

## 2026-08-24 — GRPO Decision散点样式对齐DPO

- 改动范围：仅对齐Decision Region散点的视觉表达；数据总体、阈值分类、抽样、坐标范围、颜色、boundary和legend内容均保持不变。
- 修改文件：
  - `scripts/plot_grpo_dtv_storyline_diagnostics.py`
  - `develop.md`
- 核心改动：
  - 以`DTV_DPO/plot_dtv_storyline_diagnostics.py::plot_decision_region_scatter`为基准，将GRPO全部decision类别统一设置为`size=9`、`alpha=0.85`、`edgecolors=none`和`rasterized=True`。
  - 删除GRPO此前按类别设置的不同size、alpha和z-order，避免通过颜色深浅或覆盖顺序额外编码密度，并保证与DPO点云视觉可直接比较。
- 验证命令与结果：
  - `python3 -m py_compile scripts/plot_grpo_dtv_storyline_diagnostics.py`：通过。
  - `git diff --check`：通过。
  - 使用隔离环境和五份本地JSONL，以`sample-limit=50000`完整生成01–06图：通过；Decision完整总体55,280点、显示窗口内55,003点、实际绘制50,000点。
  - 人工检查`03_decision_region_scatter.png`：绿色、红色和灰色类别均恢复为与DPO一致的不透明实色点，外围低密度点不再因类别alpha差异而弱化。
- 已知风险/待办：DPO与GRPO若使用不同population、坐标窗口或sample limit，仍不能仅凭点云视觉密度做定量比较；本次只冻结散点渲染属性。

## 2026-08-24 — Conflict与Decision legend冻结

- 改动范围：只调整两张论文图的legend文字，不改变数据、band计算、decision比例统计或散点样式。
- 修改文件：
  - `scripts/plot_grpo_dtv_storyline_diagnostics.py`
  - `develop.md`
- 核心改动：
  - Conflict legend随`--conflict-band-mode`自动显示`Self/Cross-term mean ± std`、`mean ± sem`或`mean`；去掉冗余的系数`1`并统一小写统计量名称。
  - Decision Region legend只保留类别名称，删除括号百分比；完整population的decision fractions继续写入CSV/JSON统计，不改变计算口径。
- 验证命令与结果：
  - `python3 -m py_compile scripts/plot_grpo_dtv_storyline_diagnostics.py`：通过。
  - `git diff --check`：通过。
  - 使用五份本地JSONL、`sample-limit=50000`和`--conflict-band-mode std`完整生成01–06图：通过。
  - 人工检查：Conflict显示`Self-term mean ± std`与`Cross-term mean ± std`且band存在；Decision legend只显示类别与boundary名称，不再显示百分比。
- 已知风险/待办：正式汇报必须保证legend选择与实际`--conflict-band-mode`一致；脚本现已由参数自动保证该一致性。

## 2026-08-25 — Band颜色控制位置说明

- 改动范围：无绘图代码改动；定位Decomposition与Conflict共用band的颜色和透明度控制位置。
- 修改文件：仅更新`develop.md`，无画图代码改动。
- 复核结果：
  - band深浅主要由`_draw_mean_std()`内`fill_between(..., alpha=0.35)`控制；降低alpha会变浅，提高alpha会变深。
  - band色相由文件顶部`COLOR_SELF_FILL=#BDD7F7`、`COLOR_DTV_FILL=#FAD7A0`和`COLOR_LOO_FILL=#F5B5B5`控制。
  - Conflict在`plot_conflict_means()`中分别把`COLOR_SELF_FILL`和`COLOR_LOO_FILL`传给共用绘图函数；修改全局常量或共用alpha会同时影响Decomposition。
- 验证命令与结果：只读代码定位，无需运行绘图。
- 已知风险/待办：如只想调整Conflict而保持Decomposition冻结，应给`_draw_mean_std()`增加独立`band_alpha`参数并仅在Conflict调用处覆盖，不能直接修改共用alpha。

## 2026-08-25 — Decomposition/Conflict联合截尾口径与论文标识讨论

- 改动范围：无绘图代码改动；只读核对五份本地selection JSONL、当前联合分位mask及论文图中的保留率披露方式。
- 修改文件：仅更新`develop.md`，无画图代码改动。
- 复核结果：
  - Decomposition先在全部55,280个completion tuple上，分别计算DTV、self-term和cross-term的中央分位区间，再取三者交集；任一分量越界即整条tuple从趋势均值和band统计中删除。之后才按`seed × step`求completion mean并跨5 seeds求mean与std/SEM。
  - `completion-central-coverage=0.98`时，三个分量区间分别为DTV `[-0.4602,161.6779]`、Self `[0,133.5640]`、Cross `[-8.0233,28.4960]`；联合保留53,514/55,280=`96.805%`，删除1,766=`3.195%`。
  - `completion-central-coverage=0.99`时，联合保留54,401/55,280=`98.410%`，删除879=`1.590%`。
  - Conflict先从原始总体选择11,998个`DTV keeps / DTV-Loo drops` completion，再在该子集内分别计算三个分量的中央分位区间并取联合交集；默认`conflict-central-coverage=0.975`联合保留11,379/11,998=`94.841%`，删除619=`5.159%`；若显式使用0.99，则联合保留11,739/11,998=`97.841%`，删除259=`2.159%`。
  - 论文主图推荐在axes右上角使用中性文本`R = xx.x%`，其中`R`表示联合实际保留率；不建议使用三角、箭头、星号等带方向性或显著性含义的符号。caption需明确：若DTV/Self/Cross任一分量超出其component-wise中央分位区间，整条completion tuple被排除，且该处理只作用于趋势图，不改变实际threshold decision统计。
- 验证命令与结果：使用Python标准库直接读取五份JSONL并复算Pandas线性分位定义、联合mask计数；结果与此前脚本输出的98%/99%联合保留率一致。
- 已知风险/待办：正式论文必须根据最终启动参数动态显示实际联合保留率，不能把名义coverage参数直接当作保留率；若未来实现标识，需提供显式开关并避免与legend重叠。

## 2026-08-25 — Decomposition/Conflict band与联合保留率标识

- 改动范围：统一增强两张均值图的uncertainty band，并在绘图区右下角披露各自联合mask的实际保留率。
- 修改文件：
  - `scripts/plot_grpo_dtv_storyline_diagnostics.py`
  - `develop.md`
- 核心改动：
  - 共用`_draw_mean_std()`的band alpha由`0.35`调整为`0.40`，因此Decomposition与Conflict同步加深。
  - 新增右下角深灰色`R = xx.x%`标识，继承现有serif字体并使用`LEGEND_FS`字号；Decomposition由`len(trend_samples)/len(analysis_samples)`自动计算，Conflict由冲突子集联合mask自动计算，均显示实际联合保留率而非名义central coverage。
  - 新增`--show-retention-notes`/`--no-show-retention-notes`总开关，默认显示并同时控制两张图。
- 验证命令与结果：`python3 -m py_compile scripts/plot_grpo_dtv_storyline_diagnostics.py`与`git diff --check`通过；AST静态检查确认标识位于axes `(0.98,0.03)`、右/下对齐、颜色为`COLOR_DARK_GRAY`、字号为`LEGEND_FS`、保留一位小数，并确认两张图分别接收Decomposition/Conflict实际联合保留率。尝试用本机bundled Python完整渲染时缺少Matplotlib，未安装依赖或改动用户环境。
- 已知风险/待办：右下角标识可能与极少数曲线局部重合；服务器现有DPO作图环境生成正式PDF后，仍需按论文实际缩放尺寸确认可读性。

## 2026-08-25 — Conflict三角与R标识手动调整位置说明

- 改动范围：无绘图代码改动；只读定位Conflict overflow三角控制参数，以及两张图共用`R = xx.x%`标识的位置和字号。
- 修改文件：仅更新`develop.md`，无画图代码改动。
- 复核结果：
  - 黄色Conflict三角由`--conflict-overflow-marker-threshold`控制；当前默认0.0，设置为1.0后不存在`above_upper_fraction > 1.0`的bin，因此可在不修改代码的情况下完全关闭。
  - `R`标识由`_annotate_retained_fraction()`统一控制；axes相对位置为`(0.98,0.03)`，右/下对齐，字号为`LEGEND_FS`，深灰色为`COLOR_DARK_GRAY`。
- 验证命令与结果：使用`nl -ba`核对参数定义、marker筛选条件和annotation函数；无需运行绘图。
- 已知风险/待办：当前Conflict marker没有独立Boolean开关，使用threshold=1.0属于参数层关闭方式；若未来希望命令语义更直观，可新增`--no-show-conflict-overflow-markers`，但本轮按用户要求不修改代码。

## 2026-08-26 — DPO与GRPO/GSM8K跨任务coefficient及过滤图方案分析

- 改动范围：无绘图代码改动；只读解析`../dpo_results`五份DPO decomposition samples/summary与五份GSM8K GRPO selection JSONL，评估可跨任务比较的无量纲coefficient和过滤行为图组。
- 修改文件：仅更新`develop.md`，无画图代码改动。
- 数据口径：
  - DPO使用五份completion/sample级CSV，共144,640个finite training units、每seed 28,928；GRPO/GSM8K使用五份selection JSONL，共55,280个completion、每seed 11,056。
  - 两边均按raw理论阈值定义`DTV keep: self+cross>=0`、`DTV-Loo keep: cross>=0`；跨任务不比较原始score绝对尺度，只比较decision比例与无量纲self/cross几何。
- 核心结果：
  - DPO pooled DTV/LOO drop ratio为6.57%/42.10%，额外LOO过滤差为35.54pp；GSM8K为1.88%/23.59%，差为21.70pp。
  - Self-protection rescue coefficient `P(DTV keep, LOO drop | LOO drop)`：DPO为84.40%，GSM8K为92.01%；五seed均值±sample std分别为84.40±1.38%与92.00±1.02%。
  - 对`DTV keep, LOO drop`冲突unit定义normalized negative-cross strength `kappa=|cross|/(self+|cross|)`；DPO pooled median为0.2173、五seed median均值±std为0.2171±0.0060，GSM8K pooled median为0.1131、五seed为0.1131±0.0041。DPO只有22.7%的冲突`kappa<=0.1`，GSM8K为46.0%；DPO约46.1%不超过0.2，GSM8K约70.2%。
  - 两项seed-level指标在两个任务的五seed间完全分离；若预先指定其中一个作为primary coefficient，10个seed标签的精确双侧置换检验最小p值为2/C(10,5)=0.00794，但该检验只支持分布差异，不证明performance reversal的因果来源。
- 图表建议：主文使用一个三panel机制图而不是三张重复图：(a)按0–100% normalized training progress的DTV/LOO drop-rate dynamics，两个任务使用同一y轴；(b)每任务decision composition或seed-level rescue coefficient，显示五seed点与mean±std；(c)seed-level median kappa点图，必要时附pooled ECDF。当前GRPO-only drop ratio保留到appendix。
- 已知风险/待办：DPO CSV未保存mismatch条件元数据，正式跨任务图前必须从原run路径确认与GRPO `mismatch0p2`条件匹配；DPO与GRPO同时改变算法、任务、training unit和过滤scope，因此coefficient只能支持“task-dependent self-protection”机制一致性。要建立因果关系，仍需matched-retention threshold/ablation或记录被DTV救回样本的reward/advantage utility。

## 2026-08-26 — 跨任务self/cross系数与过滤行为图方案讨论

- 改动范围：无绘图代码改动；基于当前GRPO/DPO score公式和五份GSM8K selection JSONL，讨论可跨任务比较的无量纲系数及过滤比例论文图设计。
- 修改文件：仅更新`develop.md`，无画图代码改动。
- 复核结果：
  - DTV判定为`self+cross>=0`，DTV-Loo判定与`cross>=0`同号；二者差异的核心区域是`cross<0`且`self+cross>=0`。
  - 推荐在该冲突集合上使用无量纲negative-cross strength `rho=|cross|/(self+|cross|)`，而不是Pearson相关或无界`self/|cross|`。`rho`越小表示DTV-Loo因更弱的负cross证据而额外删除样本；它不受DPO/GRPO原始梯度尺度影响。
  - GSM8K五seed的`rho`中位数分别约0.106–0.117，四分位区间大致0.042–0.238；后续必须对DPO用完全相同的unit/conflict定义计算并叠加ECDF，才能检验“DPO负cross更强、GSM8K负cross更接近0”的机制假设。
  - 全threshold population下，五seed DTV过滤率为1.59%–2.18%，DTV-Loo为23.17%–24.05%，DTV-keeps/LOO-drops额外过滤为21.10%–22.28%，both-drop等于DTV过滤且没有LOO-only反向冲突。
  - 推荐过滤行为图用非堆叠的DTV/LOO时间曲线及其差值区域，并补充跨seed paired-dot或decision composition；若采用三panel，则分别展示DTV drop、DTV-Loo drop和DTV-only disagreement。
- 验证命令与结果：使用Python标准库逐份解析五个JSONL，按raw zero threshold复算每seed decision比例与冲突`rho`四分位数；数值与既有总体validation report一致。
- 已知风险/待办：系数分布和过滤行为只能支持机制一致性，不能单独证明最终accuracy差异的因果关系；强因果结论仍需rate-matched threshold/filter ablation。AIME的group size与binary reward不同，后续必须单独验证，不能直接从GSM8K外推。
## 2026-08-24：回答 Appendix 中 GRPO/GSM8K 待确认问题

- 改动范围：仅处理上级目录 `appendix_open_questions.md` 中三项 GRPO/GSM8K 问题；从正式 seeded/group launchers 及其直接配置路径最小化核对 Group Policy-DTV-Loo 的 25% minimum retention、Mismatch-20% 的稳定 hash 近似选择和四 TPU devices mesh 证据；未处理 PPO、AIME 或 DPO 问题，无训练代码或脚本改动。
- 修改文件：`../appendix_open_questions.md`、`develop.md`。
- 验证命令与结果：定点读取 `run_seeded_full.sh`、Group DTV/DTV-Loo launcher、`rl_cluster.py`、`self_inf_loo_trainer.py`、`reward_rank_noise.py`、suite seed 接线和 `sharding.py`；确认正式 Group DTV-Loo 默认 `min_keep_fraction=0.25` 且普通 DTV 无该 cap，Mismatch-20% 使用 prompt-level SHA256 threshold 因而是约 20%，tied-reward selected groups 与 effective groups 分开统计；硬件只能确认 single worker、four TPU devices 与 `(fsdp,tp)=(4,1)`。
- 已知风险/待办：当前本地没有全部五 seed selection logs，不能统计 LOO safeguard 的实际触发次数；缺少 cloud/TPU resource metadata，不能确认 TPU 产品型号。

## 2026-08-26 — 全量DTV/DTV-Loo分数优先的跨实验分析口径

- 改动范围：无画图代码改动；重新按“全量score/过滤结构 → conflict机制”的顺序解析五份DPO sample CSV与五份GRPO/GSM8K selection JSONL。
- 修改文件：仅更新`develop.md`，无画图或训练代码改动。
- 全量结果：
  - DPO/GRPO的exact-zero score mass分别为0.65%/39.30%；DTV与DTV-Loo全量sample score的Spearman相关分别为0.591/0.358，排除exact-zero的敏感性检查为0.593/0.391，差异不是由zero ties单独造成。
  - 95% robust absolute-score ratio `Q95(|DTV|)/Q95(|DTV-Loo|)`分别为2.00/3.83，且两个实验的5-seed区间不重叠：DPO约1.91–2.11，GRPO约3.45–4.22。
  - DPO的DTV/DTV-Loo drop为6.57%/42.10%，decision disagreement为35.54%；GRPO为1.88%/23.59%与21.70%。因此过滤数量本身不能单独解释performance reversal。
  - 同样的central-99%三分量联合mask后，DPO联合保畘98.36%，robust mean为Self/Cross/DTV/LOO=14.75/1.36/16.11/1.36；GRPO保畘98.41%，对应5.50/0.66/6.16/0.88。绝对值受算法和group normalization影响，只作描述，不作主要跨任务coefficient。
- 系数建议：全量主证据用score-rank concordance `rho_score=Spearman(DTV,DTV-Loo)`、robust scale ratio和threshold disagreement；可定义由实际DTV/LOO score构造的signed normalized cross share，其全分布同时编码both-keep、DTV-only与both-drop区域。Conflict `kappa`仅作第二层机制分析。
- 验证命令与结果：使用bundled Python的Pandas/NumPy直接读取144,640个DPO finite units与55,280个GRPO completions，复算分位数、Spearman rank correlation、zero mass、decision composition及central-98/99联合mask；与先前drop/conflict计数一致。
- 已知风险/待办：GRPO原始算术mean被少量超大outlier严重支配（overall Self mean 6943、median 0.884），不能将raw mean当作跨算法机制证据；主文应报告全量无量纲/秩统计，并将central-99 robust mean的联合实际保留率明确披露。

## 2026-08-26 — 简化全量过滤一致性coefficient及zero-mass敏感性检查

- 改动范围：无代码改动；按“GSM8K的DTV与DTV-Loo全量过滤是否更趋同”的教授假设，比较最简单的binary-mask agreement/disagreement及常见重叠系数。
- 修改文件：仅更新`develop.md`，无画图或训练代码改动。
- 主要结果：
  - 全量decision agreement `P(mask_DTV=mask_LOO)`：DPO=64.46%，GRPO/GSM8K=78.30%；等价disagreement为35.54%/21.70%，表面上支持GSM8K的全量决策更趋同。
  - 但GRPO/GSM8K的exact-zero `(self,cross)=(0,0)` mass为39.30%，DPO仅0.65%。仅作敏感性检查、在非零信号unit上重算agreement后，DPO=64.23%，GRPO=64.24%，几乎完全相同。
  - 全量score Spearman也不支持“GSM8K score更相关”：DPO=0.591，GRPO=0.358；排除exact-zero后为0.593/0.391。
  - keep-set Jaccard为DPO=0.620、GRPO=0.779，但drop-set Jaccard反向为0.156/0.080；Cohen kappa为0.176/0.117，phi/MCC为0.311/0.249。因此选择keep-set overlap来支持假设会产生class-choice/cherry-picking风险。
- coefficient建议：若只描述包含zero units的总体过滤行为，用最直接的`A_all=P(mask_DTV=mask_LOO)`或`D_all=1-A_all`，不需要新创复杂系数；若用于解释更新/性能，必须同时报告`A_signal=P(agreement | self+|cross|>0)`或明确披露zero mass。
- 验证命令与结果：用bundled Python基于已复算的全量2×2 decision counts计算agreement、Jaccard、Dice、Cohen kappa和phi；再直接读取五份DPO sample CSV与五份GRPO JSONL对exact-zero/nonzero子集复算decision ratio。
- 已知风险/待办：全量agreement的跨实验差异几乎全由GSM8K的高zero-score mass产生；zero units虽被两个规则保留，但不提供梯度更新，因此不能单独用它们解释performance reversal。性能差异最终仍只能由disagreement units的强度或utility区分。

## 2026-08-26 — Group-GRPO与Pairwise-DPO的全量Self/Cross相对贡献coeficient

- 改动范围：无代码改动；按教授假设重新将问题定义为“group-wise GRPO/GSM8K与pairwise DPO/UltraFeedback的Self/Cross相对几何是否不同”，不先筛选conflict units。
- 修改文件：仅更新`develop.md`，无画图或训练代码改动。
- 建议主系数：对所有`Self+|Cross|>0`的信号unit定义per-unit cross contribution `r_i=|Cross_i|/(Self_i+|Cross_i|)`，实验级coefficient取五seed的sample median/各seed median。该系数有界于[0,1]，0表示Self完全主导，0.5表示两者同量级，1表示Cross完全主导。Exact-zero unit上比例无定义，应单独报告zero mass而非人为设为0。
- 全量结果：
  - 所有nonzero units的pooled median `r`：DPO=0.285，GRPO/GSM8K=0.167。DPO五seed median为0.274–0.299，GRPO为0.159–0.176，区间完全分离。
  - 只按Cross符号做最小条件化、在所有`Cross<0`的unit上（不要求DTV/LOO冲突），median `r^-`：DPO=0.260，GRPO=0.128；五seed范围分别为0.246–0.274与0.121–0.133。
  - 先前conflict-only median为DPO=0.217、GRPO=0.113，与全量及negative-cross子集的方向一致，因此conflict结果可放在全量结果之后作机制细化。
- 解释口径：DPO/UltraFeedback中Cross相对Self约强一倍，负Cross更可能表示实质性pairwise conflict，因此DTV-Loo去除Self保护可能有益；GRPO/GSM8K中Self更主导、Cross相对更弱，仅根据较弱负Cross删除unit更容易过滤，与DTV优势一致。
- 验证命令与结果：用bundled Python直接读发DPO sample CSV与GRPO JSONL，在不做quantile trimming的前提下计算全量nonzero、negative-cross及各seed的`r`分位数；有界比例不受GRPO极端raw magnitude支配。
- 已知风险/待办：该系数支持“Self/Cross相对几何与performance reversal一致”，不能单独证明因果；最有力的out-of-sample验证是对GRPO/AIME计算同一`r`，若AIME在DTV-Loo占优时`r`也更接近DPO，才会显著增强该机制假设。

## 2026-08-26 — Relative-cross coefficient的训练动态及主文/Appendix叙事方案

- 改动范围：无画图代码改动；将每个seed的training progress归一化为0–100%并分5个等宽bin，检验`eta=median(|Cross|/(Self+|Cross|))`在全量nonzero及conflict population中的early-to-late变化。
- 修改文件：仅更新`develop.md`，无画图或训练代码改动。
- 定量结果：
  - GRPO/GSM8K全量nonzero `eta_all`的5-bin seed-mean medians为0.202/0.175/0.160/0.154/0.153，early-to-late变匒-0.048；五个seed的delta全部为负。
  - DPO/UltraFeedback对应为0.248/0.264/0.289/0.327/0.307，early-to-late变化+0.059；五个seed的delta全部为正。趋势为总体上升，但最后一bin较第四bin略回落，不应写成严格单调。
  - GRPO/GSM8K conflict `eta_conf`为0.129/0.115/0.111/0.112/0.105，early-to-late -0.025；DPO为0.201/0.208/0.218/0.233/0.232，early-to-late +0.031。两个实验五seed的delta符号均一致。
  - 肉眼所见raw vertical score gap与相对贡献不等价：绝对gap同时受整体score scale、Cross符号抵消、quantile trimming及y轴影响。主文应以无量纲`eta`为准，不应将“GSM8K gap缩小/DPO gap扩大”作为未校验的主结论。
- 图内标识建议：为避免与已有retention `R=xx%`混淆，系数使用`eta_all`和`eta_conf`。Decomposition可报`eta_all=0.167`，Conflict可报`eta_conf=0.113`；early→late数值更适合放caption，或使用一行紧凑annotation，不应塞入legend。Coefficient使用untrimmed finite nonzero/conflict population，趋势曲线的`R`仍表示quantile mask实际保留率，caption需区分两个population。
- 主文叙事建议：GRPO三panel可独立讲清“全量Cross相对贡献低且随训练下降 → conflict中负Cross更弱且继续下降 → DTV-Loo更可能基于弱负Cross过滤，DTV保留Self信号更合适”。主文只需一句cross-reference指向Appendix的matched DPO图，指出DPO在同一coefficient上展现反向变化且DTV-Loo占优。
- 验证命令与结果：用bundled Python/Pandas读取全部DPO/GRPO sample级记录，按seed内normalized progress分5-bin，先在`seed×bin`内求per-unit ratio median，再跨5 seeds求mean/std；无任何时间平滑或quantile trimming。
- 已知风险/待办：主文不能将relative-cross association表述为因果证明；需在Appendix中使用完全相同的coefficient、population及progress-bin定义复现DPO对照，并在后续AIME上做out-of-sample检验。

## 2026-08-29 — GSM8K原始/robust全量及Conflict correlation分析

- 改动范围：无画图代码改动；对五份GRPO/GSM8K selection JSONL分别计算completion-level、`seed×step`均值、跨5-seed的step曲线以及当前quantile-mask绘图曲线的Pearson/Spearman correlation。
- 修改文件：仅更新`develop.md`，无画图或训练代码改动。
- 原始全量结果：55,280个completions上Self–Cross Pearson/Spearman为0.0036/0.2009，DTV–LOO为0.0069/0.3584；排除exact-zero仅作敏感性检查后为0.0036/0.1232与0.0069/0.3915。Raw Pearson受极端outlier严重支配，五seed的DTV–LOO Pearson从-0.182到0.824，不能用pooled raw Pearson表述稳定关系。
- 原始趋势结果：先在每个`seed×step`内对16 completions求mean、再跨5 seeds求step curve后，Self–Cross Pearson/Spearman为0.0023/0.4024，DTV–LOO为0.0073/0.5087。真正的DTV/LOO per-step drop-ratio curve Pearson/Spearman仅0.2582/0.2646，不支持“过滤判断趋势高度一致”。
- 当前绘图口径：Decomposition使用central-98%三分量联合mask（实际保畘96.805%）后，跨5-seed step curve的Self–Cross Pearson/Spearman为0.4649/0.4236，DTV–LOO为0.6488/0.6083。这只支持moderate positive score-trend concordance，不能称为过滤decision高度相关。
- Conflict结果：原始11,998个`DTV keep/LOO drop` completions上Self–Cross Pearson/Spearman为-0.5830/-0.5748，DTV–LOO为-0.5830/-0.4193；当前central-97.5%联合mask（实际保畘94.841%）的跨5-seed step curve为Self–Cross -0.5866/-0.6206，DTV–LOO -0.4697/-0.5070。负相关部分由条件区域`Cross<0, Self+Cross>=0`的几何选择产生，不能解释为两种decision相关；在该子集中DTV决策恒为keep、LOO恒为drop，decision correlation无定义。
- 分bin风险：central-98%曲线再作50-step bin后，DTV–LOO Pearson可升至0.960，但14个bin的共同时间趋势会机械抬高correlation，不宜将其作为主文的独立机制证据。
- 叙事结论：在不引入DPO的GSM8K主文部分，可写为“DTV与LOO的robust aggregate score trend中度同向，但threshold decisions并不高度一致；LOO的额外删除主要发生在弱负Cross的self-protected units上”。不能仅由score correlation推出DTV-Loo冗余或DTV性能更好。
- 验证命令与结果：使用bundled Python/Pandas直接读取全部JSONL，使用Pandas Pearson及average-rank Spearman复算；联合mask口径与当前画图脚本一致，数据点数和retention与现有validation report一致。
- 已知风险/待办：如果后续在图中增加correlation标识，必须在图注中写明population、联合mask、聚合层级与correlation类型；不应同时展示raw Pearson、Spearman与binned Pearson让读者自行选择。

## 2026-08-29 — Self-protection Remark与DPO/GRPO性能反转的统一叙事

- 改动范围：无代码改动；根据DPO中DTV低过滤率促成DTV-Loo、GRPO/GSM8K中DTV优于DTV-Loo、GRPO/AIME中DTV-Loo优于DTV的完整实验顺序，重构self-protection的理论和经验解释。
- 修改文件：仅更新`develop.md`，无论文正文、画图或训练代码改动。
- 理论结论：由`Self>=0`，DTV与DTV-Loo的结构性分歧区域是`-Self <= Cross < 0`；self-protection是数学性质，不本身表示错误。原Remark中“strongly negatively aligned”过强，因为Cross的绝对负值不等于相对Self的强负证据。
- 统一机制：DTV-Loo应被定义为针对“可靠负Cross被Self掩盖”的targeted correction，而非DTV的普遍升级。当负Cross强且可靠时，self-protection可能救回应过滤unit，LOO有利；当负Cross弱/噪声化而Self有用时，LOO会过滤，DTV有利。
- 实验叙事：DPO/UltraFeedback首先暴露DTV过滤不足5%及self-protection failure mode，由此导出DTV-Loo；GRPO随后给出边界条件，GSM8K中Cross相对Self弱且conflict更接近0，DTV-Loo额外删除可能是over-filtering，而AIME中LOO优势提示任务/reward结构决定负Cross是否可靠。
- Remark修订原则：只陈述分歧区域及context dependence，不在理论Remark内预判self有害。将DPO/GSM8K/AIME的具体机制解释放在实验分析段落。
- 已知风险/待办：当前GSM8K的relative-cross统计与DTV优势一致，但AIME尚未使用同一`eta=|Cross|/(Self+|Cross|)`口径验证。在AIME结果出来前，只能写“consistent with”而不能声称该系数完全解释三组性能结果。

## 2026-08-29 — GSM8K独立叙事中的correlation边界

- 改动范围：无代码、画图或论文正文改动；核对能否在尚未展开DPO对照的GSM8K段落中，以DTV/DTV-Loo correlation解释DTV优势。
- 修改文件：仅更新`develop.md`。
- 结论：现有数据不支持“过滤判断高度相关所以DTV-Loo冗余”的强表述。原始逐step drop-ratio曲线Pearson/Spearman约为0.258/0.265；central-98% robust聚合后的DTV/LOO score趋势Pearson/Spearman约为0.649/0.608，只能称中度同向。全量decision agreement 78.30%又被39.30%的exact-zero units明显抬高，在nonzero信号unit上仅64.24%。
- 建议叙事：Self-protection是DTV与DTV-Loo产生分歧的数学机制，而不是预设为有害。GSM8K中负Cross相对Self较弱（`eta_all=0.167`、`eta_conf=0.113`），因此LOO的额外删除更可能由弱负Cross触发，DTV保留Self信号与其性能优势一致；DPO与AIME只在后续对照中用于验证何时负Cross更强或更可靠。
- 已知风险/待办：AIME尚未按完全相同的`eta`、decision-disagreement和zero-mass口径复算；在此之前不能声称relative-cross机制已经因果解释所有性能反转。

## 2026-08-29 — Relative cross contribution的DPO对照与论文放置建议

- 改动范围：无代码、画图或论文正文改动；整理相同`eta=median(|Cross|/(Self+|Cross|))`定义下的DPO/UltraFeedback与GRPO/GSM8K对照，并确定论文中定义位置。
- 修改文件：仅更新`develop.md`。
- 对照结果：在untrimmed finite nonzero sample-level population上，DPO/UltraFeedback的`eta_all=0.285`，GRPO/GSM8K为0.167，DPO约为GSM8K的1.71倍；五seed median范围分别为0.274–0.299与0.159–0.176且不重叠。在DTV-keep/LOO-drop conflict population上，`eta_conf`分别为0.217与0.113，DPO约为1.92倍。
- 论文建议：该量是事后机制诊断而非DTV/DTV-Loo算法组成，不放核心Methods；在首次使用它的Empirical Analysis/Diagnostic Metrics小段正式定义，主文报告核心数值，Appendix说明population、zero-denominator排除、seed汇总和敏感性检查。若未来把它用于自动选择DTV或DTV-Loo，才升级到Methods。
- 已知风险/待办：这些跨设置差异与性能反转一致但不构成因果证明；AIME仍需同口径复算，才能形成DPO/GSM8K/AIME三点的out-of-sample证据链。

## 2026-08-29 — Remark、DTV-lambda与GSM8K定性/定量分析方案

- 改动范围：无代码、画图或论文正文改动；评估如何在不改变Self-Protection Remark及DTV-lambda核心内容的前提下，加入GSM8K中DTV优于DTV-Loo的机制分析。
- 修改文件：仅更新`develop.md`。
- Remark建议：保留`Self>=0`、分歧边界与context dependence；将“strongly negatively aligned”弱化为“negatively aligned”，并明确self-protection是结构性质而非预设有害，其效用取决于负Cross的相对强度与可靠性。
- DTV-lambda建议：补充`d_lambda=c+lambda s`及`lambda`控制self-protection强度/keep-region大小的解释；保留`lambda=1/0`对应DTV/DTV-Loo及不额外调参的原结论。
- GSM8K证据方案：主文优先报告DTV/LOO drop 1.88%/23.59%、decision disagreement 21.70%、`eta_all=0.167`、`eta_conf=0.113`及其随训练下降；DPO对照为`eta_all=0.285`、`eta_conf=0.217`并随训练上升。Correlation只可作辅助：GSM8K robust score Spearman约0.608是中度同向，原始drop-ratio Spearman约0.265，不足以声称过滤判断高度一致。
- 图建议：若保留现有三panel，在decomposition/conflict分别标`eta_all`/`eta_conf`，并另增batch-wise DTV/LOO drop-rate panel；更聚焦的主文三panel可改为batch filter rate、relative-cross trajectory和decision region，现有decomposition/conflict移Appendix。
- 已知风险/待办：教授批注中的“why DTV-Loo is better in this setting”与前句GSM8K上DTV占优矛盾，应确认或按上下文更正为“why DTV is better”；不能使用50-step bin后约0.96的相关性作为主证据，因为14个bin的共同时间趋势会机械抬高correlation。

## 2026-08-29 — GSM8K六panel证据链与第三张新增图选择

- 改动范围：无代码或画图改动；在保留decomposition、conflict和decision-region三panel的前提下，确定额外三panel的非重复信息职责及主文/Appendix分工。
- 修改文件：仅更新`develop.md`。
- 新增panel建议：第一张为batch/bin-level DTV与DTV-Loo drop-rate dynamics，并以两曲线间区域表示DTV-keep/LOO-drop的额外删除；第二张为`eta_all`与`eta_conf`的训练动态；第三张为跨设置的coefficient summary/forest plot，以相同口径并列GSM8K、DPO及后续AIME的五seed `eta_all`/`eta_conf`和误差，从而直接检验机制指标是否与DTV/DTV-Loo胜负一致。
- 选择理由：DTV-vs-LOO score scatter或correlation图与现有Self/Cross decision region仅是线性换坐标，且现有correlation不支持“GSM8K高度一致”；agreement heatmap又受GSM8K 39.3% exact-zero mass影响。跨设置summary是现有三panel缺失的比较性证据，不重复几何机制。
- 版面建议：主文分为两个三联图——机制图（decomposition/conflict/region）与行为/比较图（filter dynamics/eta dynamics/cross-setting summary）；DPO完整对应三panel放Appendix，但主文summary保留DPO系数点以闭合性能反转故事。
- 理想增强：若未来重训能记录sample-level reward/advantage，decision-conditioned utility distribution是唯一能直接检验DTV-only units是否有用的结果图，可替换cross-setting summary或作为额外panel；当前分数几何只能支持“consistent with”，不能证明保留样本产生性能收益。

## 2026-08-29 — GSM8K-only新增panel修订：eta动态与DTV-lambda敏感性

- 改动范围：无代码或画图改动；根据该论文位置只能讨论GRPO/GSM8K的约束，取消跨DPO/AIME summary panel，细化新增第二、第三图的计算定义。
- 修改文件：仅更新`develop.md`。
- Eta动态定义：对每个finite nonzero completion计算`r=|Cross|/(Self+|Cross|)`；在每个`seed×time-bin`内分别对全部nonzero units及`Cross<0, Self+Cross>=0` conflicts取median，再跨5 seeds求mean及std/SEM，形成`eta_all(t)`和`eta_conf(t)`两条折线。该有界ratio无需quantile trimming，exact-zero只因分母为0而不进入ratio，仍保留在drop统计中。
- 第三图建议：GSM8K-only的`DTV-lambda retention path`。定义`d_lambda=c+lambda s`及`A(lambda)=P(c<0, c+lambda s>=0)`，横轴`lambda in [0,1]`、纵轴相对DTV-Loo的additional retained ratio；`A(0)=0`，`A(1)=21.70%`。等价地对conflict unit定义临界`lambda_i^*=|c_i|/s_i`并画ECDF；由`eta_conf=0.113`得到中位`lambda^*≈0.127`，说明约一半self-protected conflicts在恢复约13%的Self权重时已改变决策。
- 解释边界：lambda-retention图证明弱负Cross对Self权重高度敏感，并与DTV端点性能优势一致，但不能仅由分数几何证明被保留unit具有更高下游utility。最强验证仍是lambda性能ablation或decision-conditioned sample-level reward/advantage/evaluation influence。

## 2026-08-29 — DTV-lambda离线敏感性与重训边界

- 改动范围：无代码或画图改动；明确现有selection JSONL能支持的DTV-lambda分析与必须重训的结论边界。
- 修改文件：仅更新`develop.md`。
- 结论：现有每completion的`Self=s`和`Cross=c`足以离线复算任意`lambda in [0,1]`的`d_lambda=c+lambda s`、keep/drop、additional retention及critical `lambda*=|c|/s`，无需新增训练数据。
- 限制：该曲线是固定已观测trajectory上的counterfactual decision sensitivity；若JSONL来自DTV-Loo run，不能代表中间lambda实际训练后会访问的样本/模型trajectory。要绘制最终accuracy/reward/loss随lambda变化或声称某个中间lambda最优，必须对每个lambda独立多seed重训。

## 2026-08-29 — Lambda曲线92%条件分母澄清

- 改动范围：无代码或画图改动；澄清92%不是DTV drop ratio，而是以DTV-Loo dropped units为分母的conditional rescue fraction。
- 修改文件：仅更新`develop.md`。
- 数值关系：全体unit中DTV drop约1.88%，DTV-Loo drop约23.59%，DTV-keep/LOO-drop约21.70%；因此`21.70/23.59≈92.0%`表示LOO删除unit中约92%被DTV保留，剩余约8%为both-drop。
- 可视化建议：为避免分母混淆，lambda敏感性主图优先画全体样本口径`D(lambda)=P(c+lambda s<0)`，端点为`D(0)=23.59%`和`D(1)=1.88%`；或画unconditional additional retention `A(lambda)`，端点为0和21.70%。92%只放caption作为条件解释。

## 2026-08-29 — 新增Relative-Cross dynamics与DTV-lambda path绘图

- 改动范围：仅向GRPO/GSM8K诊断脚本追加两张独立论文图及对应CSV/JSON诊断；未修改已有01–06图的函数、默认参数、计算、文件名或视觉设置。
- 修改文件：`scripts/plot_grpo_dtv_storyline_diagnostics.py`、`develop.md`。
- 新增图：`07_relative_cross_contribution_dynamics.{png,pdf}`按`seed×step-bin`分别计算全部nonzero unit与DTV-keep/LOO-drop conflict的sample-level`|Cross|/(Self+|Cross|)` median，再跨5 seeds画mean及可选std/SEM/none band；`08_dtv_lambda_retention_path.{png,pdf}`在固定已观测trajectory上离线复算`D(lambda)=P(Cross+lambda Self<0)`，端点对应DTV-Loo与DTV。
- 新增参数：`--relative-cross-bin-size`、`--relative-cross-band-mode`、`--relative-cross-y-limits/ticks`、`--lambda-grid-size`、`--lambda-band-mode`、`--lambda-y-limits/ticks`。默认字号、serif字体、figure/axes size、线宽、颜色、band alpha和savefig路径均复用现有常量/函数。
- 验证命令与结果：`python3 -m py_compile scripts/plot_grpo_dtv_storyline_diagnostics.py`通过；`git diff --check`通过；用标准库直接读取本地五份JSONL复核55,280 completions，得到LOO/DTV drop=23.589%/1.885%、additional retention=21.704%、`eta_all=0.16688`、`eta_conf=0.11314`，与既有统计一致。当前本机Python缺少Matplotlib/Pandas/NumPy，未能在本机完整渲染；需在用户原DPO虚拟环境执行端到端命令。
- 已知风险/待办：lambda图是offline decision sensitivity而非中间lambda重训性能；Relative-Cross ratio仅因`0/0`无定义排除exact-zero units，drop/lambda过滤统计仍保留这些units。

## 2026-08-29 — Relative-Cross视觉修订与lambda主文适用性复核

- 改动范围：本轮仅讨论，不修改画图代码；复核Relative-Cross图的bin聚合、标签/颜色及lambda图能否支持“DTV update更优”的结论。
- 修改文件：仅更新`develop.md`。
- Relative-Cross结论：当前实现确实使用50-step bins；每个`seed×bin`先对sample-level ratio取median，再跨seed求mean/std或SEM。建议y轴写`Relative cross-term contribution`或`Cross-term contribution eta`，legend简化为`All`/`Conflicts`，公式`eta=median(|C|/(S+|C|))`用深灰色放左下角；配色优先灰色All+红色Conflicts，若强调群体也可用绿+红。
- Lambda结论：当前drop-vs-lambda曲线只证明filter sensitivity，不能证明被保留unit具有更高utility或DTV update direction更优，主文不应让它承担该结论。若无新训练数据，优先用现有normalized conflict-strength ECDF展示弱负Cross分布（median 0.113；46.0%不超过0.1、70.2%不超过0.2），并结合已观测DTV端点性能写`consistent with`；若需直接证明utility，必须增加decision-conditioned sample reward/advantage/eval influence或lambda性能ablation。

## 2026-08-29 — Relative-Cross dynamics定稿与ECDF新增

- 改动范围：保持已有01–06图和08 DTV-lambda图的计算及视觉设置不变；调整07 Relative-Cross dynamics的论文标签与默认bin，并新增09 Relative-Cross contribution ECDF。
- 修改文件：`scripts/plot_grpo_dtv_storyline_diagnostics.py`、`develop.md`。
- 07图调整：默认`--relative-cross-bin-size`由50改为20；纵轴简化为`Cross-term contribution`；legend简化为`All`和`Conflicts`；全部样本曲线使用深灰色，conflict曲线使用红色；图内不放公式，公式留给caption；std/SEM/none band仍由既有参数控制。
- 09图定义：在同一untrimmed finite population上逐completion计算`|Cross|/(Self+|Cross|)`；仅因分母为0而排除exact-zero unit，分别画全部nonzero units与DTV-keep/LOO-drop conflicts的ECDF。输出`09_relative_cross_contribution_ecdf.{png,pdf}`、逐点CSV和summary JSON。
- 新增参数：`--relative-cross-ecdf-x-limits`与`--relative-cross-ecdf-x-ticks`；默认显示完整`[0,1]`区间。ECDF及07图都不做completion quantile trimming，不改变DTV/DTV-Loo过滤decision。
- 验证命令与结果：`python3 -m py_compile scripts/plot_grpo_dtv_storyline_diagnostics.py`通过；`git diff --check`通过。另用标准库直接读取本地五份JSONL复核55,280 completions，其中21,727个exact-zero denominator不进入ratio；ECDF的All/Conflicts样本数为33,553/11,998，中位数为0.16688/0.11314；Conflicts中不超过0.1/0.2/0.25的比例为46.03%/70.20%/78.12%。本机系统Python及Codex bundled Python均缺少Matplotlib，未能本地完整渲染；需在用户原DPO虚拟环境执行端到端命令。
- 已知风险/待办：ECDF描述的是score geometry及弱负Cross的分布，不直接证明被DTV保留的unit带来更高下游utility；论文应使用`consistent with`，并由已观测DTV性能结果闭合叙事。

## 2026-08-29 — GSM8K三张新增图的证据链复核

- 改动范围：本轮仅讨论，不修改画图代码；重新界定Relative-Cross、弱负Cross动态与过滤比例三张图各自回答的问题，以及它们能否支持GSM8K中优先DTV的结论。
- 修改文件：仅更新`develop.md`，无画图或训练代码改动。
- 建议证据链：第一图用relative Cross contribution动态说明Cross相对Self持续变弱；第二图在`DTV keep/LOO drop`或全部`Cross<0`population上画负Cross原始分数/绝对值的median及IQR随训练变化，直接说明负证据靠近0；第三图用DTV drop与additional LOO drop的bin级stacked ratio说明LOO对弱负Cross实施了大量额外删除。
- 逻辑边界：三图加上已报告的DTV优于DTV-Loo最终性能，可以支持“LOO在该regime可能over-filter，保留Self-supported units与DTV优势一致”；过滤比例本身不能证明额外删除导致performance下降，也不能把DTV称为已被证明最优的update direction。若要作因果表述，需要DTV/LOO训练性能曲线、decision-conditioned utility或lambda重训ablation。
- 表述建议：强调`LOO drops iff Cross<0`而`DTV drops iff Self+Cross<0`；当`Cross`只是接近0的弱负数且`Self`明显更大时，LOO的hard-zero decision主要由弱负证据的符号触发，而DTV要求负证据足以抵消Self，因此在GSM8K中更保守地保留有Self支持的unit。
- 已知风险/待办：第二图需统一population、outlier规则和跨seed聚合口径；DPO过滤比例若在该正文位置尚未展开，不应用作GSM8K主图的必要前提，可在后续DPO/Appendix matched analysis中验证该机制是否反转。

## 2026-08-29 — GSM8K弱负Cross向零集中数据核验

- 改动范围：本轮只分析五份原始selection JSONL，不修改画图或训练代码；分别检查DTV-keep/LOO-drop conflicts与全部`Cross<0`units的原始Cross分布随训练变化。
- 修改文件：仅更新`develop.md`，无画图代码改动。
- Conflict结果：早期step 1–100的`|Cross|` median/IQR为0.941/[0.301,2.639]，后期step 592–691降为0.340/[0.120,0.884]；`|Cross|<=0.5`比例从35.6%升至60.9%，`<=1.0`从52.0%升至77.6%。五个seed的early→late median均下降，后期/早期比为0.233–0.439；20-step bin内median与step的各seed Spearman为-0.424至-0.719。
- 全部负Cross对照：早期`|Cross|` median/IQR为1.095/[0.346,3.316]，后期为0.376/[0.128,1.009]；五seed均下降且20-step Spearman为-0.438至-0.789，说明该现象不是只由conflict条件区域机械产生。
- Relative结果：Conflict的relative Cross contribution median由早期0.131降至后期0.107，方向一致但变化幅度小于raw negative magnitude。
- 结论边界：数据支持“典型负Cross分布向0集中”，但不支持“raw mean单调趋近0”；raw conflict mean早期/中期/后期为3.443/0.901/1.572，后期仍受少量极值影响。因此若新增专门图，应优先使用20-step `median(|Cross|)`及IQR，或early/middle/late distribution，而不是raw mean±std。
- 已知风险/待办：固定阈值`|Cross|<=0.5/1.0`仅作GSM8K内部描述，跨任务比较需使用relative contribution或匹配尺度；主文仍只能将弱负Cross、额外过滤与DTV性能优势表述为机制一致性而非因果证明。

## 2026-08-29 — 新增20-step弱负Cross动态与Relative legend调整

- 改动范围：新增一张DTV-keep/LOO-drop conflict的弱负Cross动态论文图；仅调整07 Relative-Cross图legend布局，其他已有图的计算与视觉设置保持不变。
- 修改文件：`scripts/plot_grpo_dtv_storyline_diagnostics.py`、`develop.md`。
- 新增图：`10_weak_negative_cross_dynamics.{png,pdf}`。默认每20 training steps分bin；每个`seed×bin`先计算`|Cross|`的p10/p25/median/p75/p90，再跨seed等权平均对应quantile；红色median线与IQR band始终显示，p10–p90竖直whiskers由参数选择。
- 新增参数：`--weak-negative-bin-size`（默认20）、`--weak-negative-y-limits`、`--weak-negative-y-ticks`和`--show-weak-negative-whiskers`。未显式给y limits时，根据当前显示的IQR或p10–p90自动给出不截断范围。
- 07图调整：legend改为顶部居中、一行两列；曲线、bin计算、band和输出文件不变。
- 验证命令与结果：`python3 -m py_compile scripts/plot_grpo_dtv_storyline_diagnostics.py`与`git diff --check`均通过。使用标准库按新增图的`seed×20-step bin`等权quantile口径复核35个bins：首bin p10/p25/median/p75/p90为0.174/0.477/1.318/3.624/9.028，末bin为0.046/0.116/0.370/1.083/2.449，确认median及整个分布区间均明显向0收缩。当前本机Python缺少Matplotlib/Pandas，实际渲染仍需用户DPO环境。
- 已知风险/待办：该图使用seed-balanced quantile aggregation，caption需注明band是completion分布的IQR而不是跨seed std/SEM；raw magnitude只适合GSM8K内部解释，跨任务仍应使用无量纲relative contribution。

## 2026-08-29 — 弱负Cross图legend与论文样式复核

- 改动范围：仅调整`10_weak_negative_cross_dynamics`的legend布局与项目顺序，不修改bin、quantile或任何数据计算。
- 修改文件：`scripts/plot_grpo_dtv_storyline_diagnostics.py`、`develop.md`。
- Legend调整：顶部居中、单行最多三列，顺序固定为`Median`、`IQR`、`p10-p90`；未启用`--show-weak-negative-whiskers`时不虚构第三项，legend保持同一行的两项。
- 样式复核：figure size复用`MAIN_FIGSIZE=(5.9,5.2)`；轴标题/刻度/legend分别复用`LABEL_FS=24`、`TICK_FS=22`、`LEGEND_FS=19`；median主线复用`LINE_W=1.0`；IQR band透明度0.40与现有decomposition/conflict band一致；spine 0.9、grid 0.7及axes position均由`style_axes`统一。p10–p90 whisker线宽0.7、alpha 0.35，作为次级分布提示有意弱于主线。
- 验证命令与结果：`python3 -m py_compile scripts/plot_grpo_dtv_storyline_diagnostics.py`与`git diff --check`均通过；复核确认08 DTV-lambda legend仍为原来的右上角，只有10弱负Cross图使用新的顶部三列布局。
- 已知风险/待办：三列legend只有启用whiskers时包含三项；否则显示Median与IQR两项，避免图例声明未绘制的统计量。

## 2026-08-29 — 弱负Cross纵轴标题简化建议

- 改动范围：本轮仅讨论，不修改画图代码。
- 修改文件：仅更新`develop.md`，无画图代码改动。
- 建议：由于该图population已限定为`DTV keep/LOO drop`且必有`Cross<0`，纵轴优先简写为数学记号`|c|`；若希望图脱离caption也能独立理解，可用`Negative Cross magnitude`。不建议仅写`Cross magnitude`，否则无法看出只统计负Cross。
- Caption要求：若采用`|c|`，caption需明确`c<0`且population为DTV-only conflicts，并说明线/band/whisker分别是median、IQR与p10–p90。
- 验证命令与结果：无代码改动，无需执行测试。
- 已知风险/待办：记号必须与正文Cross-term符号一致；若正文使用`c_j^{(t)}`，可将纵轴写成`|c_j^{(t)}|`。

## 2026-08-29 — Cross贡献与弱负Cross指标简定义

- 改动范围：本轮仅总结论文指标定义，不修改代码。
- 修改文件：仅更新`develop.md`，无画图或训练代码改动。
- 定义：Cross-term contribution为`|c|/(s+|c|)`，衡量Cross相对Self与Cross总幅度的占比；negative Cross-term magnitude为`|c|=-c`（仅在`c<0`population上），衡量负Cross证据的绝对强度。
- 解释：前者越接近0表示Self主导，后者越接近0表示负Cross虽为负但证据很弱。
- 验证命令与结果：无代码改动，无需测试。

## 2026-08-30 — 新建精简版GRPO DTV storyline绘图脚本

- 改动范围：从`plot_grpo_dtv_storyline_diagnostics.py`完整复制生成独立的`plot_grpo_dtv_storyline.py`，原诊断脚本未修改；保留01/02/03/04/07/10六张图，移除05 log-log、06 normalized conflict strength、08 DTV-lambda retention path和09 relative-cross ECDF的专用绘图函数、参数、主流程调用及报告字段。
- 修改文件：`scripts/plot_grpo_dtv_storyline.py`、`develop.md`。
- 绘图调整：所有保留图暂时移除legend；统一figure宽度为5.9英寸，高度由5.2缩放为3.12英寸（0.6倍），并同步缩放axes box aspect以避免横轴被压窄。新增共享`--bin`参数（默认20），仅在Decomposition与Conflict完成原有population筛选、retention、quantile mask、逐step/跨seed聚合及可选display smoothing之后，对最终显示曲线做等宽step-bin平均；原始逐step CSV和retention/overflow诊断保持原口径。
- Decision region调整：删除DTV与DTV-Loo两条虚线boundary；所有散点统一为绿色，marker面积由9缩小为7.2（0.8倍）；Both keep、DTV keep/LOO drop和Both drop背景分别使用50%透明浅粉、浅橙和浅灰。
- 验证命令与结果：`python3 -m py_compile scripts/plot_grpo_dtv_storyline.py`通过；`git diff --check`通过；AST检查确认新脚本无任何legend调用或05/06/08/09输出路径、decision region无虚线且marker/color/fill常量正确；对13个基础数据处理函数与原脚本逐一AST对比均完全一致；纯DataFrame测试确认`--bin`对应的最终分箱按step中心和各显示列均值聚合；figure size解析为`(5.9, 3.12)`。
- 已知风险/待办：当前系统Python和Codex bundled Python均缺少Matplotlib，无法完成实际PNG/PDF端到端渲染及视觉验收；需在原训练/绘图环境运行新脚本，后续再根据沟通补legend并微调统一`--bin`默认值或背景透明度。

## 2026-08-30 — Storyline画布、统一bin与Decision Region视觉修订

- 改动范围：仅调整精简版`plot_grpo_dtv_storyline.py`的显示参数、统一bin入口、Decision Region视觉编码和三个纵轴标题；原始`plot_grpo_dtv_storyline_diagnostics.py`及基础样本处理、retention、quantile mask和跨seed聚合逻辑均未修改。
- 修改文件：`scripts/plot_grpo_dtv_storyline.py`、`develop.md`。
- 画布与线宽：figure宽度仍为5.9英寸，高度缩放由初版的0.6倍提高到0.7倍，即3.64英寸；axes box aspect同步调整。所有主折线共用`LINE_W=1.5`，Decision Region边界单独固定为1.0。
- Bin参数：`--bin`默认值改为10并统一控制Decomposition、Conflict、Relative Cross和Weak Negative四类折线图；`--drop-bin-size`默认值改为10并只控制Drop Ratio柱状图。移除独立的`--relative-cross-bin-size`和`--weak-negative-bin-size`参数，输出summary仍记录各图实际收到的统一bin值。
- Decision Region：恢复`Cross=0`红色虚线DTV-Loo边界和`Self+Cross=0`橙色虚线DTV边界，线宽均为1.0；浅粉、浅橙和浅灰region底色取消alpha透明度；所有散点改为不透明深蓝色`COLOR_SELF`，marker面积保持7.2。
- 标题调整：Conflict纵轴改为`Con. case score`；Relative Cross纵轴改为`Cross-term Contrib.`；Weak Negative纵轴采用`Neg. cross-term magnitude`，其中只缩写Negative以兼顾长度和可读性。
- 验证命令与结果：`python3 -m py_compile scripts/plot_grpo_dtv_storyline.py`与`git diff --check`通过；mock-import参数测试确认`--bin=10`和`--drop-bin-size=10`默认值及两个旧独立bin参数已移除；AST检查确认四个折线调用统一接收`args.bin`、柱状图接收`args.drop_bin_size`、两条边界颜色/虚线/1.0线宽正确、region fill无alpha；与本轮修改前HEAD对比确认13个基础数据处理函数完全一致；figure size为约`(5.9, 3.64)`且主折线宽度为1.5。
- 已知风险/待办：当前可用Python环境仍缺少Matplotlib，未执行实际PNG/PDF渲染；需要在原绘图环境重点检查不透明region底色是否压低深蓝散点可读性，以及`Con.`是否在论文语境中足够明确，必要时可改为更清晰的`Conflict case score`。

## 2026-08-30 — Decision边界层级与横轴标题间距调整

- 改动范围：仅调整精简版storyline图的绘制层级和统一横轴标题间距，不修改任何数据处理、bin、颜色、线宽或输出文件。
- 修改文件：`scripts/plot_grpo_dtv_storyline.py`、`develop.md`。
- 视觉调整：Decision Region中`Cross=0`红色DTV-Loo虚线和`Self+Cross=0`橙色DTV虚线的`zorder`由3提高到8，高于散点的5，确保边界覆盖显示在点上方；所有图通过共用`style_axes()`将横轴标题`labelpad`由10降为8，即向横轴靠近2 points。
- 验证命令与结果：`python3 -m py_compile scripts/plot_grpo_dtv_storyline.py`与`git diff --check`通过；AST检查确认两条Decision边界`zorder=8`、散点`zorder=5`且统一横轴`labelpad=8`。
- 已知风险/待办：当前环境仍缺少Matplotlib，未实际渲染验证边界覆盖和标题视觉距离；如虚线仍受高密度点影响，可后续增加虚线不透明度或略微加粗，但本轮保持用户指定线宽1.0。

## 2026-08-30 — Decision粉色区域匹配Weak Negative band

- 改动范围：仅修改精简版storyline的Decision Region粉色区域视觉颜色，并讨论Weak Negative p10-p90的替代展示；未修改分位数计算或Weak Negative绘图代码。
- 修改文件：`scripts/plot_grpo_dtv_storyline.py`、`develop.md`。
- 颜色调整：Weak Negative的IQR band使用`COLOR_LOO_FILL=#F5B5B5`和`alpha=0.40`，其在白底上的等效可见实色约为`#FBE1E1`；新增`COLOR_LOO_BAND_SOLID=#FBE1E1`并用于Decision Region的Both-keep粉色区域，从而在不重新引入region透明度的前提下匹配band观感。
- 验证命令与结果：`python3 -m py_compile scripts/plot_grpo_dtv_storyline.py`与`git diff --check`通过；AST检查确认Decision粉色区域使用新实色，Weak Negative IQR仍保持原`COLOR_LOO_FILL`和`alpha=0.40`。
- 已知风险/待办：等效色按白色axes背景计算；若未来更改axes背景色，两处视觉颜色会再次产生偏差。p10-p90细竖线的替代方案本轮只讨论，待确认后再实施。

## 2026-08-30 — Weak Negative双band与密度表达方案讨论

- 改动范围：本轮仅讨论Weak Negative Cross dynamics的分布表达，不修改绘图或数据代码；`scripts/plot_grpo_dtv_storyline.py`保持不变。
- 修改文件：仅更新`develop.md`，无代码改动。
- 推荐方案：删除逐bin的p10-p90竖直whisker，改为浅色p10-p90外层band、较深p25-p75 IQR内层band和1.5宽median线。建议外层alpha约0.15–0.18，内层alpha约0.50–0.55，使中心50%区域明显更深，同时保留尾部分布范围。
- 密度方案判断：真正按KDE/直方密度连续着色能直接展示0附近的高密度，但在time-bin×magnitude二维图中需要决定每bin还是全局归一化、seed权重和带宽，容易引入额外视觉/统计选择；若仍保留折线动态图，分位数fan比密度热图更稳健、caption更清楚。双band的深浅只能表达嵌套概率覆盖，不应称为精确density。
- 强调近零建议：主图使用双band时保持y轴从0开始，让深色IQR和median贴近0的收缩成为视觉重点；若需要更直接证明“绝大多数接近0”，可另用单侧p75/p90上界带或分布/ECDF图，但不要把任意固定近零阈值当作自然定义。
- 验证命令与结果：无代码改动，无需执行测试。
- 已知风险/待办：p10-p90会受右侧长尾影响并可能拉高视觉范围；正式实施前需在实际图上比较内层alpha 0.50与0.55，并确认caption明确band是completion分布分位数而非跨seed置信区间。

## 2026-08-30 — Weak Negative嵌套双band实现

- 改动范围：按确认方案修改Weak Negative Cross dynamics的分布可视化，不改变`seed×bin`分位数计算、统一`--bin`入口或其他图。
- 修改文件：`scripts/plot_grpo_dtv_storyline.py`、`develop.md`。
- 绘图调整：删除每个bin的p10-p90竖直whisker及`--show-weak-negative-whiskers`开关；始终绘制`p10-p90`浅外层band（`COLOR_LOO_FILL`、alpha 0.16）、`p25-p75`较深IQR内层band（同色、alpha 0.42）和线宽1.5的红色median。两层重叠区域的有效视觉alpha约0.51，使中心50%更突出。
- 自动范围与报告：未指定`--weak-negative-y-limits`时统一按p90上界加8%留白，确保外层band不裁切；summary JSON改为记录外/内band名称和alpha，不再记录whisker布尔开关。
- 验证命令与结果：`python3 -m py_compile scripts/plot_grpo_dtv_storyline.py`与`git diff --check`通过；AST检查确认无`vlines`/whisker参数引用，两个`fill_between`分别使用p10-p90 alpha 0.16和p25-p75 alpha 0.42，median继续使用`LINE_W=1.5`，自动上界使用p90。
- 已知风险/待办：当前环境缺少Matplotlib，未实际渲染比较双band层次；p90仍可能受长尾抬高y轴，若主图中近零区域被压缩，可后续显式设置`--weak-negative-y-limits`或讨论断轴/对数尺度，但不应静默裁剪外层band。

## 2026-08-30 — Decision三区域配色与Drop Ratio灰色修订

- 改动范围：调整精简版storyline的Decision Region三区域视觉编码和Drop Ratio柱状图颜色，并讨论是否需要为非conflict区域增加图；不修改区域分类、drop ratio计算或基础数据处理。
- 修改文件：`scripts/plot_grpo_dtv_storyline.py`、`develop.md`。
- Decision配色：Both keep使用浅绿色底`#D9F0D3`和深绿色点`COLOR_DARK_GREEN=#017340`；DTV keep/DTV-Loo drop conflict使用与Weak Negative band白底观感一致的浅粉底`#FBE1E1`和深红点`#D62728`；Both drop保持浅灰底`#C7C7C7`并使用深灰点`#4D4D4D`。理论上在`Self>=0`下不会出现的DTV drop/LOO keep异常点保留深蓝fallback，避免静默丢点。
- Drop Ratio配色：DTV drop柱由深绿色改为深灰色`#4D4D4D`；Additional DTV-Loo drop继续使用原深红色配合alpha 0.62的粉色观感；分箱、堆叠高度和CSV不变。
- 对照图讨论：不建议把三个region的relative Cross contribution直接作对比证据，因为conflict条件必然给出`|C|/(S+|C|)<=0.5`，both-drop条件必然给出该比值`>0.5`，这种分离主要是决策边界的代数结果。Drop Ratio图已经给出both-drop与conflict随时间的比例，both-keep是剩余比例；Decision scatter也已展示三者几何分布。
- 推荐补充：若只用现有score日志，可在Appendix比较conflict与both-drop的raw negative `|Cross|`时间分布，作为“弱负Cross vs 足以抵消Self的负Cross”描述性对照，但需注明部分差异来自条件选择。若要证明保留conflict units导致DTV性能更好，优先增加region-conditioned reward/advantage/evaluation influence；当前日志没有这类utility字段，因此现有证据只能写成与DTV优势一致而非因果证明。
- 验证命令与结果：`python3 -m py_compile scripts/plot_grpo_dtv_storyline.py`与`git diff --check`通过；AST检查确认三个常见region的点色和底色映射正确，Decision边界仍在点上方，Drop Ratio仅替换DTV柱颜色且Additional柱颜色/alpha保持不变。
- 已知风险/待办：当前环境缺少Matplotlib，未实际渲染检查深绿/深红/深灰点在不透明浅底上的对比度；若未来数据出现DTV drop/LOO keep点，应单独核查`Self>=0`不变量而不是把它并入三个理论区域。

## 2026-08-30 — 横轴标题再次靠近2 points

- 改动范围：仅调整精简版storyline所有图共用的横轴标题间距，不修改数据、颜色、bin、figure size或其他布局。
- 修改文件：`scripts/plot_grpo_dtv_storyline.py`、`develop.md`。
- 视觉调整：共用`style_axes()`中的`ax.xaxis.labelpad`由8改为6，使所有图的横轴title再向横轴靠近2 points；相对于最初的10累计靠近4 points。
- 验证命令与结果：`python3 -m py_compile scripts/plot_grpo_dtv_storyline.py`与`git diff --check`通过；AST检查确认统一`labelpad=6`。
- 已知风险/待办：当前环境缺少Matplotlib，未实际渲染检查标题与刻度标签的最小间距；若出现拥挤，应在实图中回调到7而不是逐图设置不同值。
## 2026-09-13 — v5p-16单worker复现可行性评估

- 改动范围：本轮仅检查现有GRPO启动、JAX mesh与随机种实现，评估在双worker v5p-16上只使用一个worker复现LearnAlign/GradAlign的影响；无训练或算法代码改动。
- 修改文件：仅更新`develop.md`，无代码改动。
- 检查结果：`my_example/run_grpo_gemma.sh`固定传入`--mesh-counts 4,1`；`my_example/sharding.py`基于`jax.devices()`构建mesh；当前入口未调用`jax.distributed.initialize()`。因此直接在单个worker启动且JAX只暴露4个本地设备时，设备数和mesh布局与原v5p-8一致；若启用分布式初始化使`jax.devices()`看到8个全局设备，现有`4,1` mesh与之不匹配。
- 验证命令与结果：完成对`my_example/main.py`、`my_example/sharding.py`、`my_example/config.py`、`my_example/run_grpo_gemma.sh`、`my_example/train.py`和`my_example/seeding.py`的静态检查；本地无TPU，未执行设备运行时验证。
- 已知风险/待办：正式训练前需在worker 0输出`jax.process_count()`、`jax.device_count()`、`jax.local_device_count()`和设备列表，确认分别为`1/4/4`；不应使用`--worker=all`或在新baseline入口中启用多主机JAX初始化。即使设备布局一致，JAX/libtpu版本、XLA编译和采样随机性仍可能造成非bitwise一致，需用同一环境与5 seeds统计比较。
## 2026-09-13 — v5p-16单worker TPU后端初始化实测修正

- 改动范围：根据worker 0实测的\`TPU backend initialization is taking more than 60 seconds\`，修正先前对单worker可直接启动的判断；无训练或算法代码改动。
- 修改文件：仅更新\`develop.md\`，无代码改动。
- 实测结论：该v5p-16的PJRT/libtpu在首次访问TPU backend时会按多主机slice等待worker 1，即使应用代码未显式调用\`jax.distributed.initialize()\`。不应继续等待或直接启动长实验。
- 后续验证：可用一次性设置\`TPU_PROCESS_BOUNDS=1,1,1\`、\`TPU_CHIPS_PER_PROCESS_BOUNDS=2,2,1\`和\`TPU_VISIBLE_CHIPS=0,1,2,3\`尝试将worker 0隔离为四芯片单进程；只有诊断输出\`process_count=1\`且\`device_count=local_device_count=4\`才可用于正式实验。
- 已知风险/待办：上述子拓扑环境变量是低层runtime隔离机制，需在当前JAX/libtpu版本上实测；如仍等待worker 1或报topology错误，应改用真正的single-host v5p-8，或另行设计并验证双worker训练，不应盲目增加其他未验证变量。
## 2026-09-13 — v5p-16单worker四芯片隔离验证通过

- 改动范围：分析worker 0实际设备诊断与进程列表；无训练或算法代码改动。
- 修改文件：仅更新\`develop.md\`，无代码改动。
- 验证命令与结果：使用\`TPU_PROCESS_BOUNDS=1,1,1\`、\`TPU_CHIPS_PER_PROCESS_BOUNDS=2,2,1\`、\`TPU_VISIBLE_CHIPS=0,1,2,3\`和\`CLOUD_TPU_TASK_ID=0\`运行JAX诊断，得到\`process_count=1\`、\`process_index=0\`、\`device_count=4\`、\`local_device_count=4\`，设备坐标覆盖本地\`2x2x1\`，单worker隔离验证通过。
- 进程复核：用户提供的\`ps -ef | grep jason\`中不存在残留Python/JAX/libtpu进程；\`sleep 180\`与VS Code Server/extensionHost属于远程开发环境，\`[rg] <defunct>\`为待父进程回收的已终止搜索进程，均不应作为TPU任务清理。
- 已知风险/待办：隔离变量由一次性\`env\`传入，不会在命令结束后保留；每次训练必须在同一子shell或独立launcher中重新设置，并在正式20-run矩阵前完成一次短baseline smoke test，确认模型加载、mesh、一步训练和checkpoint路径均正常。
## 2026-09-13 — AIME与GSM8K baseline服务器checkout隔离方案

- 改动范围：本轮仅讨论TPU服务器目录与分支隔离，不修改训练或算法代码。
- 修改文件：仅更新\`develop.md\`，无代码改动。
- 建议方案：保留\`~/Project/tunix\`作为当前AIME checkout，另建\`~/Project_8k/tunix\`并从远端直接clone \`for_GRPO_8kBaseline\`，使代码分支、日志、checkpoint和未提交状态相互隔离。
- 环境策略：首次smoke test可复用当前已验证的JAX/TPU虚拟环境，但不得在共享环境中升级依赖；若新baseline后续确需额外依赖，再在\`Project_8k\`建立独立venv并锁定与原实验相同的JAX/jaxlib/libtpu核心版本。
- 验证命令与结果：无代码改动，待服务器clone后以\`git status -sb\`、\`git branch -vv\`和单worker\`1/4/4\`设备诊断确认。
- 已知风险/待办：GSM8K数据、未跟踪的认证文件及缓存通常不会随git clone复制；应逐项确认并仅链接必要资源，不复制AIME日志/checkpoint，也不得提交认证信息。
## 2026-09-13 — Project_8k smoke test Hugging Face鉴权诊断

- 改动范围：分析新checkout上的单步smoke test报错；无训练或算法代码改动。
- 修改文件：仅更新\`develop.md\`，无代码改动。
- 诊断结果：单worker诊断继续得到\`process_count=1\`与4个本地TPU设备，GSM8K train/test数据也已成功下载和构建；smoke test在模型加载前因访问gated repo \`google/gemma-3-1b-it\`返回HTTP 401而退出，与TPU topology、mesh和训练实现无关。
- 根因：\`my_example/run_grpo_gemma.sh\`仅source当前checkout的\`my_example/.env\`，而该文件由\`.gitignore\`排除，因此新clone不会携带原checkout的\`HF_TOKEN\`/\`HUGGINGFACE_TOKEN\`。
- 处理建议：优先将\`~/Project_8k/tunix/my_example/.env\`软链接至原AIME checkout的\`~/Project/tunix/my_example/.env\`，或通过Hugging Face CLI/当前shell重新认证；不得输出或提交token。认证后使用相同四芯片隔离变量重跑smoke test。
- 已知风险/待办：当前激活Python仍来自原checkout的venv，现阶段可复用且不是本次401原因；不得在共享venv中升级依赖。待认证后仍需完成模型加载、一步rollout/update及checkpoint阶段验证。
## 2026-09-13 — Project_8k独立HF认证文件设置说明

- 改动范围：本轮仅说明新服务器checkout的Hugging Face token安全配置；无训练或算法代码改动。
- 修改文件：仅更新\`develop.md\`，无代码改动。
- 目录结论：当前\`~/Project/tunix\`为AIME分支且不含\`my_example/\`，无需在该目录设置；应在\`~/Project_8k/tunix/my_example/.env\`新建仅本用户可读写的认证文件。
- 安全要求：通过交互式编辑器粘贴\`HF_TOKEN\`，避免把完整token写入shell history或终端日志；使用\`chmod 600\`，并通过\`git check-ignore\`确认文件受\`.gitignore\`保护。验证时只输出token是否存在和账号名，不输出token值。
- 验证命令与结果：无代码改动；待服务器完成\`whoami(token=...)\`鉴权检查并重跑单步smoke test。
- 已知风险/待办：如果完整token曾出现在聊天、共享日志或录屏中，应立即在Hugging Face撤销并生成新token；本次用户消息中的token已主动截断，回答不得复述其内容。
## 2026-09-13 — TFDS/Protobuf错误与共享venv版本漂移诊断

- 改动范围：分析HF认证后的第二次smoke test失败；无训练或算法代码改动。
- 修改文件：仅更新\`develop.md\`，无代码改动。
- 已通过阶段：Hugging Face \`whoami\`和\`model_info("google/gemma-3-1b-it")\`均成功，证明token与gated model权限正常；四芯片单worker隔离此前也已通过。
- 当前错误：TFDS读取已生成的GSM8K \`dataset_info\`时访问\`FieldDescriptor.label\`，但当前Protobuf runtime已移除该API，属于\`tensorflow-datasets\`与\`protobuf\`版本不兼容，不是数据、token或TPU错误。
- 环境风险：当前shell显示的Python来自原checkout venv，trace中的site-packages又位于共享\`/home/lhf_hongfu_gmail_com/tunix/.venv\`，JAX报告为0.9.2；而当前分支\`pyproject.toml\`约束\`jax[tpu] <= 0.8.1\`。不应直接修改共享venv或仅临时降级protobuf后用于正式baseline。
- 后续验证：先输出当前环境及\`~/Project/tunix/pip-freeze-lhf-reference.txt\`中的JAX、TFDS、Protobuf、ArrayRecord、Grain、Flax与Orbax版本；再为\`Project_8k\`建立独立锁版本venv，确认TFDS重复读取、四芯片设备发现和一步训练均通过。
- 已知风险/待办：不得盲目\`pip install -U\`或对共享venv执行原地降级；参考freeze文件可能含不可移植的本地路径，安装前需审查，不能直接整文件安装。
## 2026-09-13 — 原GSM8K JAX 0.8.1 venv迁移方案

- 改动范围：本轮仅设计从原v5p-8服务器迁移\`.venv_jax081\`软件环境到v5p-16 \`Project_8k\`的方法；无训练或算法代码改动。
- 修改文件：仅更新\`develop.md\`，无代码改动。
- 方案结论：原环境为Python venv而非Conda，因此使用\`pip freeze --all\`、Python/pip版本、\`pyvenv.cfg\`和核心包版本作为迁移清单，不使用Conda YAML，也不直接打包复制不可重定位的venv目录。
- 重建原则：在\`~/Project_8k/tunix/.venv_jax081\`使用相同Python小版本新建venv；安装前检查freeze中的editable/\`file://\`本地路径；依赖锁定后用\`pip install -e . --no-deps\`安装当前baseline分支代码，避免解析器升级已冻结依赖。
- 验证要求：对比JAX、jaxlib、libtpu、TFDS、Protobuf、ArrayRecord、Grain、Flax和Orbax版本，运行\`pip check\`，随后验证单worker\`1/4/4\`设备拓扑、重复读取TFDS及一步GRPO smoke test。
- 已知风险/待办：\`pip freeze\`只能锁Python包，不能保证OS镜像、TPU runtime和编译器bitwise一致；如freeze含私有索引token或本地路径，不得直接共享或安装，需先生成portable版本。不得修改当前共享AIME venv。

## 2026-09-13 — LearnAlign与GradAlign独立GSM8K baseline实现

- 改动范围：在`for_GRPO_8kBaseline`分支新增LearnAlign静态选择与GradAlign在线选择baseline；保留现有GSM8K GRPO、DTV、DTV-Loo入口、配置结构和trainer逻辑不变，未修改`RLTrainingConfig`、`tunix/rl/robust_trainer.py`或任何已有过滤实现。
- 修改文件：新增`my_example/alignment_main.py`、`my_example/alignment_baselines/{__init__,config,data_utils,scoring,gradient_features,curriculum,artifacts}.py`、`my_example/alignment_baselines/README.md`、`my_example/run_alignment_baseline.sh`、`my_example/run_alignment_baseline_suite.sh`、`tests/my_example/alignment_{config,scoring,curriculum}_test.py`；同步更新`develop.md`。
- LearnAlign实现：先用300 prompts warmup（默认计入冻结的总update预算，小数据smoke时以实际train pool为上限），用8个selector-only rollouts计算binary exact-correctness成功率及`V=p(1-p)`；在actor LoRA空间计算policy-only prompt GRPO gradients，经4096维确定性稀疏JL/feature-hash投影后，以`z_i^T mean(z)`精确等价计算论文Eq. 8的row mean，选择top 25%形成静态curriculum。
- GradAlign实现：从既有held-out train split保留30个clean validation prompts；每10个真实update重新生成validation/candidate rollouts，以`cos(g_candidate, mean(g_validation))`排序并保留top 25%；当前冻结GSM8K适配默认`k_r=k_v=4`，同时记录跨轮重叠prompt的score Spearman与selected-set Jaccard稳定性。
- 公平性与论文差异：真实模型update继续使用冻结的4 prompts × 4 completions、LR `1e-6`、KL `0.08`、dense reward和可选20% within-group rank mismatch；selector使用论文所需的clean binary exact correctness，因此mismatch实验属于明确披露的clean-verifier/oracle-assisted baseline。梯度只在LoRA空间计算，并以稀疏特征哈希替代论文未指定实现的通用随机投影；GradAlign估计rollouts显著小于论文标准设置。每次运行在`run_metadata.json`、method summary JSON及selection JSONL中记录这些设定与逐prompt决策。
- 启动脚本：`run_alignment_baseline.sh`提供单方法入口；`run_alignment_baseline_suite.sh --seeds 0 5 13 21 42 --mismatch 0|0.2`提供2 methods × 5 seeds矩阵。两个脚本不写死v5p-16底层拓扑变量，需在已验证的单worker shell中显式export后运行；README补充了两条独立的最小TPU smoke命令。
- 验证命令与结果：用户提供的原始GRPO smoke test在JAX 0.8.1环境与单worker 4 TPU设备上完成1 step、checkpoint/LoRA合并保存；本地运行bundled Python `-m unittest tests.my_example.alignment_scoring_test tests.my_example.alignment_config_test tests.my_example.alignment_curriculum_test`共8项通过；`python3 -m py_compile my_example/alignment_main.py my_example/alignment_baselines/*.py tests/my_example/alignment_*_test.py`、`bash -n my_example/run_alignment_baseline.sh my_example/run_alignment_baseline_suite.sh`和`git diff --check`通过。
- 已知风险/待办：本地无JAX/TPU，尚未执行新增gradient estimator的设备级编译；首先应在TPU用极小LearnAlign与GradAlign参数分别完成selector compile + 1 update smoke，尤其验证JAX 0.8.1的`nnx.jit`、`vmap`和稀疏`segment_sum`对Gemma LoRA gradient tree的兼容性。GradAlign在4-rollout训练下的选择开销远高于论文128-rollout update设置，正式20-run矩阵前必须测量每轮wall time与score稳定性；如稳定性不足，先提高`k_v`而不是更改冻结update rollouts。

## 2026-09-13 — Alignment selector逐rollout审计数据

- 改动范围：为LearnAlign与GradAlign选择过程补充逐prompt、逐selector-rollout的binary correctness和GRPO advantage记录；不改变筛选公式、排序结果、真实update数据或原框架日志/checkpoint/model保存链路。
- 修改文件：`my_example/alignment_baselines/gradient_features.py`、`my_example/alignment_baselines/curriculum.py`、`my_example/alignment_baselines/README.md`、`tests/my_example/alignment_curriculum_test.py`、`develop.md`。
- 保存语义：LearnAlign的selection JSONL为每个candidate保存`binary_outcomes`、`advantages`、success rate、selection score与selected；GradAlign在每轮分别写入`record_type=validation`和`record_type=candidate`记录，二者均保存对应数组，candidate另外保存cosine score与selected。
- 数据来源：binary correctness由GSM8K数据中的标准数值答案和selector生成答案做exact match得到；advantage由同一组0/1 reward通过现有GRPO estimator生成。它们只服务于baseline selection，不替代或修改真实训练的dense reward与可选rank mismatch。
- 验证命令与结果：bundled Python运行alignment scoring/config/curriculum共8项单元测试通过，其中新增断言确认LearnAlign candidate以及GradAlign validation/candidate均写出预期数组；全部新增Python文件`py_compile`、两个shell脚本`bash -n`和`git diff --check`均通过。
- 已知风险/待办：20% mismatch实验中selector仍使用未污染标准答案，属于需要在论文中明确披露的clean-verifier/oracle-assisted baseline；当前不保存完整answer文本、token或gradient，以控制隐私和存储体积。

## 2026-09-13 — LearnAlign/GradAlign mismatch公平性修正

- 改动范围：修正两个新增baseline在20% mismatch条件下的selector污染口径；不修改原GRPO、DTV/DTV-Loo、`RLTrainingConfig`、`tunix/rl/robust_trainer.py`或真实update的既有dense-reward污染实现。
- 修改文件：`my_example/alignment_main.py`、`my_example/alignment_baselines/gradient_features.py`、`my_example/alignment_baselines/curriculum.py`、`my_example/alignment_baselines/README.md`、`my_example/run_alignment_baseline_suite.sh`、`tests/my_example/alignment_curriculum_test.py`、`develop.md`。
- LearnAlign口径：selector rollout先由GSM8K标准答案得到clean binary correctness；对与现有实验相同的稳定prompt-hash命中的训练candidate group执行binary reward rank reversal，再由实际selector reward计算GRPO advantage与prompt gradient。由于rank reversal只重排0/1分配，`p`和`p(1-p)`保持不变，但completion对应的advantage及gradient会改变。
- GradAlign口径：training candidate使用同一稳定prompt级binary rank reversal；held-out validation prompts保持clean binary correctness，以保留GradAlign所需的clean reference-gradient定义。真实GRPO update仍重新生成4个completions并使用原dense reward及相同prompt级mismatch assignment。
- 审计数据：selection JSONL同时保存`clean_binary_outcomes`、实际`selector_rewards`、`selector_advantages`、`mismatch_selected`与`mismatch_effective`；summary、TensorBoard和`run_metadata.json`记录selector污染范围，避免将当前实现误写为clean-verifier/oracle-assisted LearnAlign。
- 验证命令与结果：Codex bundled Python运行`-m unittest tests.my_example.alignment_scoring_test tests.my_example.alignment_config_test tests.my_example.alignment_curriculum_test`共8项通过；全部新增alignment Python文件`py_compile`通过；`bash -n my_example/run_alignment_baseline.sh my_example/run_alignment_baseline_suite.sh`与`git diff --check`通过。额外尝试原`reward_rank_noise_test`时，系统Python缺NumPy、bundled Python缺Flax，均在测试收集阶段退出而非断言失败；该既有模块本轮未修改，需在服务器完整JAX/Tunix环境随smoke复核。
- 已知风险/待办：稳定hash保证同一prompt在selector和真实update中具有相同污染身份，但两阶段会重新生成不同completion，因此只共享prompt级污染决定，不共享具体rollout或逐completion置换；GradAlign clean held-out validation是方法本身的额外reference资源，论文中仍需明确披露。

## 2026-09-13 — Alignment 20% mismatch数据链路预检

- 改动范围：新增无需模型或TPU rollout的快速数据链路测试，直接复用生产环境的稳定prompt hash与reward-rank reversal，并通过真实LearnAlign/GradAlign curriculum检查混合候选、筛选结果和训练输入；不修改任何算法或既有训练逻辑。
- 修改文件：新增`tests/my_example/alignment_mismatch_flow_test.py`；更新`my_example/alignment_baselines/README.md`与`develop.md`。
- 测试设计：确定性构造40个candidate prompts，其中8个命中`fraction=0.2, seed=0`、32个保持clean；每组clean binary outcomes固定为`[1,1,0,0]`，命中组通过生产函数变为`[0,0,1,1]`，再计算GRPO形式的group-relative advantage。使用同分feature和稳定tie break有意让8个noisy及12个clean prompts共同进入selected training batches，以验证selector没有排除的污染prompt不会被静默清洗。
- LearnAlign断言：全candidate记录包含20% noisy/80% clean，selection JSONL区分clean outcomes和实际selector rewards，selected阶段只消费selected prompts，且残留noisy prompt在模拟dense reward update时仍由同一hash触发rank reversal。
- GradAlign断言：held-out validation记录全部clean；candidate pool为20% noisy/80% clean；selected batches同时包含两类prompt，残留noisy prompt在dense reward update链路继续被污染。
- 验证命令与结果：Codex bundled Python运行`python3 -m unittest -v tests.my_example.alignment_mismatch_flow_test`，LearnAlign与GradAlign两项数据流测试均通过；确认40个candidate中8个noisy/32个clean、GradAlign validation全clean、两种方法selected训练输入均保留8个noisy/12个clean，并且8个残留noisy groups在模拟dense reward update中全部再次触发有效rank reversal。连同alignment scoring/config/curriculum测试共10项全部通过；全部alignment Python文件`py_compile`、两个launcher的`bash -n`和`git diff --check`均通过。
- 已知风险/待办：这是host-side数据流预检，使用可控的synthetic outcomes/features，不替代真实Gemma rollout、LoRA per-prompt gradient编译、checkpoint restore和模型保存；这些仍由随后四个TPU smoke jobs覆盖。

## 2026-09-13 — LearnAlign/GradAlign四组TPU smoke结果复核

- 改动范围：本轮仅根据服务器完整输出复核clean与Mismatch-20%各两种baseline的TPU smoke结果和两阶段污染语义；无算法或训练代码改动，仅更新`develop.md`。
- 服务器版本与拓扑：commit `175779f`与`origin/for_GRPO_8kBaseline`一致；JAX报告`process_count=1`、`device_count=local_device_count=4`，确认v5p-16 worker 0按四芯片单进程隔离。
- 数据流预检：服务器完整JAX/Tunix环境运行`tests.my_example.alignment_mismatch_flow_test`两项通过，生产prompt hash/rank reversal、两种curriculum、clean GradAlign validation及残留noisy prompt进入dense-update污染链路均得到验证。
- TPU smoke结果：LearnAlign clean跑满2/2 steps并保存model；GradAlign clean跑满4/4；LearnAlign mismatch跑满2/2且打印`Reward rank reversal enabled: fraction=0.2 seed=0`；GradAlign mismatch跑满4/4并打印相同配置。四组均完成selector rollout、投影gradient的设备编译、真实GRPO update、checkpoint恢复路径和merged model保存；日志中未出现checkpoint缺失降级提示。
- 警告判定：Grain/jaxlib profiling、Qwix LoRA rng与actor/reference backbone copy均为非阻塞warning，本轮四个任务未因此失败；后两项仍可能增加复现随机性或HBM占用，但当前四芯片运行已完成。
- 污染语义：selector阶段为每个candidate prompt单独生成selector answers，以GSM8K标准答案得到clean binary correctness；命中hash的training candidate在组内反转binary reward后计算advantage/gradient。筛选后真实trainer只接收selected prompts并重新生成4个training answers，使用原dense reward；命中同一hash的prompt再执行dense reward rank reversal，因此不复用selector answer，也不以binary reward完成真实update。
- 已知风险/待办：根盘`97G`已用`78G`、仅余约`20G`；正式2 methods × 2 settings × 5 seeds前需统计单个完整run的checkpoint/model/log体积并扩容、迁移产物或制定完成后checkpoint清理策略，否则20-run矩阵有较高磁盘耗尽风险。小smoke的hash命中比例和effective比例不要求恰为20%，应以selection JSONL与TensorBoard audit字段判断。

## 2026-09-13 — Mismatch prompt身份与两阶段reward污染确认

- 改动范围：本轮仅澄清LearnAlign/GradAlign的selector与真实GRPO update如何共享prompt级污染身份，并复核服务器磁盘测量；无代码改动，仅更新`develop.md`。
- 污染身份：`selected_prompt()`由完整prompt字符串、`TUNIX_REWARD_RANK_NOISE_SEED`与固定schema做稳定hash；同一prompt和noise seed在selector与真实update阶段得到相同clean/noisy判定。实验suite将noise seed设为对应experiment seed，因此不同seed通常污染不同prompt子集。
- 两阶段行为：selector为candidate prompt生成独立answers并对命中组反转binary correctness的reward分配；筛选后trainer只接收selected prompts，再生成新的training answers，并对同一命中prompt反转原dense reward的组内分配。两阶段不共享answers，且prompt、标准答案和生成文本本身均未被永久修改。
- 残留污染：LearnAlign/GradAlign按alignment score选择而非读取mismatch flag；若noisy prompt未被筛除且进入selected set，其真实update仍使用rank-reversed dense reward。若未入选则不训练；clean prompt入选则不反转。命中组若reward全相同，会出现`mismatch_selected=true`但`mismatch_effective=false`。
- 磁盘复核：四个smoke run各约`2.0G`，合计`7.9G`；根盘当前`97G`中已用`84G`、仅余`14G`。即使按一个setting依次运行2 methods × 5 seeds，10个产物按smoke下限也约需`20G`，顺序启动不会降低累计占用，必须先清理smoke、扩容、迁移或实行逐run归档策略。
- 验证命令与结果：无代码改动，无需新增测试；依据已通过的生产数据流预检、四组TPU smoke输出和用户提供的`du/df`结果确认。

## 2026-09-13 — Mismatch-20%正式矩阵磁盘与启动策略

- 改动范围：本轮仅提供服务器磁盘盘点、低风险清理和Mismatch-20%两方法五seed启动方案；无代码改动，仅更新`develop.md`。
- 容量判断：清理后约`25G`可用仍只略高于smoke观测的`2G/run × 10 runs = 20G`下限；正式run还会产生更大的selection/TensorBoard、临时checkpoint与系统/编译缓存。若需本地同时保留全部model，建议启动前至少`35G`、优先`40G`可用空间。
- 清理原则：先用`du -xhd1/2`、大文件查询、pip cache、Hugging Face cache和deleted-open-file检查定位；保留当前Gemma缓存、独立venv、GSM8K数据与未迁移的正式产物。已核验的smoke run可按精确目录删除；不得对`/tmp`、`~/.cache`或workspace使用宽泛递归删除。
- 运行策略：空间达到安全阈值后可用suite一次串行运行`--seeds 0 5 13 21 42 --mismatch 0.2`；若仍只有约25G，应逐seed运行两方法，完成后检查结果并将model/checkpoint迁移到外部存储，再开始下一seed。
- 监控建议：训练期间在独立终端持续观察`df -h /`与`du -sh logs`；剩余空间接近`8–10G`时不应继续启动下一run，以免checkpoint或merged-model写入中途失败。
- 验证命令与结果：无代码改动；待用户在服务器执行空间盘点和正式启动。

## 2026-09-13 — v5p worker磁盘占用初步定位

- 改动范围：本轮仅分析服务器`/home`盘点并提供`/var`、`/var/log`与可选`/log`的只读检查及分级清理方案；无代码改动，仅更新`develop.md`。
- 已定位占用：用户home共`31G`，主要为旧AIME checkout `Project=16G`、`.cache=6.9G`、`Project_8k=4.3G`和`.vscode-server=3.9G`。`Project_8k`中`.venv_jax081=2.3G`必须保留，另有默认输出`google/gemma-3-1b-it-lora/model.safetensors≈1.9G`需确认用途；`.cache`中vLLM约`4.4G`、当前Gemma HF缓存约`1.9G`，后者正式训练会复用不建议删除。
- 关键保护对象：旧AIME run的step-314 checkpoint包含多个0.6–2.3GB OCDBT shard，合计很可能接近`Project`的主要16G；在确认AIME已完成、存在可恢复副本或已迁移外部存储前不得删除单个OCDBT文件或checkpoint子目录，否则整个checkpoint可能不可恢复。
- 可候选清理：已验证smoke logs已清至4KB；pip purge仅移除三个wheel。无vLLM进程且接受后续重建缓存时，可精确删除`.cache/vllm`释放约4.4G；`Project_8k/tunix/google/gemma-3-1b-it-lora`只有在确认是可丢弃的旧smoke merged model后才可精确删除约1.9G；VS Code仅应清理已确认不活跃的旧server版本/extension，不应删除当前连接目录。
- 后续检查：需读取`du -xhd1/2 /var`、`/var/log`大文件、journal占用、Docker/containerd占用、`/log`是否存在，以及deleted-open files；根据真实输出再给具体删除目标，禁止对`/var`、`/var/log`、`/tmp`或cache根目录执行宽泛`rm -rf`。
- 验证命令与结果：用户实测根盘`97G/73G used/25G free`、inode仅3%；确认瓶颈为字节容量而非inode。无代码改动。

## 2026-09-13 — Alignment baseline评测结果持久化复核

- 改动范围：本轮仅复核LearnAlign/GradAlign正式运行的输出目录与训练前后评测保存链路；无训练、算法或启动代码改动，仅更新`develop.md`。
- 输出布局：`run_alignment_baseline.sh`显式将selection审计数据、TensorBoard、checkpoint和merged model统一写入`logs/<method>_seed<seed>_mismatch<ratio>_<timestamp>/`，这是为了让每次run自包含并避免不同seed覆盖，不是checkpoint异常改写目录。
- 评测行为：`alignment_main.py`默认执行pre-train和post-train evaluation，并将`num_correct`、`total`、`accuracy`、`partial_accuracy`和`format_accuracy`打印到stdout；smoke命令使用了`--skip-eval-before/after`，因此smoke没有覆盖该链路。
- 持久化缺口：当前alignment launcher没有为每个run保存stdout，也没有调用既有`save_results_to_my_result.py`，因此不会自动生成旧实验中的`*__eval_accuracy__meta.json`。TensorBoard reward scalars不能等价替代这份pass@1评测JSON。
- 启动建议：正式Mismatch-20%十个run前，应先补充每个run独立保存评测JSON（优先直接由`alignment_main.py`持久化pre/post结果），或至少逐run保留stdout；suite共用一个stdout文件时，现有解析器会按相同`pre-train/post-train`键覆盖前序run，不能直接生成十份可靠结果。
- 容量判断：约`30G`可用空间比先前更安全，但仍低于同时保留十个正式model/checkpoint及临时写入所建议的`35–40G`裕量；应逐seed运行、持续监控，并在确认结果完整后迁移或精确清理checkpoint。
- 验证命令与结果：通过`rg`核对alignment launcher四类输出参数、`alignment_main.py`评测打印位置及旧结果导出工具的JSON写入逻辑；无代码改动，无需新增测试。

## 2026-09-13 — Alignment baseline公共结果结构对齐

- 改动范围：让LearnAlign/GradAlign在保留各自selector审计JSON的同时，复用已有GSM8K结果导出链路，补齐与baseline和DTV系列一致的stdout、eval accuracy及TensorBoard scalar结果结构；不修改选择算法、reward/mismatch链路、训练参数或既有方法。
- 修改文件：`my_example/run_alignment_baseline.sh`、`my_example/alignment_baselines/README.md`、新增`tests/my_example/save_results_to_my_result_test.py`、同步更新`develop.md`。
- 输出结构：每个run继续保存在`logs/<run>/`，新增`results/`；其中保存`<method>__grpo_<timestamp>__stdout.log`、`<method>__grpo_<timestamp>__eval_accuracy__meta.json`、可用标准TensorBoard tag的CSV/meta JSON及reward overlay。accuracy JSON直接复用旧解析器，字段和层级严格保持`pre-train`/`post-train`下的`accuracy`、`format_accuracy`、`num_correct`、`partial_accuracy`与`total`。
- 方法特有数据：LearnAlign/GradAlign的`run_metadata.json`、selection JSONL及summary JSON仍独立位于`selection/`；TensorBoard、checkpoint和merged model原位置不变。无`actor/train/skipped_samples` tag时导出器只提示skip，不伪造该方法不存在的数据。
- 启动语义：正式矩阵默认保存pre/post两阶段；显式使用`--skip-eval-before/after`的快速smoke只会保存实际执行的phase，两个phase都跳过时不会生成空的eval accuracy JSON。
- 验证命令与结果：Codex bundled Python运行新增结果解析测试以及alignment scoring/config/curriculum/mismatch-flow测试共11项全部通过；新增测试用用户给出的1319条评测样例逐字段断言pre/post JSON结构和值。`py_compile`、两个alignment shell脚本的`bash -n`和`git diff --check`均通过。桌面bundled Python不含TensorBoard，测试仅对该未使用的导入面提供stub，未修改生产导出器；TPU端正式训练前仍建议做一个包含pre/post eval的微型I/O smoke，确认真实event文件和JSON均落入对应run目录。
- 已知风险/待办：结果导出在训练和模型保存成功后执行；进程被杀死或磁盘写满时会保留截至失败点的stdout和主框架产物，但不会生成训练完成后的eval/scalar导出文件。正式十run矩阵仍需持续监控磁盘。

## 2026-09-13 — Alignment正式评测默认值与部署命令确认

- 改动范围：本轮仅核对既有GRPO与新增alignment入口的评测默认值，并整理精确提交、服务器快进拉取和Mismatch-20%分阶段启动命令；无代码改动，仅更新`develop.md`。
- 评测默认值：`my_example/config.py`原有配置默认`eval_before_train=True`、`eval_after_train=True`、`max_eval_examples=1319`、`eval_num_passes=1`；`--skip-eval-before/after`也是原框架既有CLI开关，并非本次为baseline新增。旧launcher和新的正式launcher不传skip参数时均执行完整pre/post评测。
- smoke差异：此前四个TPU smoke命令显式传入两个skip参数，只为缩短设备验证时间，因此没有产生eval accuracy；正式suite默认未传skip参数，会评测并由本轮新增公共结果链路保存相同结构JSON。
- 部署策略：提交时只暂存本轮四个明确文件，避免误提交其他本地文档；服务器使用`fetch`、`switch`和`pull --ff-only`。建议先运行Mismatch-20% seed 0两方法，核验首批`results/*__eval_accuracy__meta.json`后，再运行余下四个seed，以降低完整矩阵才发现I/O问题的风险。
- 验证命令与结果：通过`rg`确认默认值、CLI映射及新旧入口条件分支；当前分支为`for_GRPO_8kBaseline`，`git diff --check`通过。

## 2026-09-13 — Mismatch-20%十任务nohup启动说明

- 改动范围：本轮仅整理单worker v5p-16上一次性串行运行LearnAlign/GradAlign五seed的nohup命令，并解释原框架评测参数组合；无代码改动，仅更新`develop.md`。
- 启动语义：suite按seed 0/5/13/21/42、每个seed内LearnAlign后GradAlign的顺序串行执行共10个run；`nohup`总日志记录矩阵进度，每个run仍独立保存`results/*__stdout.log`、eval accuracy、TensorBoard导出、selection、checkpoint和model。任一run非零退出时suite停止，不继续后续任务。
- 评测组合：每个run默认在训练前和训练后各对完整1319题GSM8K test split评测一次；`eval_num_passes=1`表示每题只进行一次evaluation generation，因此每个run产生2638次评测回答。它不改变训练步数、训练rollout数或selector rollout数。
- 容量风险：十个run会累计保留十份checkpoint与merged model；约30GB空间仍需持续监控，剩余8–10GB时不应等待下一次checkpoint写入才处理。
- 验证命令与结果：无代码改动；沿用已通过的launcher shell语法与11项本地测试，待服务器拉取后执行正式矩阵。

## 2026-09-14 — Alignment baseline正式运行耗时分析

- 改动范围：本轮仅根据正式run时间戳和实现代码分析LearnAlign/GradAlign额外计算量；无代码改动，仅更新`develop.md`。
- 时间观测：LearnAlign目录时间戳`20260913_143109`到下一项GradAlign的`20260913_204610`相差6小时15分01秒；suite为严格串行，因此该区间基本覆盖LearnAlign完整pre-eval、训练/selection、post-eval、恢复保存及结果导出。
- LearnAlign工作量：冻结配置产生691个真实update、约2764个training candidate prompts。除300-prompt warmup（75个update，计入691总预算）外，静态selector对全部2764 prompts各生成8个answers，共22,112个额外selector completions；以4 prompts/chunk执行691次生成、per-completion LoRA gradient、4096维稀疏投影和device-to-host同步。
- GradAlign工作量：691步按10步间隔形成70轮selection。69个完整轮各评估30个validation prompts×4 rollouts和160个candidate prompts×4 rollouts，最后一轮仍评估validation并评估16个candidate prompts，合计约52,624个额外selector completions；并约有3,300次四prompt级gradient-estimation chunks，因此预期明显慢于LearnAlign。
- 共同成本：两个baseline和旧GRPO方法均保留691个真实update、完整1319题pre/post evaluation，并以原`eval_every_n_steps=32`对held-out训练split做周期性validation；这些解释总时长，但不是alignment相对旧方法的主要新增差异。
- 代码判断：LearnAlign row-mean score已用`z_i dot mean(z)`避免显式O(N²)矩阵；JIT函数按rollout数缓存，没有发现每个chunk主动重建compiled function或死循环。当前主要放大项是selection micro-batch 4导致的大量串行generate/gradient调用和每chunk `device_get`同步，属于可优化实现开销，但改变batch大小前需实测HBM和数值一致性。
- 风险/待办：若LearnAlign约6.25小时/run，五seed仅LearnAlign约31小时；GradAlign按当前工作量可能更久，十run mismatch矩阵及后续clean矩阵存在一周内无法完成的风险。应尽快从TensorBoard wall_time与selection summary mtime拆分真实阶段耗时，再决定是否在不改变算法口径下增大selection micro-batch、增大GradAlign selection interval或减少估计rollouts；后三者中后两项会改变baseline配置，需论文披露。
- 验证命令与结果：只读检查alignment config、curriculum、gradient estimator、训练validation调度及JIT缓存路径；无代码修改、无需新增测试。

## 2026-09-14 — Seed 0实测耗时外推

- 改动范围：本轮仅依据用户提供的GradAlign进程、selection summary和TensorBoard wall time计算单seed耗时，并比较Vanilla/DTV/DTV-Loo计算路径；无代码改动，仅更新`develop.md`。
- LearnAlign实测：LearnAlign run时间戳`20260913_143109`至下一GradAlign启动`20260913_204610`为6小时15分01秒，代表seed 0完整端到端耗时；后续seed因每个新进程仍需JIT编译，预计约6小时10分至6小时30分，而不会因第一个seed编译完成而跨进程复用。
- GradAlign进度：20:46:10启动，02:27:51完成round 31（累计32/70 selection rounds），耗时5小时41分41秒；首轮summary birth为21:09:23，此后31个round间隔平均约10.27分钟。按相同速率，最后selection约在服务器UTC 08:58完成，再加post-eval/模型保存，单seed预计约12小时25分至12小时40分。
- 矩阵估算：每个seed两方法合计约18小时40分至19小时10分；同一worker串行五seed约93至96小时，即约3.9至4.0天。Clean设置开销与Mismatch-20%基本相同；同一worker连续跑两个setting预计约7.8至8天，超过一周窗口。两台独立服务器各承担一个setting时理论上可压缩到约4天，但不能在第二台重复当前已排队的相同seed集合。
- 活跃性证据：`actor/train/loss`已到step 319且仅0.9分钟前更新；`global/eval/rewards/sum`停在step 288约25分钟前符合每32步一次的训练内validation节奏。GradAlign在每10步前执行新一轮selector，因此进度条阶段性停顿属于预期。
- 慢速原因：DTV/DTV-Loo主要复用当前真实update生成的completions并在当前batch内评分；LearnAlign额外生成22,112个全池selector completions并计算逐completion LoRA gradients；GradAlign约70轮额外生成52,624个validation/candidate selector completions并做同类梯度。4-prompt selection micro-batch与每chunk device同步进一步降低利用率，但梯度和投影仍在TPU执行。
- 验证命令与结果：基于summary的32轮、latest start step 310、train step 319以及文件UTC时间戳完成算术外推；无代码修改、无需新增测试。

## 2026-09-14 — Alignment selector TPU/CPU执行边界澄清

- 改动范围：本轮仅澄清`jax.device_get`语义并提供不干扰当前TPU任务的阶段检查方法；无代码改动，仅更新`develop.md`。
- 设备边界：selector的policy loss、`nnx.value_and_grad`、completion维`jax.vmap`、prompt group mean和4096维feature-hash projection均位于`nnx.jit(feature_fn)`及actor mesh上下文内，在TPU执行。主机仅执行文本exact-match、rank-noise/advantage组织、排序/JSON写入，并通过`jax.device_get(features)`接收已投影的小矩阵。
- 同步含义：默认每个chunk最多返回`[4,4096]` float32，约64KiB；并未把完整LoRA gradient tree搬到CPU。性能问题在于每4 prompts发生一次host/device同步并串行等待下一轮generate+gradient，691个LearnAlign chunks会积累调度与同步延迟，但主要算力仍在TPU。
- 排查原则：当前worker上不得另起`import jax; jax.devices()`进程，以免TPU多进程初始化再次阻塞。应使用已有nohup/stdout、selection summary的mtime/round数、TensorBoard event wall-time和OS进程状态判断进度；若event/summary持续更新则不是卡死。
- 第二服务器：新增v5p-16可用于并行不同seed或做性能smoke，但当前suite已经排定全部五seed，直接在第二台重复启动同一完整suite会重复实验。拆分前需确定当前suite停止边界并保证两台服务器seed集合不重叠；任何性能参数调整都必须从seed0起统一重跑。
- 验证命令与结果：静态核对`gradient_features.py`中JIT/mesh/device_get位置；无训练代码修改、无需新增测试。

## 2026-09-14 — Alignment selector参数与加速边界评估

- 改动范围：本轮仅对照LearnAlign/GradAlign论文与当前实现，评估selector参数的合理性及不改变冻结GRPO训练配置的加速空间；无训练代码改动，仅更新`develop.md`。
- 冻结边界：真实训练仍固定4 prompts × 4 completions、691 updates、学习率、KL、评测与Mismatch链路；这些共享参数不应为alignment baseline单独改变。selector的warmup、估计rollouts、validation规模、selection ratio/interval属于方法参数，若调整必须对该方法全部seed与clean/mismatch统一重跑并在论文披露。
- LearnAlign判断：`warmup_prompts=300`与`estimation_rollouts=8`对应论文GSM8K设置；`selection_ratio=4`是为了与GradAlign统一25%预算的适配，论文自身报告多个固定subset size；`projection_dim=4096`为实现选择而非论文明确固定值。将8 rollouts降至4可近似减半静态selector rollout量，但会降低`p(1-p)`估计分辨率，不建议用于正式主表。
- GradAlign判断：`selection_ratio=4`、`selection_interval=10`及30条validation probe均有论文设置或消融依据；当前candidate/validation rollouts均为4，已经明显低于论文标准16，且没有满足正文建议的`k_r<k_v`，属于为冻结4-rollout GRPO做的计算折中，不宜继续降至2。按当前691步，selector额外产生44,224个candidate与8,400个validation completions。
- 慢速结构原因：GradAlign论文标准设置用128个training rollouts/problem摊销16-rollout selector；当前4-rollout训练下，candidate selector相对真实训练的rollout比从论文约`q*k_r/n_t=0.5`上升到`4.0`，即相对摊销负担约放大8倍，因此论文约65%的额外开销不能直接套用当前设置。
- 优先加速方向：不改变算法口径时，应优先把当前“先生成全部逐completion gradient tree、再按prompt求均值”改为直接对每个prompt的rollout平均loss求梯度；由梯度线性性可保持同一prompt feature语义，同时避免物化8倍/4倍的per-completion LoRA梯度。其次可单独提高selector micro-batch到8做HBM与数值一致性smoke；该项不改变真实训练micro-batch，但会改变执行批次与随机数消费顺序，不能与已经以4运行的seed混用。
- 不推荐的捷径：降低LearnAlign rollout数、GradAlign rollout数、selection ratio或大幅增大selection interval都会改变baseline定义或选择质量；降低projection维度只影响投影/传输且未必解决生成与反向传播主瓶颈。任何实现优化若用于正式结果，必须从seed 0重新统一运行。
- 验证命令与结果：只读检查alignment config/curriculum/gradient estimator，并核对两篇论文的方法与计算开销段落；无代码修改、无需新增测试。

## 2026-09-14 — Clean五seed nohup命令与磁盘裕量复核

- 改动范围：本轮仅核对另一台单worker v5p-16服务器上Clean设置的nohup启动命令、suite展开顺序及落盘风险；无训练代码改动，仅更新`develop.md`。
- 命令语义：`--mismatch 0`表示Clean；未传`--methods`时suite默认依次运行`learnalign gradalign`，并按seed 0/5/13/21/42串行产生十个独立run。每个run继续执行完整pre/post evaluation并保存selection、TensorBoard、checkpoint、merged model和公共results结构。
- 语法注意：实际shell命令必须使用`--seeds`和`--mismatch`，不能保留富文本转义形式`\--seeds`/`\--mismatch`；最后一个参数后不需要续行反斜杠。启动前应确认位于正确repo/branch、激活`.venv_jax081`且该worker没有其他JAX TPU进程。
- 容量判断：29GB空闲在已观察约2GB/run的前提下理论上可容纳约20GB的十个完成目录，但只剩约9GB用于当前run临时checkpoint、模型合并、cache和日志，属于可运行但裕量偏低，不能视为稳妥充足。建议启动前记录`df -h /`和`du -sh logs`，运行期间每个run完成后监控；剩余空间接近10GB时先暂停下一run并迁移已完成目录。
- 验证命令与结果：只读核对`run_alignment_baseline.sh`和suite脚本；确认launcher固定共享GRPO参数、suite默认两方法及失败即停止行为；无代码修改、无需新增测试。

## 2026-09-14 — LearnAlign第75步长停顿解释

- 改动范围：本轮仅根据正式Clean日志和LearnAlign curriculum执行顺序解释step 74→75的长时间停顿；无训练代码改动，仅更新`develop.md`。
- 根因：默认`learnalign_warmup_prompts=300`且训练batch为4 prompts，因此warmup恰好为75个update。`LearnAlignCurriculum.__iter__`在产出完这75个warmup batches之后、产出第一个selected-data batch之前，同步对完整training pool执行一次静态selector。
- Selector工作量：该阶段对约2764个候选prompt各生成8个answers，合计22,112个额外completions，并逐chunk计算梯度、4096维投影、device-to-host同步、learnability/alignment score、top-25%排序及selection JSON。进度条只统计691个真实actor updates，不单列selector阶段，所以约1小时54分11秒被错误归入74→75这一“步”的wall time。
- 日志判断：`24:59`至`2:19:10`的差值约1:54:11，与selector位置完全吻合；step 75的`2061.32s/step`和夸张ETA是`tqdm`移动平均被该停顿污染，并非真实actor update耗时。79步后恢复正常进一步证明selector已完成。
- 后续行为：LearnAlign selector是warmup后的单次静态选择，本run不会每75步重复；GradAlign则按自身selection interval周期性重算。可通过`selection/learnalign_summary.json`和`learnalign_selection.jsonl`的生成时间验证该阶段完成。
- 验证命令与结果：只读核对`config.py`、`curriculum.py`与`gradient_features.py`相应执行路径；无代码修改、无需新增测试。

## 2026-09-14 — LearnAlign seed 5 selector编译期HBM OOM诊断

- 改动范围：本轮仅分析ziao1节点Mismatch-20% seed 5在warmup/selector边界的失败日志；无训练代码改动，仅更新`develop.md`。
- 直接原因：XLA在编译LearnAlign `feature_fn`时报告`RESOURCE_EXHAUSTED`；单worker可用HBM为95.74GB，编译程序要求104.96GB，超出9.21GB。几乎全部需求来自104.95GB HLO temporary，不是磁盘、checkpoint、Python CPU内存或其他进程占用。
- 触发形状：默认selector一次处理4 prompts×8 rollouts=32条序列；失败程序出现`bf16[32,1,1280,262144]` logits相关临时量，其中单个allocation为20GB，反向scatter临时量为12GB。当前实现对32个completion执行`vmap(value_and_grad)`，先物化逐completion LoRA gradient，再按8个rollouts求prompt mean，放大峰值HBM。
- Seed差异：selector mismatch在生成后才执行rank reversal，因此错误并非20%反转逻辑直接造成；seed、warmup后的model状态及生成长度/shape会影响selector触发的编译形状。seed 0成功不能保证seed 5在相同上限下也能编译，seed 5本次触发了1280长度路径。
- Suite影响：suite脚本遇到单run非零退出会写`failed`并立即退出；因此已完成的seed 0不受影响，但seed 5 GradAlign及后续seed通常尚未启动。失败run会保留截至异常的stdout/checkpoint等部分产物，训练完成后的公共结果导出不会执行。
- 修复边界：重试相同seed/参数大概率复现。降低训练generation长度或LearnAlign的8 rollouts会改变冻结配置/方法口径，不建议。更合适的是在不改变4-prompt生成和8-rollout定义的情况下，将梯度计算拆成每个prompt的8 rollouts，或直接对同一prompt的mean loss求梯度，避免物化32份完整梯度；实施前必须做固定batch feature/score/top-k等价性及TPU HBM smoke。
- 验证命令与结果：读取完整XLA memory report并只读核对curriculum、selector生成batch、`vmap(value_and_grad)`和suite失败即停止路径；无代码修改、无需新增测试。

## 2026-09-14 — LearnAlign内存修复后seed 0可复用性判断

- 改动范围：本轮仅分析数学等价的selector内存重构是否允许复用旧代码完成的seed 0正式结果；无训练代码改动，仅更新`develop.md`。
- 理论判断：若修复仅针对LearnAlign 8-rollout feature path，将同一32-completion batch的逐completion梯度分块/按prompt求均值，并保持rollout生成批次与顺序、binary reward、mismatch、advantage、projection seed、score和stable top-k完全不变，则目标prompt gradient在实数算术下等价，seed 0理论结果应一致。
- 数值风险：JAX/XLA的浮点归约、collective与投影累加顺序改变后可能产生微小误差；若top-25%边界附近多个score非常接近，微小误差仍可能改变selected prompt集合，继而改变后续616个update。数学等价本身不足以直接证明五seed可以跨实现混用。
- 复用门槛：应在固定安全batch上比较旧/新feature最大误差、cosine/Spearman及top-k；随后用seed 0相同warmup状态做一次selector-only replay，与已保存`learnalign_selection.jsonl`比较selected prompt ID，要求Jaccard=1.0。满足后可保留旧LearnAlign seed 0并在metadata记录等价内存修复；否则应重跑该seed。
- 影响隔离：GradAlign共用`PromptGradientEstimator`，因此通用重构也会改变其执行路径。为最大限度保留已完成的GradAlign seed 0，修复应优先限定在LearnAlign的8-rollout路径，保持GradAlign 4-rollout feature path原样；若修改公共4-rollout路径，则GradAlign seed 0也需进行相同等价审计或重跑。
- 非等价方案：将8 rollouts降为4、缩短generation、改用single-correct-rollout gradient或改变projection/selection参数都会改变方法语义，旧seed 0不能与新结果混用。
- 验证命令与结果：基于现有curriculum、shared estimator和selection artifact结构进行静态判断；无代码修改、无需新增测试。

## 2026-09-14 — LearnAlign 8-rollout selector HBM安全分块修复

- 改动范围：在不修改任何共享GRPO或selector数值参数的前提下，修复LearnAlign 4 prompts×8 rollouts在最大序列shape下对32份逐completion gradient同时编译导致的95.74GB HBM OOM；GradAlign默认4-rollout路径保持原样。
- 修改文件：新增`my_example/alignment_baselines/gradient_batching.py`、新增`tests/my_example/alignment_gradient_batching_test.py`、新增可执行脚本`my_example/smoke_learnalign_memory_fix.sh`；修改`my_example/alignment_baselines/gradient_features.py`、`my_example/alignment_main.py`、`my_example/alignment_baselines/curriculum.py`、`my_example/alignment_baselines/README.md`并同步更新`develop.md`。
- 实现语义：LearnAlign仍以相同顺序一次生成4 prompts×8 rollouts，并一次性计算相同binary correctness、Mismatch rank reversal及GRPO advantages；仅将feature反向计算切成4个连续slice`[0:8]`、`[8:16]`、`[16:24]`、`[24:32]`，每次得到一个prompt gradient projection后按原prompt顺序拼接。每个prompt内部仍使用原`vmap(value_and_grad)`、8-rollout mean及同一4096维hash projection，未改score或top-25%选择。
- 影响隔离：`alignment_main.py`只为`method=learnalign`启用promptwise feature path；GradAlign仍对默认4 prompts×4 rollouts执行原单次16-completion feature call。LearnAlign summary新增`gradient_feature_prompt_batch_size=1`，run metadata记录该HBM适配，便于审计。
- 快速验证：新增smoke先运行4个相关host test模块，再用seed5、Mismatch-20%、8-rollout selector执行2个真实update；训练/selector参数之外仅缩小smoke数据规模并跳过pre/post eval，所有大型产物写入`mktemp`目录，成功后自动删除、失败时保留供诊断。运行命令为`./my_example/smoke_learnalign_memory_fix.sh`。
- 本地结果：目标10项unit tests全部通过；相关Python文件`py_compile`、smoke脚本`bash -n`与`git diff --check`通过。全目录discover额外运行20项，其中19项通过、`reward_rank_noise_test`因Codex bundled Python未安装Flax而无法导入；目标mismatch-flow测试已通过其轻量stub路径，非本次代码失败。
- 已知风险/待办：本地没有TPU，尚未验证最大shape实际HBM峰值。promptwise调用理论上将失败程序关键batch维从32降至8，但会增加每generation chunk的feature调用/host同步次数，selector可能更慢。正式续跑前必须在空闲TPU执行新增smoke；数学等价仍可能存在浮点归约微差，旧LearnAlign seed0是否复用需结合固定batch等价或selected-set审计决定。

## 2026-09-14 — LearnAlign分块后速度与seed 0一致性验证方案

- 改动范围：本轮仅估算promptwise feature分块的运行时间影响，并区分快速算子等价验证与完整seed 0 selected-set验证；无训练代码改动，仅更新`develop.md`。
- 速度估计：旧seed 0端到端约6小时15分，其中warmup后静态selector约1小时54分、其余阶段约4小时21分。新路径保持相同32条completion总前反向工作量，但每个4-prompt generation chunk由1次32-completion feature调用变为4次8-completion调用，增加dispatch/device_get同步并显著降低HBM峰值。TPU实测前保守预计selector为旧版1.3–2.5倍，对应全run约6小时49分至9小时06分，即端到端约慢9%–46%；较可能落在7–9小时而非4倍时长。
- 快速A/B验证：应在同一进程、同一个已生成TrainExample上分别执行旧32-completion full-chunk与新4×8 promptwise feature path，比较binary outcomes、selector rewards和advantages逐元素相同，并检查feature `allclose`、逐行cosine、score Spearman及top-k Jaccard。建议门槛为`rtol=1e-4, atol=1e-5`、最小row cosine≥0.99999、Spearman≥0.99999、Jaccard=1.0；使用较短generation shape可让旧路径安全编译，数分钟级完成。
- Seed 0严格验证：短batch A/B只能证明算子等价，不能直接证明完整2764-candidate selected set完全相同。严格比较需要从相同seed和warmup状态用新代码重放到selector完成，然后比较新旧`learnalign_selection.jsonl`的candidate prompt ID、reward/advantage、score及selected ID集合；只需运行到summary生成即可停止，不需要完成691步，但仍需承担75步warmup和一次全池selector。
- 实用判断：若快速A/B全部通过且旧seed 0 top-25%边界score间隔明显大于A/B观察到的数值误差，可将旧seed 0视为等价内存调度下的可复用结果并在实验metadata记录；若top-k边界敏感、Jaccard非1或无法复现相同rollout/RNG状态，主表最严谨做法仍是重跑LearnAlign seed 0。GradAlign seed 0因4-rollout路径未改可直接保留。

## 2026-09-14 — LearnAlign同输入新旧feature路径TPU A/B验证

- 改动范围：新增独立、默认关闭的LearnAlign feature等价验证入口；在同一次rollout、同一actor参数与同一组测试advantage上，比较旧版4 prompts×8 rollouts单次32-completion反向路径和新版逐prompt四次8-completion路径。正式LearnAlign和GradAlign在未设置验证环境变量时不增加任何A/B计算，也不改变算法、训练参数或输出。
- 修改文件：新增`my_example/alignment_baselines/equivalence.py`、`tests/my_example/alignment_equivalence_test.py`和`my_example/verify_learnalign_feature_equivalence.sh`；修改`my_example/alignment_baselines/gradient_features.py`、`my_example/alignment_main.py`、`my_example/alignment_baselines/README.md`并同步更新`develop.md`。
- 验证定义：feature要求`allclose(rtol=1e-4, atol=1e-5)`且逐row最小cosine不低于0.99999；使用确定性非均匀测试权重重算LearnAlign score，要求Spearman在可定义时不低于0.99999，top集合Jaccard等于1.0。短smoke的advantage改为两路径共享的确定性非零零均值向量，仅用于防止短生成恰好全错导致空检验，不进入正式训练或正式selector。
- 运行方式：TPU执行`./my_example/verify_learnalign_feature_equivalence.sh [旧seed0 learnalign_selection.jsonl]`。脚本使用seed0、Mismatch-20%、8 selector rollouts、4096维投影，固定只缩短验证数据规模和generation长度；大型临时model/checkpoint默认在成功后删除。可选旧JSONL参数只报告旧selected/dropped边界间隔，不能代替同输入A/B。
- 验证命令与结果：Codex bundled Python运行新增equivalence与gradient-batching共7项测试，以及既有alignment config/scoring/curriculum/mismatch-flow共10项测试，合计17项全部通过；相关Python文件`py_compile`、脚本`bash -n`和`git diff --check`均通过。真实legacy-32与promptwise-8设备数值比较仍必须在空闲TPU执行。
- 已知风险/待办：A/B为了让旧32-completion路径适配95.74GB HBM，将generation长度缩短至128，因此证明的是batching算子在安全shape上的数值等价，不是完整2764-candidate selector重放。若A/B失败，旧seed0不可复用；若A/B通过但旧top-k边界极小，仍建议重跑seed0或进一步做相同warmup状态的selector-only重放。

## 2026-09-14 — LearnAlign A/B验证提交状态复核

- 改动范围：本轮仅复核本地分支、远端和暂存状态并整理定向提交/服务器拉取命令；无算法或验证代码改动，仅更新`develop.md`。
- 状态结论：`my_example/verify_learnalign_feature_equivalence.sh`已被单独提交并推送为`6dc5011`，但其依赖的equivalence模块、estimator验证入口、测试和说明仍在工作区，需追加一个普通commit；不改写或强推已发布历史。
- 验证命令与结果：`git status --short`、`git ls-files --stage`、`git show HEAD:<script>`和`git log -1 --stat`确认入口脚本已在HEAD及`origin/for_GRPO_8kBaseline`，其余六个代码/说明文件和`develop.md`尚未提交。
- 已知风险/待办：服务器必须拉取后续完整实现commit后才能运行A/B脚本；仅含`6dc5011`的远端状态会因缺少`my_example.alignment_baselines.equivalence`而失败。

## 2026-09-14 — LearnAlign TPU A/B首次失败定位

- 改动范围：本轮仅分析服务器首次同输入legacy-32与promptwise-8验证的异常位置；无验证或训练代码改动，仅更新`develop.md`。
- 现象判断：host端7项测试通过，TPU完成第一次真实update并进入selector；异常由`_verify_promptwise_equivalence`在写出报告后主动抛出，而非XLA HBM OOM、TPU初始化失败或正式训练逻辑异常。因此两条feature路径均已成功执行，但至少一项`allclose`、row cosine、score Spearman或top-set Jaccard门槛未通过。
- 验证命令与结果：失败产物保留在`/tmp/learnalign_equivalence.mYXrNe/equivalence.json`；需读取该JSON后才能判断是浮点容差过严、短batch排名边界敏感，还是promptwise实现存在实质数值差异。
- 已知风险/待办：在读取报告前不放宽阈值、不复用旧seed0，也无需重跑同一A/B；若feature近似一致但top-set变化，仍说明旧seed0复用需要完整selector审计或重跑。

## 2026-09-14 — LearnAlign grouped-loss梯度内存修复

- 改动范围：将上一版四次`1 prompt × 8 rollouts`反向调用替换为一次完整`4 prompts × 8 rollouts`的grouped-loss调用。rollout生成批次、顺序、binary correctness、Mismatch rank reversal、GRPO advantage、4096维投影、LearnAlign score、top-25%选择及691个真实update预算均未改变；GradAlign继续使用原legacy逐completion gradient路径。
- 核心实现：在每个prompt内部继续通过原`one_completion_loss`计算8个completion loss，先求其均值，再对该均值求一次LoRA gradient；外层对4个prompt做`vmap`。实数算术下这等于原实现“先求32个completion gradient、再每8个取均值”，但只物化4份prompt gradient tree，并保持单次selector feature调用，避免上一版四次TPU dispatch与`device_get`同步。
- 修改文件：修改`my_example/alignment_baselines/gradient_features.py`、`equivalence.py`、`curriculum.py`、`README.md`、`my_example/alignment_main.py`、两个LearnAlign smoke/A-B脚本及对应测试；删除仅服务于上一版promptwise切片的`gradient_batching.py`和测试；同步更新`develop.md`。
- 可比性审计：run metadata记录grouped-loss HBM adaptation；`learnalign_summary.json`记录`gradient_feature_prompt_batch_size=4`、`gradient_feature_completion_batch_size=32`及`gradient_aggregation=rollout_mean_loss_before_gradient`。A/B入口改为在同一模型、同一32条tokens和同一advantages上比较legacy completion-gradient与grouped-loss结果，仍要求feature allclose、row cosine、score Spearman及selected-set Jaccard全部达到原门槛。
- 验证命令与结果：Codex bundled Python运行alignment equivalence/config/scoring/curriculum/mismatch-flow共13项测试，全部通过；相关Python文件`py_compile`、两个shell脚本`bash -n`及`git diff --check`通过。
- 已知风险/待办：本地无TPU，尚不能确认最大1280-token shape的实际HBM峰值，也不能提前保证XLA对两种等价自动微分图的bitwise结果。服务器应先重新运行`verify_learnalign_feature_equivalence.sh`；通过后再运行`smoke_learnalign_memory_fix.sh`确认不OOM。若A/B的selected Jaccard不是1.0，旧LearnAlign seed0仍不可与新实现混用；GradAlign seed0不受本次路径变更影响。

## 2026-09-14 — 代码交付命令约定

- 改动范围：确认后续每次完成代码修改时，同时提供本地检查、提交推送和服务器安全拉取命令；本轮无训练逻辑改动，仅更新`develop.md`记录该交付约定。
- 验证命令与结果：无需新增运行时测试；提交前仍执行`git diff --check`及与当次改动对应的定向测试。
- 已知风险/待办：提交命令应列出精确文件，不使用`git add .`，避免将用户未纳入任务的本地文档或其他修改误提交；服务器拉取前必须确认分支和工作区状态。

## 2026-09-14 — LearnAlign grouped-loss TPU A/B仍未通过

- 改动范围：本轮仅根据服务器异常栈定位第二版grouped-loss验证失败阶段；无训练逻辑改动，仅更新`develop.md`。
- 现象判断：新路径没有发生HBM OOM，legacy与grouped两次feature计算均已返回并写出`equivalence.json`；异常是`_verify_grouped_equivalence`读取比较结果后主动中止，说明至少一个feature allclose、row cosine、score Spearman或selected Jaccard门槛未满足。
- 验证需求：必须读取`/tmp/learnalign_equivalence.OWybZV/equivalence.json`中的完整指标，再判断是grouped-loss缩放/实现错误，还是数学等价表达式在JAX/XLA低精度反向归约下产生了不可忽略的数值差异。在报告前不放宽阈值、不恢复正式suite，也不判定旧LearnAlign seed0可复用。
- 已知风险/待办：四prompt短检验的top-1 Jaccard即使为1也不足以证明全池top-25%一致；若feature方向仍有显著差异，需要改成能保持原数值程序的内存调度或统一重跑全部LearnAlign seeds，不能只依赖排名恰好一致。

## 2026-09-14 — LearnAlign grouped-loss A/B数值误差评估

- 改动范围：本轮仅分析服务器`equivalence.OWybZV/equivalence.json`，无训练逻辑改动，仅更新`develop.md`。
- 实测结果：grouped路径相对legacy路径的feature最大绝对误差为`0.007967`、相对误差为`1.6339%`，最小row cosine为`0.998251`；下游score最大相对误差为`0.4221%`，四prompt的score Spearman为`1.0`且top-1 selected Jaccard为`1.0`。相比上一版promptwise路径的最小cosine `0.6790`和约`26%` score相对误差已有本质改善。
- 解释：该结果支持两种实现的gradient方向高度一致及短样本排序一致，但不等于逐元素allclose，也不能仅凭四prompt top-1推出完整候选池top-25%完全一致。当前失败由原先偏保守的`allclose(rtol=1e-4, atol=1e-5)`和cosine `0.99999`门槛触发，而非公式缩放错误或HBM OOM。
- 已知风险/待办：若目标是验证算法级可比性而非bitwise复现，可将验收重点改为更符合selection用途的方向、score排序和top-k稳定性；但在放宽门槛前，应增加候选prompt数量以避免四点检验过弱，并明确旧seed0复用属于数值等价审计而非完全复现。

## 2026-09-14 — LearnAlign 32-prompt selected-set A/B验证

- 改动范围：将原先单chunk、4 prompts、严格feature allclose验证升级为累计32 prompts后统一计算LearnAlign score并比较top-25% selected set；正式训练在未设置验证环境变量时保持不变。
- 实现语义：A/B模式对每个真实selector chunk共享同一模型参数、tokens、binary/Mismatch rewards和实际GRPO advantages，分别计算legacy与grouped features；累计32个prompt后使用实际learnability权重`p(1-p)`重算两侧score。验收仅要求两侧选出的8个source indices完全相同，即Jaccard为`1.0`；feature误差、row cosine、score误差和Spearman继续记录但不作为通过条件。
- 修改文件：修改`my_example/alignment_baselines/equivalence.py`、`gradient_features.py`、`README.md`、`my_example/verify_learnalign_feature_equivalence.sh`和`tests/my_example/alignment_equivalence_test.py`，并同步更新`develop.md`。
- 验证命令与结果：Codex bundled Python运行alignment equivalence/config/scoring/curriculum/mismatch-flow共15项测试全部通过；目标Python文件`py_compile`、验证脚本`bash -n`及`git diff --check`通过。真实32-prompt A/B仍必须在单worker TPU运行。
- 已知风险/待办：32-prompt A/B比4-prompt检查更有代表性但仍不是完整2764-candidate selector replay；报告额外记录非零learnability与非零feature行数。若全部为零，脚本拒绝退化通过，可通过`VERIFY_GENERATION_STEPS=256`增加安全测试生成长度后重测。

## 2026-09-14 — 32-prompt A/B对正式训练的影响复核

- 改动范围：本轮仅解释32-prompt验证为何需要修改公共estimator文件，并复核其运行时开关边界；无训练逻辑改动，仅更新`develop.md`。
- 影响结论：累计legacy/grouped双路径、实际`p(1-p)`重算和selected-set验收仅在显式设置`TUNIX_LEARNALIGN_EQUIVALENCE_REPORT`时启用。正式suite脚本不设置该变量，因此LearnAlign仍只执行一次grouped feature路径，GradAlign仍只执行legacy路径；rollout、reward、Mismatch、selection、训练步数、checkpoint和evaluation均不变。
- 已知风险/待办：不要在正式训练命令或nohup环境中遗留`TUNIX_LEARNALIGN_EQUIVALENCE_REPORT`。可在正式启动前用`env | grep TUNIX_LEARNALIGN_EQUIVALENCE`确认无输出，或显式执行`unset TUNIX_LEARNALIGN_EQUIVALENCE_REPORT`。

## 2026-09-14 — 修复32-prompt A/B分支未初始化调用

- 改动范围：修复A/B验证模式完成legacy/grouped双路径计算后仍落入普通单路径调用，导致`active_feature_fn`未赋值即调用的`UnboundLocalError`；正式算法与训练参数不变。
- 修改文件：修改`my_example/alignment_baselines/gradient_features.py`并同步更新`develop.md`。
- 修复方式：将A/B、正式LearnAlign grouped、GradAlign legacy三种执行路径改成显式互斥分支，每个分支直接计算并赋值`host_features`，移除跨分支共享的延迟函数变量，避免未初始化状态。
- 验证命令与结果：新增三种execution mode互斥选择回归测试；Codex bundled Python运行alignment equivalence/config/scoring/curriculum/mismatch-flow共16项测试全部通过，目标Python文件`py_compile`、验证脚本`bash -n`、确认源码不再含`active_feature_fn`的静态搜索及`git diff --check`均通过。真实32-prompt A/B需在服务器重新执行。
- 已知风险/待办：本次失败发生在第一个selector chunk，未生成有效32-prompt报告或可复用训练结果；失败临时目录可删除。重新测试前服务器必须拉取包含本修复的新commit。

## 2026-09-14 — LearnAlign 32-prompt selected-set A/B通过

- 改动范围：本轮仅审计服务器32-prompt A/B结果并准备剩余Mismatch-20% baseline suite启动命令；无训练逻辑改动，仅更新`develop.md`。
- 实测结论：legacy与grouped路径选择的8/32个indices、source indices及prompt IDs完全一致，selected Jaccard为`1.0`，score Spearman为`1.0`；13/32个prompt具有非零learnability且两侧均有13个非零feature rows，因此不是全零并列的退化通过。最小row cosine为`0.999585`，但按约定不作为selected-set验收条件。
- Seed 0处理：按用户确定的32-prompt selected-set一致性标准，旧LearnAlign Mismatch-20% seed0可保留。旧完整selector边界gap为`0.0`，说明旧全池top-25%边界存在零分并列，因此32-prompt结果不能被表述为对2764个候选完全重放的一致性证明。
- 启动范围：后续suite显式限定`--seeds 5 13 21 42 --methods learnalign gradalign --mismatch 0.2`，每个seed先LearnAlign后GradAlign，避免重复已完成的seed0；正式启动环境必须移除A/B专用`TUNIX_LEARNALIGN_EQUIVALENCE_REPORT`。
- 验证命令与结果：服务器A/B脚本输出`PASS: both paths selected the same 8 of 32 prompt source indices`并正常完成临时训练、模型保存与报告导出。
- 已知风险/待办：启动前确认无残留JAX任务并复核磁盘；按既有约2GB/run估算，剩余8个run约需16GB，仍需为当前checkpoint、模型合并和cache预留额外空间并持续监控。

## 2026-09-14 — LearnAlign正式长度HBM二次修复（2 prompts×8 rollouts）

- 问题定位：Mismatch-20% seed5在warmup第75步进入正式LearnAlign selector后仍发生XLA HBM OOM，程序需求`104.96 GiB`、设备可用`95.74 GiB`。异常栈已进入新版`grouped_feature_fn`，说明修改确实生效；XLA内存报告中的主张量仍为`bf16[4,8,1,1280,262144]`，证明外层四prompt `vmap`被编译器融合回完整`4×8`反向程序，减少gradient-tree输出不足以降低logits/反向临时张量峰值。
- 修复范围：保留一次`4 prompts × 8 rollouts`生成及其原始顺序、binary correctness、Mismatch rank reversal、GRPO advantage、4096维投影、LearnAlign score、top-25%和真实训练配置；仅将grouped-loss feature backward按完整prompt组顺序拆为两次`2 prompts × 8 rollouts`，每次等待小型投影结果就绪以禁止两个大HBM程序重叠，拼接结果后统一传回host。GradAlign及现有GRPO/DTV/DTV-Loo路径不变。
- 修改文件：`my_example/alignment_baselines/equivalence.py`、`gradient_features.py`、`curriculum.py`、`README.md`、`my_example/alignment_main.py`、`my_example/smoke_learnalign_memory_fix.sh`、`tests/my_example/alignment_equivalence_test.py`、`tests/my_example/alignment_curriculum_test.py`，并同步更新`develop.md`。
- 审计信息：启动日志直接打印generation chunk、backward subbatch和每chunk调用次数；`run_metadata.json`记录两次有序`2×8`反向适配；`learnalign_summary.json`记录`gradient_feature_prompt_batch_size=2`、`gradient_feature_completion_batch_size=16`和每个生成chunk两次feature调用。预计最大`[prompt, rollout, ..., vocab]`临时张量第一维从4降到2；计算总量不变，但增加一次TPU dispatch，速度可能小幅下降。
- 验证命令与结果：Codex bundled Python运行alignment equivalence/config/scoring/curriculum/mismatch-flow共18项测试全部通过；目标Python文件`py_compile`、两个shell脚本`bash -n`及`git diff --check`均通过。首次测试暴露mismatch-flow轻量fake estimator缺少新增审计属性，已通过仅用于summary的旧对象回退修复，真实estimator仍明确使用`2`。服务器必须重新运行32-prompt同rollout selected-set A/B，因为`2×8`数值归约路径不同于已通过的`4×8`路径。A/B通过后再运行使用8 selector rollouts的最大长度memory smoke，二者均通过后方可恢复正式seed5/13/21/42 suite。
- 已知风险/待办：本地无TPU，无法直接证明正式1280-token HBM峰值；若`2×8`仍超出95.74 GiB，下一步只能改为`1×8`，代价是每个候选chunk四次dispatch。当前OOM的seed5 run未完成，不可作为有效实验结果；旧seed0能否继续复用取决于新版32-prompt selected-set A/B结果。

## 2026-09-14 — LearnAlign 2×8路径首次A/B失败待审计

- 改动范围：本轮仅根据服务器异常栈区分HBM错误与selected-set验证失败；无算法或训练代码改动，仅更新`develop.md`。
- 现象判断：验证已运行到`_write_grouped_equivalence_report`并成功写出`/tmp/learnalign_equivalence.1Q4a79/equivalence.json`，随后由`report["passed"] == false`主动抛出`RuntimeError`。这说明legacy `4×8`与新版grouped `2×8`都已完成短序列feature计算，本次不是104.96 GiB HBM OOM。
- 验证需求：读取报告中的`selected_jaccard`、两组selected indices/prompt IDs、`score_spearman`、score误差及非零learnability行数后再决定是否调整实现；在报告数据明确前不放宽selected-set验收、不运行正式suite，也不判定旧seed0可复用。
- 已知风险/待办：若仅有一个靠近top-25%边界的样本交换，仍需结合score margin判断；若排序或非零行出现明显差异，应回到数值路径修复，不能把失败改成通过。

## 2026-09-15 — LearnAlign改为保留prompt维度的4×4 rollout分块

- 问题结论：`2 prompts × 8 rollouts` A/B并非可接受的边界微扰。实测最小row cosine为`0.4678`、score相对误差为`33.86%`、Spearman为`0.9838`，top-8中index 0被index 5替换，selected Jaccard仅`0.7778`。虽然13个非零learnability/feature行完全对应，但改变prompt batch维度会改变TPU/FSDP数值程序，因此不能以放宽门槛处理。
- 修复范围：恢复每次feature程序的完整4-prompt维度，将每个prompt的8个rollouts拆成前4和后4，形成两次`4 prompts × 4 rollouts`反向调用；对两次4096维投影梯度逐元素取平均。由于微分、prompt内均值和稀疏线性投影均为线性运算，该结构在实数算术下等价于原8-rollout mean，同时将每个XLA程序的completion数从32降为16，并保留原4-device/FSDP prompt映射。
- 修改文件：`my_example/alignment_baselines/equivalence.py`、`gradient_features.py`、`curriculum.py`、`README.md`、`my_example/alignment_main.py`、`my_example/smoke_learnalign_memory_fix.sh`、`tests/my_example/alignment_equivalence_test.py`、`tests/my_example/alignment_curriculum_test.py`，并同步更新`develop.md`。
- 审计信息：启动日志应显示`generation_chunk=4x8`、`backward_subbatch=4x4`、`backward_calls_per_chunk=2`；summary分别记录prompt batch 4、rollout batch 4、completion batch 16和两次调用。rollout生成、binary/mismatch reward、8-rollout GRPO advantage、projection seed、LearnAlign score、selection ratio及真实update均不变，GradAlign不受影响。
- 验证命令与结果：Codex bundled Python运行alignment equivalence/config/scoring/curriculum/mismatch-flow共18项测试全部通过；目标Python文件`py_compile`、两个shell脚本`bash -n`及`git diff --check`均通过。服务器仍须重新运行32-prompt同输入A/B，必须恢复selected Jaccard `1.0`且确认非退化，然后运行默认正式长度memory smoke。两个TPU验证均通过前不恢复正式suite、不复用旧seed0。
- 已知风险/待办：`4×4`保留prompt维度但改变rollout归约分组，仍可能产生小幅bfloat16差异，因此selected-set必须实测；若仍不一致，应优先采用保留完整`4×8`形状的rematerialization，而不是继续缩小prompt维度或放宽验收。

## 2026-09-15 — LearnAlign 4×4 grouped-loss A/B失败与completion-gradient顺序恢复

- 问题结论：服务器32-prompt实测中，`4×4` grouped-loss路径的selected Jaccard仍为`0.7778`，top-8中index 0被index 5替换；最小row cosine为`0.6246`，score Spearman为`0.9856`，score最大相对误差为`27.10%`。这不是可以通过放宽阈值接受的旧seed0复用证据。
- 修复范围：移除“先对rollout loss求均值、再求prompt gradient”的grouped-loss AD图。新的内存分批路径对每个`4 prompts × 4 rollouts`子批直接复用legacy实现：先求每条completion gradient，再按prompt平均、再做4096维稀疏投影；两个rollout子批的投影结果最后取均值。这保留了原completion-level differentiation顺序，只改变HBM调度。
- 修改文件：`my_example/alignment_baselines/gradient_features.py`、`equivalence.py`、`README.md`、`my_example/alignment_main.py`、`my_example/smoke_learnalign_memory_fix.sh`及`develop.md`。LearnAlign的rollout生成、binary/Mismatch reward、8-rollout advantage、projection seed、score、top-25%与真实训练不变；GradAlign不受影响。
- 验证结果与顺序：Codex bundled Python运行alignment equivalence/config/scoring/curriculum/mismatch-flow共18项测试全部通过；目标Python文件`py_compile`、两个shell脚本`bash -n`及`git diff --check`通过。服务器必须先重跑32-prompt同rollout selected-set A/B；只有Jaccard为`1.0`才可考虑复用旧LearnAlign seed0。随后独立运行默认最大长度memory smoke确认不再OOM。
- 已知风险/待办：分批仍会改变TPU/XLA的batch形状，因此A/B结果不能提前保证。若该路径仍改变selected set，不再继续放宽验收或拆小批次；改为完整`4×8` selector-only rematerialization或用统一内存适配重跑全部LearnAlign seeds。

## 2026-09-15 — LearnAlign completion-gradient分批服务器验收结论

- 改动范围：本轮仅审计服务器A/B与HBM smoke结果，无新的算法或训练代码改动；同步更新`develop.md`。
- A/B结果：完整`4×8` legacy与`4×4 + 4×4` completion-gradient分批在32 prompts上的selected Jaccard为`0.7778`，top-8中index 0被index 5替换；score Spearman为`0.9842`，最小row cosine为`0.6269`。因此不能把旧legacy LearnAlign seed0与新分批路径的其他seeds混合作为同一个5-seed结果。
- HBM结果：seed5、Mismatch-20%、8 selector rollouts的最大长度smoke完成两个training steps、model save、artifact export和最终summary断言，输出`PASS: 4x4 rollout-subbatch completion-gradient path completed`；未再出现104.96 GiB HBM OOM。
- 实验决策：新路径已可作为统一的LearnAlign实现运行全5 seeds。可先运行seeds 5/13/21/42，然后仅补跑LearnAlign seed0；GradAlign未使用该分批路径，其旧seed0保持有效，无需重跑。
- 已知风险/待办：唯一仍可尝试保留旧seed0的技术路线是保留完整`4×8`shape并对selector引入rematerialization/新的XLA内存调度，但其HBM是否足够、A/B是否一致都未知，而且会引入新一轮开发与TPU验证。在已知补跑seed0约需6小时的情况下，不建议冒这个风险；不应通过seed特殊分支、强制复用旧selected set或修改tie-breaking来规避重跑。

## 2026-09-15 — Clean alignment baseline剩余seeds启动范围确认

- 改动范围：本轮无训练代码改动，仅更新`develop.md`并明确clean实验重跑范围。
- 结论：旧`4×8` legacy路径完成的clean LearnAlign seed0不应与新内存分批路径的其他seeds混合，后续需单独补跑；GradAlign未使用LearnAlign feature分批路径，已完成的clean GradAlign seed0可保留。
- 启动范围：新suite只运行clean的seeds 5/13/21/42及methods LearnAlign/GradAlign；等该suite结束后，另行只补跑clean LearnAlign seed0。
- 已知风险/待办：停止旧suite前需确认clean GradAlign seed0已完成training、model save、post-train evaluation与status写入；仅看到progress bar到100%不足以证明所有artifact已完整。

## 2026-09-15 — LearnAlign/GradAlign论文算法与当前实现审计

- 改动范围：无代码改动；只阅读两篇原文PDF、GradAlign官方仓库公开源码及当前alignment入口、curriculum、scoring、gradient features、数据/奖励链路，并同步更新本日志。
- 修改文件：仅`develop.md`；冻结训练框架和新增baseline算法均未修改。
- 审计结论：LearnAlign保留warmup、8-rollout binary success的`p(1-p)`、双边learnability加权cosine及全池Eq.8 row mean静态top-N；GradAlign保留每轮on-policy重新估计参考梯度、candidate与平均参考梯度cosine、top-M/q与周期训练。标准数据为2764 training prompts、308 held-out；GradAlign固定使用held-out前30个prompts，源数据先按42+experiment seed shuffle，非官方1319-test数据，也没有按难度或结果挑选。
- 标准流程：LearnAlign300-prompt warmup占75/691 updates，筛选688/2764 prompts后循环训练剩余616 updates；GradAlign每普通轮160候选选40、训练10 updates，共70轮，candidate/reference各4 selector rollouts。真实update仍为4 prompts×4 answers及原dense reward/KL配置。
- 必须披露的适配：LoRA子空间梯度、4096维确定性哈希投影、真实dense reward而非原binary训练、LearnAlign selector强制KL=0（原文Eq.7含KL项）、warmup计入总预算、GradAlign参考集/候选池/rollout规模及20% rank-reversal污染而非原文50%随机binary奖励噪声。不能表述为原文实验设置的严格逐项复现或保证所有差异仅为极小数值误差。
- Mismatch审计：binary reward的组内rank reversal保持组均值和`p(1-p)`，但改变answer对应advantage与梯度；GradAlign参考保持clean，候选及真实training按相同prompt/seed hash污染。clean记录用于审计，不直接覆盖被污染selector reward。
- 验证命令与结果：bundled Python执行`python -m unittest tests.my_example.alignment_scoring_test tests.my_example.alignment_config_test tests.my_example.alignment_curriculum_test tests.my_example.alignment_mismatch_flow_test tests.my_example.alignment_equivalence_test`，18项测试通过；静态核对上述源文件与论文公式。未在本地执行TPU/full-seed训练；这些测试不是全参数梯度与投影梯度筛选一致性的证明。
- 已知风险/待办：4-rollout参考梯度方差、LoRA/哈希投影对排序的影响、LearnAlign selector KL省略需在论文适配细节披露；官方GradAlign梯度loss也使用response token mean，不能仅因论文写序列log probability就判定当前token mean独有偏离。新LearnAlign内存分批与旧路径selected-set A/B已失败，应沿用全seeds统一新实现与重跑旧LearnAlign seed0的既定决定。

## 2026-09-15 — Alignment运行开销、validation刷新与top-K/q参数说明

- 改动范围：无代码改动；静态评估两方法计算量、核对GradAlign原文§4.4/Algorithm 1/Appendix A Table 5及当前配置/curriculum，仅更新`develop.md`。
- 修改文件：仅`develop.md`；未修改selector参数、训练预算或现有methods。
- 计算结论：标准691 updates下，LearnAlign一次全池生成2764×8=22112条selector answers；GradAlign70轮共11056 candidate-prompt exposures，各4 answers共44224条，参考30×4×70=8400条，合计52624条，额外selector规模为LearnAlign的2.38倍。加入共同真实训练11056条answers后，生成数量代理为63680/33168≈1.92倍；不包含共同pre/post/周期eval，也不是严格墙钟或FLOP比。
- 刷新结论：当前validation问题固定为同seed held-out前30个，运行期间不重新抽问题；每10个真实GRPO updates（起点0/10/.../690）重新生成参考answers并重算平均梯度。论文Table 5的Selection Interval (U steps)=10指update steps，不是每10个selection rounds更新validation题目。
- 参数结论：`--selection-ratio 4`表示q=4、保留1/q=25%；top-K筛选数量由此派生，不是另一个独立selector CLI参数。LearnAlign全池top-K向下对齐batch4为688；GradAlign普通轮160选40，末轮16选4。生成`--top-k 64`是token decoding限制，与data selection top-K无关，eval greedy top-k=1亦独立。
- 验证命令与结果：静态阅读alignment config/curriculum、generation config、run script及原文Table 5；整数计数与循环轮数交叉核对通过，`git diff --check`通过。未执行新的TPU训练或性能profiling。
- 已知风险/待办：接近2倍墙钟仅由计算规模解释为合理预期，不证明所有时间都由算法必要开销造成；长短answers、vmap反向/投影同步、首次JIT编译及eval会改变真实比例。当前缺乏分阶段计时，不能给出优化空间或各项耗时的精确百分比。

## 2026-09-15 — 25% prompt selection与5%/10% completion filtering可比性评估

- 改动范围：无代码改动；核对fixed-filter比例、alignment配置与取样语义，仅更新`develop.md`。
- 修改文件：仅`develop.md`；未改变正在运行的q=4矩阵或冻结配置。
- 审计结论：random/reward的5%/10%是当前训练completions的排除比例；alignment的25%是prompt candidate selection的保留比例。LearnAlign静态688/2764缩小后续题目覆盖并重复训练，存在过强选择风险；GradAlign每轮160选40且仍进行10个完整4×4 updates，75%仅针对额外候选池，不代表永久删除全训练集75%或训练量减少75%。
- 评估结论：q=4不能仅因采用默认值就认定为当前dense-reward GSM8K的最优预算，也不能仅凭75%就判定结果无效/不公平。论文须披露selection单位、候选/保留规模、691updates、独立prompt覆盖及额外计算；更低保留率可能提高纯度，也可能损失覆盖，需实验而非预设方向。
- 参数限制：当前`selection_ratio`为大于1的整数，q=2只支持50%保留；90%/95%保留对应q≈1.111/1.053，无法通过现有CLI直接设置，不能误把`--selection-ratio 0.9`当作90%保留。若获授权实现细粒度keep fraction，需要独立baseline配置/候选整除规则和预算测试，而不改冻结methods。
- 验证命令与结果：`rg`静态核对`run_reward_rank_noise_suite.sh`、`fixed_filter_trainer.py`、alignment config/curriculum及此前流程统计；`git diff --check`通过。未执行新训练、未声称任何keep fraction的效果已验证。
- 已知风险/待办：主表对比不同筛选预算的算法不能被解释为同过滤率controlled comparison；如需控制预算归因，可另做prompt-level同预算random或小规模retention敏感性实验，但不应盲目重跑全部已冻结methods或中途切换正在运行的矩阵。

## 2026-09-15 — 核实LearnAlign 0.95含义与两方法原文筛选预算

- 改动范围：无代码改动；用PDF skill核对上传LearnAlign原文§5.1/Table 1/Appendix G Table 11及GradAlign Appendix A Table 5，仅更新`develop.md`。
- 修改文件：仅`develop.md`；未调整q、保留率或正在运行的实验。
- 原文结论：GradAlign多数设置q=4、每轮候选保留25%，Countdown例外q=20、保留5%。LearnAlign正文0.95为evaluation top-p，不是95%训练数据保留率；GSM8K主实验top-N为100/500/1000/2000，其中2000/7473≈26.8%，与当前25%接近；Appendix Table 11还比较3000/4000/5000/6000，最高表中结果为4000/7473≈53.5%。另一个0.95是LIMR耗时比较倍率，不是LearnAlign keep fraction。
- 决策结论：不能以“恢复LearnAlign原文95%保留”为理由调整当前实现；25%有接近原文主实验规模的依据但不是算法固定值或当前Gemma/dense-reward/noisy任务已验证最优值。若调整，应定义为额外预算适配/敏感性实验。
- 验证命令与结果：对已提取原文全文`rg -n '0\\.95|0\\.05'`及相应完整表格/上下文核对，`git diff --check`通过；未执行训练。
- 已知风险/待办：原文subset比例并不保证当前更小候选池和不同模型/奖励下的性能；避免把token-level top-p与prompt-level top-N/q混为一谈。

## 2026-09-16 — 核实LearnAlign静态top-N与GradAlign固定参考问题/动态梯度

- 改动范围：无代码改动；使用PDF skill复核LearnAlign Figure 2/§4.4及GradAlign §4.4/Algorithm 1，与当前curriculum和入口逐项对照，仅更新`develop.md`。
- 修改文件：仅`develop.md`；未修改训练逻辑或配置。
- LearnAlign结论：原文描述warmup模型估计全池learnability/projected gradients、一次top-N选择、随后在selected subset上post-training，没有规定训练期间周期重新计算/更新top-N。当前warmup75步后选688prompts，循环取样完成剩余616updates，符合这种静态selection模式；不是无限训练，也不复用selector answers，真实训练每次重新生成answers/rewards/advantages。
- GradAlign结论：原文Algorithm 1把参考问题集Pv作为固定输入，每轮对其中问题重新采样rollouts并重算平均参考梯度；没有基于模型难度/成功率重新抽参考问题的步骤。当前held-out前30个prompts固定，每10个updates更新其answers、binary rewards、advantages和梯度，同时重选candidate training prompts，符合该更新模式。
- 验证命令与结果：阅读两原文相关方法段落、`curriculum.py`静态selector与round循环、`alignment_main.py`固定reference切片，`git diff --check`通过；未执行新训练。
- 已知风险/待办：LearnAlign静态筛选可能产生后期评分陈旧，GradAlign固定小参考集可能出现全对/全错导致有效梯度减少，但这属于方法/估计限制，不能直接判定为遗漏原文动态换题步骤。动态更新LearnAlign top-N或动态重选GradAlign reference应视为另行授权的新变体，不能无披露地混入已冻结baseline。

## 2026-09-16 — 解释固定LearnAlign问题子集如何支持多步RL训练

- 改动范围：无代码改动；使用PDF skill核对原文2000-step selected-subset实验描述，与当前cyclic curriculum及GRPO rollout/update流程对照，仅更新`develop.md`。
- 修改文件：仅`develop.md`；训练、selector及配置未修改。
- 结论：top-N限定可采样问题身份，不限制更新次数；重复访问selected prompts时用当前模型重新生成answers、重算rewards/advantages并更新模型，可以进行多轮访问直到指定step budget。原文2000steps为更新预算，不是要求2000个不同问题或周期重新选top-N。
- 当前数量：688selected prompts在剩余616updates中贡献616×4=2464次prompt访问，平均每题约3.58次；真实training每题访问生成4answers，不复用selector阶段8answers。一般GRPO同一rollout内部多次优化可以复用回答，当前num_iterations=1；不能泛称所有GRPO每个optimizer子步都必定重新生成。
- 验证命令与结果：静态读取原文实验段落、`curriculum.py`有限循环及`grpo_learner.py`rollout/update流程；`git diff --check`通过；未执行训练。
- 已知风险/待办：多次访问可能偶然生成相同答案，重新采样不保证文本不同；重复训练题目与重新计算selection scores是两种独立操作。

## 2026-09-16 — 区分论文说明、作者实现未知项与GradAlign动态性

- 改动范围：无代码改动；使用PDF skill复核LearnAlign公开四步流程及GradAlign Introduction/§3.1/§4.4，对照当前selector代码，仅更新`develop.md`。
- 修改文件：仅`develop.md`；冻结实现、候选预算及刷新频率不变。
- 表述修正：LearnAlign warmup后一次全池top-N是公开算法说明支持的实现选择；论文未描述周期刷新，不能进一步保证未核验的作者训练脚本绝无未披露刷新。当前属于依据论文说明的实现加已披露适配，不是作者源代码级等价复现。
- GradAlign动态性：原文明确针对RL非平稳性周期重算validation梯度、重评candidate训练问题，Pr/Sr随round定义；固定Pv并不使算法静态。当前每10updates更换候选训练问题、重采样双方answers和重选training subset，参考题目固定但梯度方向随模型变化。
- 原因与推断：LearnAlign减少重复全池梯度估计的开销、GradAlign固定参考保持目标分布稳定，是合理工程/方法解释，不应冒充作者明确论证的唯一原因；重选reference可成为变体而不是论文禁止的操作。
- 验证命令与结果：静态核对论文相关段落和`curriculum.py`一次ranking/round循环；`git diff --check`通过；未执行训练。
- 已知风险/待办：当前GradAlign候选轮换为seed-shuffled pool上的确定性游标循环，是我们实例化候选池的方式，不应称为原文指定的唯一sampling策略；固定小reference仍可能出现有效梯度不足，动态性不保证最优性。

## 2026-09-16 — 澄清LearnAlign selected池大小与单step batch大小

- 改动范围：无代码改动；核对正式alignment启动脚本的batch4/generations4及`cyclic_batches`取样循环，仅更新`develop.md`。
- 修改文件：仅`develop.md`；未修改训练或数据取样。
- 结论：688是selected prompt pool总大小，不是单step batch；每个日志training step读取4prompts，每题生成4answers，共16completions。`cyclic_batches`每批仅取range(batch_size)的4个元素，游标前进4，688/4=172steps才遍历一轮，之后回到池开头。
- 示例核对：warmup结束后全局step76取selected顺序1–4，step77取5–8，step247取685–688，step248回到1–4；616个selected训练steps对应3个完整遍历及100批，达到总691steps后结束。此顺序指当前selected列表位置，不是原数据集source index。
- 验证命令与结果：静态读取`run_alignment_baseline.sh`、`train.py`、alignment curriculum/data_utils；`git diff --check`通过；未执行训练。
- 已知风险/待办：prompt batch、展开后的completion batch与TPU内部microbatch切分是不同概念；解释batch4时需明确单位为prompts，不能把池688当作batch或把16answers当作16个不同问题。

## 2026-09-17 — 汇总LearnAlign/GradAlign论文复现取舍与TPU实现边界

- 改动范围：无代码改动；使用PDF skill核对两篇原文方法与参数，对照当前alignment实现，仅更新`develop.md`。
- 修改文件：仅`develop.md`；未修改任何冻结训练、selector、投影或启动配置。
- 算法保留：LearnAlign warmup后一次全池learnability p(1-p)加梯度余弦一致性排名、静态top-N训练；GradAlign固定参考问题集但每10updates重新rollout并更新参考/候选梯度、按cosine选top-1/q。当前q=4，LearnAlign选688/2764；GradAlign通常160候选选40，每题真实训练仍生成4answers。
- 适配披露：统一Gemma-3-1b-it/LoRA、4prompts×4answers、LR1e-6、KL0.08、691updates；LearnAlign300prompt warmup计入预算，selector8rollouts；GradAlign参考30、双方selector4rollouts而非原文通常16（噪声参考更高）。selector仅policy梯度、KL系数0，LearnAlign不同于原文含KL梯度公式。selector使用binary correctness，真实训练保持原dense reward；20%稳定prompt-hash组内rank reversal不同于GradAlign原文50%问题随机奖励噪声。
- TPU程度：使用JAX/Flax NNX自动微分、jit/vmap和原TPU训练/rollout链路，计算真实LoRA梯度后压缩4096维；CPU只接收投影特征做排序/记录，不承担模型反向传播。单worker4设备mesh沿用原框架，未实现作者多主机/PyTorch部署。LearnAlign内存分块保持8个answers共同算advantage，但数值/选择并非已证明与旧实现等价；旧LearnAlign seed0需要新路径重跑，GradAlign旧seed0未因该修复改变。
- 新核查风险：`project_gradient_tree`的bucket=mixed%4096、sign取mixed最低位，符号完全由bucket奇偶决定，同桶坐标符号不独立；因此只能准确称为当前确定性哈希压缩，不能声称标准独立符号JL/CountSketch保距保证。该问题对筛选和性能影响尚未量化，本次未修复，需独立投影保真验证后定稿论文实现描述。
- 验证命令与结果：bundled Python运行`python -m unittest tests.my_example.alignment_scoring_test tests.my_example.alignment_config_test tests.my_example.alignment_curriculum_test tests.my_example.alignment_mismatch_flow_test tests.my_example.alignment_equivalence_test`，18项通过；静态核对原文和配置，并对4096维bucket/sign奇偶关系进行算术核查；`git diff --check`通过。
- 已知风险/待办：单元测试不证明投影保真或完整TPU五seed矩阵完成；统一update预算不等于统一selector算力预算；LearnAlign原文无作者代码级等价保证，两个baseline应表述为保留核心评分规则的JAX/TPU适配实现，不是原实验设置的严格复现。

## 2026-09-17 — 评估哈希投影符号耦合影响与免完整重训审计方案

- 改动范围：无代码改动；只读核对gradient_features、scoring、curriculum和现有artifact字段，查阅feature hashing原始论文，仅更新`develop.md`。
- 修改文件：仅`develop.md`；未改变在跑实验的投影、筛选或训练配置。
- 确认影响：4096维时当前符号只依赖bucket奇偶，是对无符号bucket-sum特征的固定逐维翻转；点积/范数/余弦均与无符号bucket-sum相同。跨坐标collision项不会由独立符号在期望中消除，可能扭曲LoRA梯度相似度、排序和selected prompts；不直接替换真实GRPO训练梯度，也不影响DTV等原方法。误差方向/大小依赖真实梯度，不能从维度4096或当前performance推断可忽略。
- 免完整重训方案：在同一冻结checkpoint、同一批生成tokens/rewards/advantages及同一原始LoRA梯度上，对比精确LoRA内积/余弦、当前hash和bucket/sign去耦合的signed sketch（多个hash seeds）。先用随机32–64个train prompts测geometry，再扩128–160个做评分/selection审计；GradAlign一轮完整160候选+30参考可以直接审计该轮top40，LearnAlign子集只能作为局部评分/几何诊断，不证明原2764全池top688相同。全程不更新模型、不重复rollout改变对照条件、不增大TPU梯度microbatch以规避HBM问题。
- 可用性边界：当前JSONL没有原始梯度/4096维features/tokens，不能仅凭summary、边界gap或旧分块A/B证明hash保真。已有final/step500checkpoint可作事后审计，但若无step75 checkpoint和历史tokens，则不能声称恢复LearnAlign历史selector状态或证明所有历史selection不变。
- 报告指标：原空间与sketch余弦绝对误差/符号一致率（近零分开）、实际method score Spearman、top-k交集占比与Jaccard、cutoff margin、selected污染比例，重复多个小批/可用checkpoints。阈值只能作为事前诊断标准而非通用论文保证；high rank agreement不证明训练performance不变。
- 验证命令与结果：静态读取`project_gradient_tree`、selector scoring和JSONL writer；原文Feature Hashing for Large Scale Multitask Learning Definition1/Lemma2确认signed hashing的无偏点积论证；`git diff --check`通过。无服务器checkpoint/梯度可访问，未实际执行TPU审计，未给出实际误差结论。
- 已知风险/待办：若审计误差小，可披露当前hash adaptation及审计范围并保留已有结果，不能称严格等价；若明显改变排名，应修正实现后重跑受影响新baseline或降级为明确标注的近似变体/附录结果，不能只更名JL掩盖差异。本次未新增验证脚本，后续需独立read-only审计文件而非改训练入口。

## 2026-09-17 — 用公式与toy梯度解释bucket奇偶符号的固定性及排序影响

- 改动范围：无代码改动；仅更新`develop.md`，未修改训练或投影实现。
- 修改文件：仅`develop.md`。
- 固定性：当前projection_seed为experiment_seed；同一seed、维度和梯度tree结构下坐标hash/bucket/sign在所有prompts和steps固定。4096为偶数使mixed%4096与mixed同奇偶，故sign=(-1)^bucket；不是每个step重新抽正负号，也不是由梯度数值正负决定。不同实验seed可改变bucket映射，但不能消除sign耦合。
- 数学核对：当前特征phi_b(g)=(-1)^b sum_{i:h(i)=b}g_i，点积中bucket符号平方为1，额外collision项sum_{i!=j,h(i)=h(j)}g_i f_j仍保留。因此同bucket求和可能改变cosine甚至符号及ranking，不直接修改真实training梯度。原始负坐标仍有负值，不能误述为把梯度取绝对值。
- Toy结果：同桶g=(1,0)、f=(0,1) cosine0→1；g=(2,-1)、f=(-1,2) cosine-0.8→1。两桶映射h=(0,0,1)、phi(x)=(x1+x2,-x3)，参考r=(1,0,1)，A=(1,-1,1)、B=(0,1,1)原cosineA0.8165>B0.5，当前压缩A0.7071<B1，展示top1可改变。全部为构造性反例，非本实验实际误差估计。
- 验证命令与结果：bundled Python纯算术核对toy cosine，结果如上；静态核对projection_seed传入和bucket/sign代码；查阅scikit-learn feature hashing官方说明独立符号的作用；`git diff --check`通过。
- 已知风险/待办：独立signed hash只提供在适当随机性假设下的内积期望性质，不保证单个压缩结果或cosine精确；实际4096维真实梯度误差仍需同梯度审计，toy反例不证明已有实验全部失效。

## 2026-09-17 — 区分初始梯度压缩与HBM修复并评估结果使用边界

- 改动范围：无代码改动；仅更新`develop.md`，按用户要求不修改任何实现。
- 修改文件：仅`develop.md`。
- 历史核对：`git show 175779f:my_example/alignment_baselines/gradient_features.py`已包含4096维bucket/sign投影及当前符号耦合；该提交早于`a8ac7f0 Fix LearnAlign selector HBM overflow`。因此压缩不是OOM修复才引入，早期即用于紧凑相似度计算、避免存储全池全维梯度和稠密投影矩阵；HBM修复主要改变LearnAlign反向分批/调度，未更改projection维度和hash规则。
- 修改评估：若目标是带独立符号的hash sketch，应解耦坐标sign和bucket，保持4096维、已有分批、reward/selection预算与真实trainer不变；核心几行，连同单元测试、审计及metadata说明属于局部修改。仍有一般压缩误差，正确signed hash不等于原始梯度严格保真；TPU速度/HBM实际变化需测量，不能无证据保证。
- 结果边界：当前训练和eval是真实当前实现的结果，不因该问题自动作废，但尚不足以作为忠实LearnAlign/GradAlign复现证据。审计前保持所有seed同版本；审计影响小则披露近似及范围，影响大需重跑受影响两新baseline或明确降级近似变体/附录结果。不能无披露把新旧hash结果混合；原DTV等不受此投影问题影响。
- 验证命令与结果：只读`git log`、`git show 175779f:...`、`git show --stat a8ac7f0`及相关开发记录；`git diff --check`通过。未运行新的梯度审计/训练，实际排名差异和performance影响仍未知。
- 已知风险/待办：小范围代码修复不代表既有实验结果只需小范围替换；两个methods共享投影函数，真正改变投影可能同时影响二者，是否需补跑取决于可用验证证据及论文声明，不得声称GradAlign不受新投影修改影响。

## 2026-09-17 — 用截图启动时间估算Mismatch-20%方法墙钟

- 改动范围：无代码改动；按用户截图时间戳及suite串行顺序估算，仅更新`develop.md`；投影审计按用户意愿延后至seed42两方法结束并查看结果之后，本次不创建自动监控。
- 修改文件：仅`develop.md`。
- 耗时数据：LearnAlign seed0/5/13/21分别为6:15:01、6:22:26、6:35:19、6:10:39（启动至下一GradAlign启动）；GradAlign seed5/13/21分别为12:05:06、11:52:18、12:01:25（启动至下一seed LearnAlign启动）。GradAlign seed0到重启suite seed5的27:06:00包含中断/人工恢复区间，不作为连续运行估计纳入均值。
- 均值：LearnAlign四次平均6:20:51；当前修复后seed5/13/21平均6:22:48；GradAlign三次平均11:59:36。GradAlign约为LearnAlign四次平均的1.89倍，或当前路径均值的1.88倍。
- 预测：seed42 LearnAlign从20260917_065923开始，按当前路径均值下一GradAlign预计同目录时区2026-09-17 13:22左右启动，二者预计2026-09-18 01:22左右结束；为有条件外推，不证明进程当前状态或成功结束。
- 验证命令与结果：Python datetime计算截图相邻启动时间差与均值；只读核对`run_alignment_baseline_suite.sh`按seed外层、method内层串行且失败退出；`git diff --check`通过。
- 已知风险/待办：上述为含pre/post评测、selector、保存/导出的整次run启动间隔，非纯optimizer训练时长；服务器目录时间戳时区未确认，不能直接当北京时间；截图未提供GradAlign seed42启动或各run exit_code，最终完成/精确墙钟应以suite status与日志为准。LearnAlign旧seed0不同内存路径，正式效率报告应优先同版本样本。

## 2026-09-17 — 从上传LearnAlign selection记录初步评估投影审计敏感点

- 改动范围：无代码改动；只读解析上传`pasted-text.txt`的2764条LearnAlign候选记录，核对scoring/curriculum，仅更新`develop.md`。
- 修改文件：仅`develop.md`；未新增脚本、未修改训练或开展TPU审计。
- 统计：全池535正分、256负分、1973零分；入选688含全部535正分及153零分，无负分。153零分恰好为source顺序最早的153条零分记录，source_index最大210；selected min与dropped max同为0，边界gap0。零分填充占selected22.24%，其中96条V=0（全对40、全错56），57条V>0。
- 非零learnability检查：1625条V>0，其中834条score恰为0（51.32%）；零score不证明原始/压缩gradient为零，也可能来自正交，需TB nonzero_gradient_fraction或features norms进一步区分。JSONL p、V公式和binary数值合法性均一致，组内binary总数保留错误0。
- 污染统计：pool hash-selected597/2764=21.60%，selected118/688=17.15%；effective分别333/2764=12.05%、99/688=14.39%。这些是selector rollout的描述统计，不代表训练时每次reward mismatch有效率，也不证明投影保真或成功排除全部污染。
- 风险结论：若只改变现有正分内部排名且score符号/zero状态不变，入选身份可保持，因为正分全部入选；但selected列表按score排序，训练访问顺序仍可能改变。当前cutoff为零并列，最值得审计score sign/zero变化，不能把高Spearman当作selector等价证明；没有原始梯度不能估计真实误差百分比，也不能把全部153零分名额视为已发生的投影损失。
- 验证命令与结果：bundled Python逐条JSON解析/计数、p与p(1-p)一致性和stable zero tie检查通过；静态核对summary字段和selected顺序；`git diff --check`通过。
- 已知风险/待办：仅有一个LearnAlign selection文件，未知具体seed与版本，不能外推GradAlign或所有seeds；需用户提供匹配summary及可用TB nonzero-gradient指标。先完成现有实验并查看结果，再做独立同梯度审计，按用户既定安排执行。

## 2026-09-17 — 澄清非零learnability允许零alignment score

- 改动范围：无代码改动；仅更新`develop.md`，核对用户提供summary与`learnalign_scores`。
- 修改文件：仅`develop.md`。
- 公式结论：a_i=(1/N)sum_j V_i V_j cos(phi_i,phi_j)，等价于z_i dot mean(z)，z_i=V_i normalize(phi_i)，包含j=i。V_i>0不要求a_i非零；正负pairwise alignment可抵消，使z_i与平均方向正交，即使每个feature非零也可以得到精确零分。
- Toy核对：四个unit gradients为(1,0)、(-1,0)、(0,1)、(0,1)，全部V=0.25，则mean(z)=(0,0.125)，前两个score0、后两个score0.03125。自相似正项被反向梯度负项抵消，不需要投影错误才能产生零分。
- 表述修正：先前834个V>0且score0是待区分的观察，不是bug或hash误差证据；不能只凭零分数量判定projection影响。用户summary确认8-rollout估计、4×4反向两次平均、预算/保留数，但只含配置无feature norm/实际cosine分布，无法区分零feature、正交/抵消或投影改变。
- 验证命令与结果：静态核对`scoring.py`与summary字段，手工验证toy weighted dot公式；`git diff --check`通过。未执行TPU梯度审计。
- 已知风险/待办：score0合法并不证明当前hash保真，两件事应分开；沿用先看完整训练结果后进行独立梯度审计的安排。

## 2026-09-17 — 澄清压缩评分符号与原始梯度alignment符号

- 改动范围：无代码改动；仅更新`develop.md`。
- 修改文件：仅`develop.md`。
- 结论：当前scores是在当前压缩空间按公式正确计算，但压缩collision项可能改变原始LoRA空间内积/余弦及LearnAlign加权平均score的正负号；不能未经同梯度审计声称原空间符号保真，也不能断言所有或多少已有符号错误。问题不是bucket符号随机把score翻转，而是坐标合并改变几何关系。
- 对上传selection解释：535正分、256负分、1973零分是当前压缩空间的真实分类，当前全部正分入选的行为成立；原空间重新评分后的各类数量未知。此前toy负cosine→正cosine证明可能性，不量化实际实验影响。
- 验证命令与结果：依据已核对投影/评分公式与toy算术；`git diff --check`通过。未新增训练或梯度审计。
- 已知风险/待办：符号一致率与top-k overlap是后续关键指标，不能由当前性能、summary配置或零分合法性推断；按用户既定安排等待完整训练结果后验证。

## 2026-09-17 — 设计独立投影保真审计代码与复杂度边界

- 改动范围：无代码改动；只读检查alignment模型恢复、feature estimation和旧分块验证脚本，仅更新`develop.md`。用户尚未授权实现审计文件。
- 修改文件：仅`develop.md`；未新建验证代码或修改训练入口。
- 设计：新增独立audit Python入口（加载冻结checkpoint、生成一次selector answers、保持reward/noise/全组advantage、估计同一批LoRA原始梯度）、shell启动包装及轻量toy单元测试；复用已有模型/dataset/noise/scoring辅助函数，不调用trainer.train、不写原run目录、不覆盖checkpoint、不改变正常selector默认路径。旧feature_equivalence脚本比较分块路径且会训练，不适用本次投影审计。
- 比较：同一原始LoRA梯度分别计算精确Gram/cosine、当前4096 hash和去耦合signed hash多seed；分开报告geometry、method score符号（近零单列）、rank、top-k membership/order、V=0/zero-feature与zero-score抵消。先核对审计当前hash结果与现有estimator对应路径的一致性，避免AD输出图改变造成的数值差异混入投影误差。
- 规模：随机32–64 train prompts先做geometry smoke，保持LearnAlign8-rollouts及4×4两次backward（全8算advantage）；完成后LearnAlign128子池评分仅作局部诊断，不能证明全2764 selector一致。GradAlign完整160 candidates+30固定reference、一轮top40可审计完整该轮选择，双方rollout4，760answers。同一checkpoint比较不重新生成第二套answers，无691updates或全1319eval。
- 资源与复杂度：中等复杂度，不是修改几行sign即可验证；主要工作是checkpoint/LoRA恢复、同tokens feature extraction及原梯度收集和内存控制。原梯度留CPU可分批落盘/分块计算Gram，不在TPU堆全池N×P或构建稠密投影矩阵；raw-gradient输出可能改变JIT/HBM，先4prompt小测试及实际参数量内存估算，不能保证零OOM风险或精确墙钟。
- 验证命令与结果：静态读取`alignment_main.py`restore、`gradient_features.py`estimate、`verify_learnalign_feature_equivalence.sh`，`git diff --check`通过；无新审计运行。
- 已知风险/待办：final/step500仅作事后审计，不能恢复无保存的历史step75 tokens/selection状态；不能用末期小样本结论保证全历史训练轨迹等价。精确参照为当前目标/LoRA子空间梯度而非原文所有参数或KL目标，不把两者混称。

## 2026-09-17 — 新增独立冻结checkpoint梯度投影审计（不改训练实现）

- 改动范围：新增两个独立审计文件；原alignment_main、gradient_features、scoring、trainer、配置和所有训练启动脚本均未修改。按要求同步更新`develop.md`，保留此前未提交的讨论记录。
- 修改文件：新增`my_example/audit_alignment_projection.py`、`my_example/audit_alignment_projection.sh`；更新`develop.md`。
- 功能：读取source run metadata与指定/默认final actor LoRA Orbax checkpoint，恢复冻结权重；复用TFDS split、generation、binary/noise/advantage辅助函数，LearnAlign保持8-rollout全组advantage+两次4×4 completion-gradient，GradAlign通常candidate/reference各4。只计算梯度/评分，绝不调用trainer.train或optimizer update、不保存模型、不写source run。输出目录必须独立且新建；SHA256核对LoRA权重前后不变。
- 精确参照：审计独立AD函数复制现有completion gradient顺序，返回原始LoRA prompt梯度及当前TPU投影；同tokens再调用既有4-rollout feature函数校验AD提取，CPU镜像当前hash另作校验。梯度以磁盘memmap收集，分块计算精确Gram/cosine/两方法score，不在TPU堆全池梯度或构建P×4096稠密矩阵；新增去耦合sign-stream控制（默认2种），不声称其理论独立性/JL保证。
- 检查项：原/压缩cosine误差及非近零符号一致率、method score符号与Spearman、top-k overlap/Jaccard/顺序、原空间cutoff gap、selected mismatch比例、zero raw/zero feature与V>0 score0分类。默认sample PASS需提取及镜像最大相对行误差≤1e-3、权重不变、有足够非近零scores、评分和pairwise cosine符号一致率≥0.95、score Spearman≥0.95、top-k overlap≥0.95、p95 cosine绝对误差≤0.1；可调诊断阈值非定理保证。退化/未过返回2，报告仍保存；不能据小样本PASS声明全部历史selection/performance等价。
- 输出与资源：`logs/projection_audits/audit_TIMESTAMP.XXXXXX/report`含audit_report.json、prompt_audit.jsonl、scores_and_cosines.npz，外层stdout.log；默认raw临时总容量预算8GiB（含组合副本），完成报告后仅删除本审计新建的candidate/reference/combined_raw.npy，`--keep-raw`保留。异常时scratch可保留供排查，不触碰训练checkpoint。首批原梯度输出的TPU HBM风险仍需服务器smoke验证。
- 验证命令与结果：bundled Python `python -m my_example.audit_alignment_projection --self-test` PASS；CPU随机样本验证分块Gram、LearnAlign/GradAlign精确score与已有scoring一致、current/control hash与逐坐标实现一致，PASS；`py_compile`、`bash -n`、`git diff --check`通过；已有alignment scoring/config/curriculum/mismatch/equivalence共18项测试全部通过。未在本地执行TPU/checkpoint恢复和完整审计，不声称服务器检查已通过。
- 使用计划/风险：待seed42两方法结束并查看结果后先LearnAlign32/64候选smoke，再128；GradAlign先小batch再完整160候选+30参考。读取的模型为事后checkpoint而非历史warmup状态；LearnAlign子池top-k只是局部诊断。仅支持现有TFDS Gemma/LoRA路径，metadata未记录的model/LoRA/data选项沿用冻结默认，非默认运行需显式传入对应原配置。源checkpoint不存在时需指定实际actor/.../model_params路径，不支持将merged model目录冒充LoRA checkpoint。

## 2026-09-18 — 诊断32候选投影审计磁盘预算退出与模型缓存日志

- 改动范围：无代码改动；仅更新`develop.md`，按用户服务器trace核对审计预算和模型加载。
- 修改文件：仅`develop.md`；训练、审计实现和参数默认均未修改。
- 原因：32条raw LoRA梯度预计5.99GiB；当前LearnAlign原梯度文件与combined副本各占一次，峰值约11.98GiB。默认总预算8GiB为candidate原文件分配4GiB，因此5.99超过有效4GiB，报错文字未显示分配后额度易误解。发生于first chunk feature计算后、raw memmap创建前，不是TPU HBM OOM或projection fidelity失败，尚无audit_report结论。
- 无代码替代：先查服务器df；若空闲≥约14GiB，可使用candidate32+max-raw-disk-gb16（仅审计磁盘预算，不改训练/算法）；空间不足可先candidate16，预计raw约3GiB、两副本合计6GiB，默认8GiB预算可容纳，但样本代表性更弱。实际后续内存/耗时/验证是否过尚未知。
- 模型解释：model.download_model无条件打印Downloading并调用snapshot_download；服务器Fetching10在00:00完成且返回已有HF cache snapshot路径，符合缓存命中，不是重新下载整套模型的证据。审计新进程仍需加载base weights并恢复LoRA checkpoint；可在缓存完整时用HF_HUB_OFFLINE=1禁止Hub联网，缺缓存时应报错而非下载。
- 验证命令与结果：只读核对collect_gradients预算、run分配及model.download_model；查阅HF Hub下载/环境变量官方文档；`git diff --check`通过。未访问服务器df、未重新运行TPU审计。
- 已知风险/待办：默认审计总预算低于本模型32样本实测规模、错误提示欠清晰，独立审计存在可优化的raw副本开销，但本轮未获实现修复授权；不得只提高预算而不确认实际可用磁盘，不删除训练结果/checkpoints/HF缓存来盲目腾空间。

## 2026-09-18 — 确认18GiB空闲可重试32候选审计

- 改动范围：无代码改动；仅更新`develop.md`。
- 修改文件：仅`develop.md`。
- 判断：用户df显示根盘与repo同盘、Avail18G。32候选临时梯度两副本预计11.98GiB，加512MiB保留仍有余量；无需删除训练checkpoint或HF缓存。用`--max-raw-disk-gb 16`放宽脚本预算，该选项不预分配16GiB也不改变selector/training配置。
- 验证命令与结果：根据用户`df -h /`与`df -h .`及前次5.99GiB估计核算，`git diff --check`通过；未访问服务器或重跑TPU审计。
- 已知风险/待办：18G为df近似值，其他进程写盘可减少余量；正常生成报告后删除本审计raw临时文件，异常中止可能保留scratch。空间允许不等于投影检查已通过。

## 2026-09-18 — 解读seed42 LearnAlign32候选审计的双重false

- 改动范围：无代码改动；只读解析用户上传完整audit_report JSON，仅更新`develop.md`；未放宽阈值或修改训练/审计实现。
- 修改文件：仅`develop.md`。
- 来源：seed42 mismatch0.2 final checkpoint actor/691/model_params，32候选，原LoRA维度50266112，wall417.43秒。仅事后小子池审计，不是历史2764候选selector恢复。
- false原因：提取路径相对行误差0.00070024低于1e-3，LoRA权重不变；CPU hash mirror最大相对行误差0.00128403高于1e-3，导致implementation_checks false。另current pairwise cosine非近零符号一致率39/45=0.866667低于0.95（5对反号、1对变近零），即便放宽镜像阈值整体仍不通过。不能归因于Spearman未过。
- 有利结果：实际LearnAlign score Spearman0.997829、非近零score符号10/10一致、top8 overlap/Jaccard1.0、selected mismatch皆25%，但顺序不一致（前三名位置交换）。current cosine p95误差0.0138367、最大0.0444069；分数最大绝对误差0.000178091，精确cutoff gap0.000613130，有2E<gap，对本次计算出的top8身份稳定提供明确边界证据，不保证未来/历史池。
- zero解读：32中22原梯度为零且22当前feature为零，score非近零10个；9个V>0 score0全部原梯度0，无非零原梯度压缩成zero feature的记录分类。支持这些9个zero不是压缩导致，不能外推之前834条记录。零分tie可使全32 Spearman显得更高，需非零子集rank才评估有效信号内部排序。
- 对照与限制：两个去耦合sign controls同样top8一致、score符号一致，但pairwise cosine sign agreement分别0.866667/0.844444，说明本批观察到的反号并非当前耦合hash独有；不能因此证明耦合无害。451/496pair近零，汇总mean/p95可能被zero pairs稀释；需NPZ查看非零pairs的幅值及误差、有效score分布。小子池LearnAlign含self项V_i²/N且全池平均方向不同，不能把32top8稳定等同2764top688稳定。
- 验证命令与结果：bundled Python解析完整JSON（省略leaf sizes打印其余字段）、核对默认pass gates及数值边界；`git diff --check`通过。未新运行TPU或原梯度审计。
- 已知风险/待办：镜像误差可能来自float32/float64累加与归约差异，但未单独验证不能断言只是roundoff；此结果不要求立即重训，也不满足全局无误差证明。建议保留报告并区分选择稳定性证据与几何保真限制，不为获得PASS任意放宽阈值。

## 2026-09-18 — 估算128候选及GradAlign完整轮审计磁盘并建议先优化审计

- 改动范围：无代码改动；仅更新`develop.md`，根据实测原LoRA维度50266112核算float32磁盘量。
- 修改文件：仅`develop.md`。
- 容量：单prompt原梯度约0.1873GiB；当前raw文件+combined副本的峰值LearnAlign32约11.98GiB、LearnAlign128约47.94GiB；GradAlign32候选+30参考约23.22GiB、完整160候选+30参考约71.16GiB（另需空间保留）。18GiB空闲不能安全运行后三种，增max-raw预算不会增加物理容量。
- 建议：补充更大LearnAlign池及独立GradAlign审计有价值，不能把LearnAlign结论外推GradAlign；先仅优化新审计文件的存储，不删除冻结结果/HF缓存或改训练selector。去重复combined文件可减半但128单份23.97GiB、190单份35.58GiB仍超过18GiB；需要CPU参数分块Gram与按实际非零raw rows存储等保持精确参照的设计，或扩独立临时磁盘，不能以参数子采样冒充精确全LoRA内积。
- 无代码短期替代：串行重复不同sample-seed的32prompt LearnAlign审计，每次完成自动释放raw，占用不叠加；不保证样本不重叠，且多个32子池的局部top8不等于一次128子池top32（平均参考方向与self项权重不同）。GradAlign保持原30参考集时当前实现也存在显著磁盘压力，不建议为省盘无披露地缩小reference并作为正式保真结论。
- 验证命令与结果：bundled Python按N×50266112×4计算上述单份及两副本容量；`git diff --check`通过。未优化脚本或新运行TPU审计。
- 已知风险/待办：先前32中22raw rows0可支持零行跳过的存储优化，但更大池/GradAlign非零比例未知，不能据此保证峰值必低于18GiB；需预估/动态容量保护。审计修改不改变训练版本或现有结果，仍需独立正确性验证。

## 2026-09-18 — 提供两个alignment baseline的评测结果统计命令

- 改动范围：无代码改动；提供用户在服务器执行的独立统计命令，仅更新本日志。
- 修改文件：仅`develop.md`。
- 统计设计：识别learnalign/gradalign、seed0/5/13/21/42与mismatch0/0.2的results eval_accuracy meta；列出所有运行的pre/post三种accuracy、correct、total及文件路径。汇总采用跨seed样本标准差；同一方法/污染率/seed的重复有效运行不静默选最新或重复计数，暂停该组汇总并提醒人工选择。结果写入logs外时间戳目录，缺post或非完整1319评测不进入正式汇总。
- 验证命令与结果：只读检查仓库状态；`git diff --check`通过。服务器结果未在本机提供，未实际扫描或统计服务器文件。
- 已知风险/待办：统计不能解决新旧LearnAlign实现混用或证明结果可复用；用户须明确补跑seed0版本。删除/迁移训练目录前需备份results、selection、配置及日志，并保留后续投影审计要恢复的actor最终model_params checkpoint；本次不执行删除。

## 2026-09-18 — 核对alignment清理与seed42审计所需checkpoint

- 改动范围：无代码改动；只读核对alignment_main最终恢复/模型合并保存与audit_alignment_projection恢复路径，仅更新日志。
- 修改文件：仅`develop.md`。
- 结论：后续仅审计seed42时，其他已完成且已备份的seed checkpoint不是这次审计依赖；删除会失去其原LoRA重评测/投影审计/恢复能力。优先保留所有seed最终actor model_params、清理中间checkpoint；若空间仍不足，应先迁移再删除其他seed最终checkpoint。不把已导出TSV当实验全备份。
- 必须保留：待审计条件/method的seed42 selection/run_metadata.json、最终checkpoints/actor/<effective_max_steps>/model_params完整目录及results/selection/log/config。clean与mismatch属于不同模型，不能用单个seed42替代所有条件。当前审计恢复Orbax LoRA而非model合并safetensors。
- 验证命令与结果：rg/sed核对上述两个入口；`git diff --check`通过；未访问或删除服务器文件。
- 已知风险/待办：不得清理正在写入的运行或仍需恢复的checkpoint；保留路径应从各run_metadata读取effective_max_steps而非盲目假设691。先用只读du确认实际空间，未提供批量破坏性删除命令。

## 2026-09-18 — 解释alignment model合并导出与LoRA checkpoint区别

- 改动范围：无代码改动；读取用户服务器du输出并核对model.save_merged_lora与alignment_main训练后导出，仅更新日志。
- 修改文件：仅`develop.md`。
- 结论：十个mismatch0.2运行各model约1.9G，最终actor/691/model_params各69M，全部checkpoint各138M。model为合并LoRA后的完整模型safetensors导出，适合部署/独立推理；checkpoint最终model_params为LoRA参数，当前审计使用base缓存+该checkpoint而不使用model。post评测发生在model导出前，删除已完成导出不会改变已保存指标。
- 建议：对已完成、最终LoRA完整且精确base revision仍可取得的运行，可备份/清理不再需要的model导出；保留所有seed最终LoRA而非仅42，有助后续验证。十个导出合计约19G仅是du近似估算，不代表用户已删除或释放。18G+19G约37G仍低于当前128审计约48GiB峰值，需以实际df和单位为准，继续采用审计存储优化/外部临时盘。
- 验证命令与结果：读取附件du；sed核对my_example/model.py与alignment_main.py调用和执行顺序；`git diff --check`通过。未删除服务器文件、未改训练/审计代码。
- 已知风险/待办：移除完整导出后不能直接加载该导出推理，重建依赖原base版本、LoRA、配置及合并代码；HF原始模型缓存不作为重复导出清理目标，不清理正在写入的运行。

## 2026-09-18 — 提供限定alignment已完成运行model导出的批量清理命令

- 改动范围：无代码改动；按用户明确请求提供服务器清理命令，仅更新日志；未执行删除。
- 修改文件：仅`develop.md`。
- 命令范围：固定Project_8k/tunix/logs路径，锚定learnalign/gradalign、五个seed、显式mismatch0.2或0及八位日期六位时间格式，仅删除各匹配运行下model；不删除checkpoint/results/selection、HF cache、logs根目录。默认0.2，后续可切0；避免无边界通配符。
- 保护：排除符号链接，检查metadata最终actor/model_params完整目录存在及1319 post评测，扫描当前可读取/proc命令行排除正在使用运行路径的进程，列出目标与du大小，要求交互输入DELETE_MODELS后逐个复查再删除。建议优先备份完整模型或确认base revision与LoRA/配置可取得后执行。
- 验证命令与结果：`git diff --check`通过。未在本机创建/执行清理脚本、未访问服务器进程或磁盘。
- 已知风险/待办：清理为永久删除而非回收站；/proc读取可受权限限制，必须由用户确认目标运行已结束，检查目录存在不等同恢复测试通过；清理释放量以df实际为准，不保证128审计空间已足。

## 2026-09-18 — 修正清理命令交互终端r+非seekable问题

- 改动范围：无代码改动；修正对话提供的清理命令确认输入片段，仅更新日志。
- 修改文件：仅`develop.md`。
- 原因：以文本更新模式r+打开/dev/tty后切换写入与读取，可能触发非seekable错误。改为独立w句柄提示、r句柄读取，保持逐目标复查及明确DELETE_MODELS授权不变。
- 验证命令与结果：依据用户trace错误在确认读取阶段、shutil.rmtree循环之前，确认本次执行未删除任何目录；`git diff --check`通过。未在服务器执行修正命令或删除文件。
- 已知风险/待办：需用户重新运行完整命令并在出现提示时输入带下划线的DELETE_MODELS；不可在当前shell直接输入该字符串当作命令。

## 2026-09-18 — 37GB空闲后继续只读定位磁盘冗余

- 改动范围：无代码改动；核对两个审计/验证脚本临时路径并提供服务器只读磁盘清单命令，仅更新日志。
- 修改文件：仅`develop.md`。
- 检查范围：根盘空间/inodes、logs/runs及projection_audits、/tmp/learnalign_equivalence.*与/tmp一级目录、个人cache、/home与/var一级目录；用sudo lsof +L1辅助确认已删除仍占用文件。文件系统挂载边界使用du -x避免跨盘误计。
- 核对：失败projection审计可能留candidate_raw.npy/reference_raw.npy/combined_raw.npy，成功默认清理；feature等价测试使用/tmp/learnalign_equivalence.XXXXXX，需检查是否留model/checkpoint而非盲删所有tmp。两类JSON/NPZ报告保留，base model cache/最终LoRA不优先清理。
- 验证命令与结果：rg核对脚本路径和unlink逻辑；`git diff --check`通过。用户37GB仅足够部分小审计，128当前约48GiB、GradAlign完整轮约71GiB峰值，未访问服务器或执行清理。
- 已知风险/待办：收到占用清单后确定精确删除目标；本轮命令均只读，不自动删除缓存/他人目录或正在使用的临时文件。37GB与GiB单位差异、磁盘保留及其他进程写入需结合实际df评估，不能保证仅清理冗余能满足全部审计峰值。

## 2026-09-18 — 按服务器37G空闲选择Learn64与Grad32候选抽样审计

- 改动范围：无代码改动；读取磁盘附件并核对审计CLI/预算，仅更新日志。
- 修改文件：仅`develop.md`。
- 用户输出：十个mismatch0.2 model已成功删除，df37G；logs仅1.5G且本节点无projection_audits目录；/tmp2.8G主要memory_smoke2.0G，A/B残留六个各41M；pip578M，HF1.9G需保留；journal3.1G；他人home18G不在删除授权范围。现有数据没有足以安全直接清出55G的明显冗余证据，不建议勉强清理。
- 容量：Learn64两副本23.97GiB，Grad32+30 refs23.22GiB，建议各预算max-raw-disk-gb32并依次执行；Grad64+30 refs35.21GiB，37G空闲过于接近不推荐直接跑。不缩减Grad30参考问题以省空间。
- 解释：64可扩大32抽样证据但不是历史2764池等价证明；不同方法/候选子池测试范围需披露。成功默认释放raw后再启动下一项，失败先检查残留，避免叠加占用；脚本存在和self-test先核对，无审计目录不代表缺checkpoint。
- 验证命令与结果：sed/rg核对预算分配、参考生成、CLI max-raw与清理行为；`git diff --check`通过。未运行服务器TPU测试/删除文件/改动训练。
- 已知风险/待办：实际HBM/时间/审计结论未验证，磁盘空闲可能变动；Grad完整160+30约71GiB仍不适合本盘。32或64局部top-k不能当完整训练筛选一致性证明。

## 2026-09-18 — 解读Learn64与Grad32/30投影审计及零分并列影响

- 改动范围：无代码改动；解析用户两份完整JSON报告及64/62行prompt JSONL，核对审计gates与NPZ字段，仅更新日志。
- 修改文件：仅`develop.md`。
- Learn64：seed42 mismatch0.2 final691，score Spearman0.99970872、非近零score18/18符号一致、top16身份/Jaccard1.0但顺序不同，selected mismatch双方18.75%；46原梯度/feature为零，V0为25；21条V>0 score0全部原梯度0，未见非零raw被hash压零。最大score误差7.1581e-5而cutoff gap1.5897e-5，不能沿用前次32的2E<gap边界保证。false因提取误差0.00100792与CPU mirror0.00255922超过0.001，以及非近零pair cosine符号138/152=0.907895低于0.95（12反号2塌缩）。几何p95误差0.006696、max0.043136，含大量零pair；控制符号率0.92105/0.94737仍不足0.95。
- Grad32+30：score Spearman0.995412844、非近零5/5符号一致、top8身份/顺序均一致，1正27零4负，top8为1正+7零，cutoff gap0，污染率双方0%；原梯度/feature零候选27，pair cosine10/10符号一致但有效pair仅10，p95误差0受零pair稀释。false仅implementation mirror0.001139865>0.001，提取0.000684267过；不要把warning或score rank视为失败原因。
- 并列风险：全量Spearman包含大零分块，不能直接等同有效梯度内部排序。假设仅零分并列、其余非零无额外并列，可由报告反推Learn18非零rho约0.991744、Grad5非零rho约0.5；此为条件推算，需用户从现存scores_and_cosines.npz提取exact/current用现有rank_correlation确认，CPU秒级不需新TPU或raw磁盘。不把0.5条件结果写成已NPZ实测。
- prompt核对：Learn64 mixed outcomes/nonzero advantages39，selected noise14/effective6；Grad candidate32 mixed/nonzeroadv11，noise6/effective3，ref30 mixed12、noise0，符合clean reference设置。mixed但raw0不自动归因于压缩；本审计不说明原梯度零的原因。
- 验证命令与结果：Python解析全部上传JSON/JSONL、条件rank代数，sed核对NPZ字段exact/current和gates；`git diff --check`通过。未读取服务器NPZ或重跑TPU。
- 已知风险/待办：上述结果支持这两个最终checkpoint抽样的入选集合稳定，不证明历史Learn2764top688或Grad每轮160top40/其他seed/clean一致；训练顺序也可能受rank影响，不立即要求重训也不称完全复现/JL保证。实现镜像误差源未定位，控制出现类似翻号不证明耦合无害；保留报告并披露确定性梯度哈希压缩及验证范围。

## 2026-09-18 — 确认NPZ有效分数Spearman并建议扩充Grad独立候选

- 改动范围：无代码改动；依据用户CPU NPZ结果解释并核对candidate-offset行为，仅更新日志。
- 修改文件：仅`develop.md`。
- 用户确认：Learn64非近零18项rho0.9917440660474718、最大误差7.1581059e-5；Grad32非近零5项rho0.5、最大误差0.02632703。前次条件推算得到实际确认，全量rho不应用于证明Grad有效分数排序近乎不变。
- 结论：Learn支持该批有效排序/集合稳定但入选顺序仍不同；Grad该批仅一正分入选，其余七零分并列，四负分内部rank变化不改变当前top8，不证明历史筛选无影响，也不因rho0.5就断言模型结果失效。有效样本仅5，不外推总体误差或要求盲目重训。
- 下一步：优先Grad32+原30参考、candidate-offset160新候选窗口，磁盘预算32、保持原最终模型和投影维度/种子不变；默认释放raw，先df确认≥约28GiB余量，不并行启动。若仍仅少量非零，考虑现存早期checkpoint而非不断扩大终点零分池；不缩小reference或修改训练配置。
- 验证命令与结果：sed核对Grad候选[(offset+k)%len(train)]、heldout固定前refs项及rank_correlation；`git diff --check`通过。未再次运行服务器TPU审计。
- 已知风险/待办：新窗口测试为最终checkpoint局部抽样，不恢复历史160候选筛选；绝对误差0.0263不代表性能下降2.63个百分点。实验可先保留为当前哈希压缩适配实现结果，但不可宣称原文完整梯度筛选严格等价。

## 2026-09-18 — Grad offset160审计确认一次score反号及top8替换

- 改动范围：无代码改动；解析上传完整报告和62条prompt记录，核对hash controls及compare_scores，仅更新日志。
- 修改文件：仅`develop.md`。
- 实际结果：相同seed42最终691、32候选source160–191/30固定clean参考；score rho0.653211、有效score5项符号4/5一致（1反号），27raw/feature零；exact top8局部[15,30,11,0,1,2,3,4]，current[15,30,0,1,2,3,4,5]，故source171正分被压缩成负分后丢弃，source165零分补入。overlap7/8=.875、Jaccard7/9=.7778；exact正3/current正2，maxscore误差.0197514。两者selected mismatch均0，但不能因此称集合等价。
- false：不仅mirror.00110623>.001；score符号.8、rho.6532与overlap.875均未过。提取relative.000684267过、LoRA权重不变；报告不能把这些较小实现误差完全排除出敏感边界的影响。候选间pair cosine10/10符号一致仅覆盖candidate-candidate，不覆盖Grad score针对reference平均方向的cosine。
- 对照：decorrelated control0/1均rho1、score符号1、top8身份/顺序均与exact一致，maxscore误差仍.0170195/.0274195；control0保持同bucket仅sign使用不同哈希stream，支持当前耦合sign设计是值得修正的因素，但小样本不能证明去耦合总体总是更优或历史性能影响幅度。不得宣称标准JL保证。
- 机制：固定bucket合并产生碰撞交叉项，可翻转靠近0的reference cosine；27零分块使一个positive→negative跳过整个零分块，放大全量rank相关下降；精确cutoff gap0。需要读现有NPZ给出source171 exact/current/controls具体值，无新TPU，报告最大误差不一定属于该点，不能捏造符号前后数值。
- prompt核对：candidate mixed/nonzeroadv12，hash污染7/effective2；reference mixed12、污染0；丢source171与补source165均未污染。变号非由于此次clean/mismatch链路切换，不能反推算法未筛净污染。
- 验证命令与结果：Python解析全部JSON和JSONL，sed核对control0同bucket变sign；`git diff --check`通过。未修改训练/审计或运行新TPU测试。
- 已知风险/待办：已出现当前hash改变局部选择的反例，不能再声称投影不影响筛选；不意味着所有已训练结果无效，但与完整梯度原算法不等价。短期保留明确披露适配实现的结果，若修复selector后改变选择必须按新版本重训受影响Grad实验，不可混用新旧seeds；不要通过放宽门限隐藏实质分歧。

## 2026-09-18 — 确认Grad source171弱正alignment压缩反号数值

- 改动范围：无代码改动；解释用户NPZ非零五项输出，仅更新日志。
- 修改文件：仅`develop.md`。
- 数值：source171 exact0.009322910/current-0.004088310/control0 0.007437718/control1 0.036742404；current误差-0.013411220。原始为弱正cosine，不应称强有益更新，反号却超过诊断score eps1e-8而非仅机器零；source175 exact.119391338/current.099639923，179 -.109934618/-.117973532，190 .040342538/.044781300，191 -.039682606/-.056665275，其他四项不反号。
- 机制与解释：Grad为top-k并非额外正分阈值；本批27零分使171从正分进入负分后丢弃，165零分补位，1/8选择变化是局部实测而非总体12.5%误选率。control0同bucket去耦合sign保持171正号且误差-.001885192；control1虽正号却过估.027419494，符号正确不代表数值保真。已提供反例足以否定投影完全不改变选择，无需为此反复扩终点样本。
- 结论：不能据此量化终性能/旧结果是否相对原文偏高低；冻结结果可作为明确披露的压缩适配基线，不宣称严格复现或全训练无影响。修复投影必须作为新selector版本验证并重训需要对比的新结果，不默认复用旧Grad seed0，也不能自动证明Learn历史筛选无影响。
- 验证命令与结果：核算用户给定五项分数与反号误差、对照误差；`git diff --check`通过。未修改训练/审计实现、未运行新测试。
- 已知风险/待办：现有implementation mirror误差仍待定位；单点弱正并不代表真实有益/有害性能，不能把保留率或cosine大小当因果证据。

## 2026-09-18 — 待用户批准的论文对齐selector修复范围

- 改动范围：无代码改动；用户明确要求先报告修复计划再批准；只读核对两篇本地PDF相关完整公式页、gradient_features/scoring/curriculum/alignment_main与GRPO loss，仅更新日志。
- 修改文件：仅`develop.md`。
- 原文核对：LearnAlign Eq7包含KL coefficient与逐response token平均，Eq8 V_i V_j projected cosine含j=i rowmean；当前feature score_config强制beta0。GradAlign 4.3/Algorithm1为1/k sum A grad logpi(response)、validation先raw mean后cos、每轮重采样，不要求当前feature hash；4.5实验selector不含KL。当前GRPO默认sequence-mean-token-mean与Grad sequence logprob sum不同，是算法梯度定义差异而非仅参数差异。
- 推荐批准范围：新独立selector objectives拆Learn(包含冻结beta对应reference logps KL与token mean)/Grad(无KL sequence token sum)；Grad在LoRA tree空间分块精确reference平均/candidate点积与范数，TPU只返回标量scores，不存全池raw/CPU大矩阵；Learn按原文random projection实施固定seed分块Rademacher正负一矩阵1/sqrt(D)，避免密集P×D整体分配，保留D4096与当前4rollout backwards。论文未唯一规定该随机矩阵分布，仍披露本实现；不把两stream单bucket CountSketch写作原论文唯一实现或JL保证。
- 其他必要范围：排查mixed outcomes但raw0的有效completion mask/每completion梯度/mean cancellation，不人工给zero加epsilon或剔除；记录projection/selector/objective version、seed、可训练空间、KL与归一化及非零统计；对应审计与新tests支持方法特定目标/新旧对照，不靠放宽阈值变PASS。保护原eval_accuracy schema和frozen基线框架。
- 不改变：现有真实GRPO dense update及mismatch链路、模型/LoRA冻结配置、4×4/LR/KL/691/eval1319，q4/selection interval10/validation30与selector rollouts；Learn一次warmup后静态subset、Grad固定参考身份每轮fresh responses，评分rowmean/cosine和top-k不改。不自动更换validation问题、加正分阈值或nearzero死区。
- 预计文件：新增独立selector objectives/projection/exact alignment模块；仅接入alignment_baselines/gradient_features.py、curriculum.py、alignment_main.py，新增tests并更新audit脚本/version和develop。不得修改robust_trainer、RLTrainingConfig、原冻结CLI或DTV/vanilla实现。
- 验证命令与结果：读取PDF技能并用bundled pypdf完整核对Learn页5–6、Grad页3–6；rg/sed核对实际default normalization/KL/ref接口，`git diff --check`通过；未修改实现/生成新代码/运行服务器实验。
- 已知风险/待办：Grad tree精确cos数学消除hash误差但浮点仍有误差，额外reference raw treefloat32约0.187GiB不代表总HBM，需先长序列smoke验证；Learn dense block random projection可能增加计算/编译开销，先profile，性能不可接受需另请批准fallback，不承诺固定速度或old seeds复用。两method目标/投影改变后旧结果应作为旧版本保存，正式新版本需重训，不改其他冻结methods；审批尚未收到。

## 2026-09-18 — 澄清投影与OOM历史及beta0对零梯度的条件影响

- 改动范围：无代码改动；按用户要求继续分析，不将正负号修复要求视为本轮实现授权，仅更新日志。
- 修改文件：仅`develop.md`。
- 参数约束：真实训练4×4/LR1e-6/KL.08/691、selector G/q/30reference/interval10/4096与既定seed/noise均以冻结实验为准，不改为论文参数或擅自增大D；Learn是否补原文selector KL为目标定义修复，必须用户另批准，不静默实施。Grad selector beta0符合原文主算法，不因真实trainer beta.08就统一加KL。上一轮建议精确Grad属于待批准范围，仍保持HBM分块并需实测。
- 历史证据：175779f在a8ac7f0 HBM修复之前已包含当前同hash bucket/sign实现；Python抽取project_gradient_tree比较175779f与HEAD函数完全一致。a8ac7f0及后续修复为Learn backwards分块/调度，不是新加投影；其返出feature压缩可节省全池存储，但不能说为seed5 OOM才加入。相关逻辑设计问题应承担，不归咎用户参数。
- Learn影响：共享project_gradient_tree意味着耦合哈希同样改变Learn projected cosine/score；64批非零rho.991744、top16一致仅局部有利证据，不保证2764全池或历史其他seed。fix为每个原坐标sign与bucket去耦合且固定seed，不对最终score取abs/翻号；sign只由bucket决定的设计应修复，两stream伪随机哈希是最小工程修复但不是论文全部投影实现保真证明。
- 零梯度分析：g_loss=g_PG+beta*g_KL；beta0仅去掉第二项，不能使所有非零A的PG梯度自动为0。A=(1,-1)、两response Jacobian相同h时prompt mean( h-h)/2=0，若KL梯度非零beta>0可使总梯度非零；若PG本就非零beta0不导致零，若KL本也零加beta亦无效。beta0系数与测得KL数值0不是同概念。现有raw0记录无法区分相消、空mask、可训练空间/数值问题，需要逐completionnorm/mean和KLgrad对照，不人工添加KL以消除zero现象。
- 原文核对：使用PDF阅读技能，完整读Learn第5页Eq7与Grad第5页4.3–4.5，确认Learn公式KL项/Grad实验不加KL。
- 验证命令与结果：git log/show/diff、Python投影函数文本等同性true、sed核对hardcoded beta0/ref logps None；`git diff --check`通过。未修改selector或重新运行TPU。
- 已知风险/待办：分块dense random projection的速度/HBM尚未验证，不作为用户已确认默认改动；当前继续讨论，修复正负号、方法特定objective/精确Grad与Learn补KL的最终范围需用户批准。

## 2026-09-18 — KL配置传递与待决修复项影响清单

- 改动范围：无代码改动；按用户要求确认参数来源并提供分级修复及实验影响清单，仅更新日志。
- 修改文件：仅`develop.md`。
- 配置证据：build_grpo_config已将cfg.grpo.beta传入GRPOConfig，alignment estimator接收该config；问题在_feature_function后续beta=0覆盖，而非缺少原参数传递。Learn若恢复KL应读取输入config.beta并生成reference logps，不另写死.08或更换CLI；Grad按主算法独立不含KL目标，真实training仍用同一配置beta。
- 分级：必须修sign与bucket耦合（两method选择可能变）及不准确JL/version记录；若论文公式对齐则Learn补配置KL和Grad selector response logprob token求和（均改变评分目标）；Grad取消压缩/精确tree cosine与Learn正规block随机矩阵是可独立决策的实现路径，不把两者等同sign最小修复；mixed-adv raw0先诊断，不先加KL/epsilon/dropzero；审计CPU mirror归约误差先核对匹配同版本/同objective与零分块统计，不任意放宽门限。
- 实验影响：算法/目标/投影改动都可能改变subset与训练顺序，固定训练参数不保证旧结果复用，正式新版本需独立训练；仅追加metadata或无副作用diagnostics不使旧指标自动失效。任何项对最终accuracy上升/下降无实测保证，不捏造幅度。
- 不修/不变：冻结真实trainer、4×4/LR/beta/691/eval、q/selectorrollouts/interval/ref问题身份与既定mismatch保持；LoRA梯度空间为公平冻结训练框架的明确工程适配，不改为全模型训练。KL原文出处已在前轮核对，本轮只读代码配置链。
- 验证命令与结果：rg/sed核对train.build_grpo_config与alignment estimator/config，`git diff --check`通过。未实现任何修复或修改CLI、运行测试。
- 已知风险/待办：等待用户按编号批准范围，不能把分析建议视为已授权修改；dense投影/精确树计算具体速度HBM需benchmark，不能承诺资源开销。

## 2026-09-18 — 提供已核对十个mismatch运行model目录清理命令

- 改动范围：无代码改动；按用户明确清理授权提供服务器执行命令，仅更新日志，未执行删除。
- 修改文件：仅`develop.md`。
- 范围：附件中已列出十个learnalign/gradalign mismatch0.2运行的精确model子目录，不包含clean、其他运行、HF缓存、checkpoint/results/selection。命令固定repo根路径与完整运行名，预检查最终actor/691/model_params存在、model非符号链接，并要求输入DELETE_MODELS确认后执行；检查正在运行的alignment_main进程则中止。
- 验证命令与结果：目标运行名来自服务器du附件，全部最终LoRA此前显示存在；`git diff --check`通过。未在本机或服务器执行清理，未确认服务器此刻运行状态。
- 已知风险/待办：删除合并导出为不可直接撤销操作，重建需原始base版本+LoRA+配置；预计释放约19G不是实测清理结果，执行前自行确认进程状态、备份需求，执行后df确认。clean需要单独核对目标，不以通配符扩大范围。

## 2026-09-18 — selector beta0历史及诊断6/7资源边界

- 改动范围：无代码改动；继续分析，未修改训练、selector、审计实现，仅更新日志。
- 修改文件：仅`develop.md`。
- 历史证据：初始175779f版本已经在共享_feature_function覆盖beta=0并构造ref_per_token_logps=None，早于seed5 HBM修复。可以确认共享selector采用纯策略梯度目标并省去reference logps计算；不能从历史代码断言未记录的设计动机。此目标符合Grad主算法，但Learn原文KL项未被实现，属于需要明确披露/另行批准修复的目标差异，真实trainer仍读冻结beta配置。
- 诊断6计划：独立只读冻结actor、不做optimizer update；先CPU从exact_gram对角线及prompt records定位mixed-adv/raw0，再对8–16个问题单次fresh rollout保存tokens/mask/reward/advantage，逐completion norm、prompt平均norm及相消比；Learn单独比较PG与配置beta对应KL梯度，不给Grad强加KL。旧审计未保存tokens，不能声称重新rollout恢复历史逐response原因。
- 诊断7计划：先CPU重算现有NPZ的全量/非零分数符号、排序、top-k/ties和版本信息；必要时仅小批TPU同tokens/同参数比较production与相同float32归约顺序mirror。匹配归约只能解释数值镜像门限，不能消除已观测的Grad筛选符号反转。
- 资源管理：维持当前Learn全8回答计算advantage、backward分为两个4回答子批，每批最多4prompt×4回答，不再启用legacy32 backward或保留整个候选池raw梯度/密集P×D投影。串行同步并及时释放临时引用，不与正式训练争用同worker；KL reference前向额外显存与新编译峰值需实测，16completion边界不是HBM必过保证。按实际device/编译内存报告预留10–20%容量余量，仅为工程预算目标。
- 耗时：CPU小NPZ诊断通常很轻；TPU需要新编译/rollout及额外梯度计算，预计分钟至几十分钟规模但未经实测，不承诺准确墙钟或生产训练减速。单次诊断不代表给全部691步追加开销。
- 验证命令与结果：git show核对最初beta/ref配置，sed/rg核对现有projection与4rollout分块配置；未运行TPU或改变任何算法。
- 已知风险/待办：需用户批准后再新增独立诊断文件；现有审计零梯度只证明LoRA空间目标下为零，不自动证明mask/抵消原因。修复目标或投影可能改变正式筛选与结果，不能仅凭小样本测试宣布全部旧seed等价。

## 2026-09-18 — 收敛待批准修复清单，移除诊断6/7

- 改动范围：无代码改动；用户要求仅列修复项，不再开展advantage零梯度或审计镜像一致性诊断，仅更新日志。
- 修改文件：仅`develop.md`。
- 待批准范围：方法特定selector objective（Learn读取传入beta并计算reference logps；Grad保持无KL且按response token sum）；修复压缩bucket/sign耦合；明确Grad保留独立符号压缩为最小适配，或取消压缩使用原始LoRA树cosine为更贴近原文的替代路线。Learn继续投影时独立符号hash是最小修复，不声称等同原文随机矩阵；分块随机矩阵为另行决策且需资源评估的替代路线。
- 资源约束：保留Learn8rollout优势全组计算、两次4rollout反向及当前4prompt边界，新增KL前向/精确树评分不保留全池raw梯度、不分配全尺寸P×D矩阵；HBM安全不能仅凭分块结构承诺，修复后小规模长序列测试仍必要，不属于已取消的额外诊断6/7。
- 记录与测试：更新method-specific目标/projection/version metadata与不准确JL描述，保留eval与selection结构；仅相应单元测试和最小TPU smoke/HBM验证，不新增大规模审计文件或扩大审计数据。当前q/rollouts/interval/参考问题身份、真实trainer冻结参数、mismatch链路和其他methods均不变。
- 验证命令与结果：rg核对gradient_features、scoring、curriculum、alignment_main相关函数；git diff --check通过。未实现任何修复，未新增诊断脚本或运行训练。
- 已知风险/待办：目标或投影修复可能改变入选集合与顺序，修复前后结果需版本隔离；待用户批准具体实施路线。

## 2026-09-18 — 实施六项selector v2最小修复与独立TPU/HBM预检

- 改动范围：用户批准实施六项最小修复。仅alignment baselines新增/修改目标、投影、资源调度、metadata及测试；未实施原始Grad完整树cosine或Learn密集随机矩阵替代路线，未开展advantage零梯度/CPU镜像额外诊断。
- 修改文件：`my_example/alignment_baselines/selector_objectives.py`（新增）、`projection_hash.py`（新增）、`gradient_features.py`、`curriculum.py`、`my_example/alignment_main.py`、`my_example/audit_alignment_projection.py`（历史v1审计版本保护）、`my_example/test_alignment_selector_hbm.py`（新增）、`my_example/test_alignment_selector_v2.sh`（新增）、`tests/my_example/alignment_selector_objectives_test.py`（新增）、`ALIGNMENT_SELECTOR_V2_HANDOFF.md`（新增）、`develop.md`。
- 目标修复：Learn采用配置beta的逐response masked-token-mean(-A logpi + beta*k3 KL)，负梯度系数与原文Eq7 A+beta(ref/pi-1)一致，reference logps stop-gradient；Grad采用无KL的-A sum logpi response surrogate，不再复用token-mean GRPO selector。候选与reference统一负ascent(loss)梯度，因此双边cosine方向符号不变。真实GRPO update仍走原dense reward/配置KL/clip。
- 投影修复：bucket hash坐标/leaf seed不变，符号使用leaf seed+0xD1B54A35的另一mix流，不再由bucket奇偶确定；保持固定experiment seed和4096维、逐leaf segment_sum，没有全尺寸P×D或全池raw梯度分配。描述为deterministic signed feature hash，不声称独立hash/JL保证；Grad compressed cosine仍是原始LoRA cosine近似。
- HBM调度：Learn全8rollout先计算binary reward/noise/advantage，再按4rollout反向形成percompletion gradients、prompt mean、投影及子批平均，默认一次最多16completion；每reference微批至多4completion且每次block_until_ready，完成后才运行actor AD，避免异步前向重叠。生产numrollout>4路径亦强制bounded schedule；禁用legacy32 equivalence dispatch，nonfinite features直接报错而非静默top-k。
- 记录：run_metadata selector_definition与curriculum summary记录alignment_selector_v2、signed_feature_hash_v2、方法beta/token reduction/objective、负梯度方向与LoRA空间，原eval_accuracy pre/post schema及逐response记录保留。历史审计实现属于v1，当前版本运行时明确拒绝不匹配，而非生成错误新旧比较；原git revision仍可用于历史审计。
- 保持冻结：原config.py、train.py、RLTrainingConfig、robust_trainer及其他vanilla/DTV/DTV-Loo和formal启动脚本未改；训练4×4/LR1e-6/config beta/691/eval1319、selector q4/4096/8或4rollout、Learn300warmup计预算、Grad30固定reference与interval10、mismatch链路均不变。
- 预检：新sh串行运行29项unit tests、双method×clean/noisy小数据10update smoke（仅测试减少data/warmup/eval）、验证meta/selection及pre/post各五项eval字段，再用seed5/noisy独立进程跑双method满长度HBM。HBM进程保留两步disposable真实update的train executable/optimizer状态，先实际rollout建立generation cache，再synthetic full configured prompt256/completion768、非零advantage、clean reference及2prompt尾批；不改旧cp、不导出大model、不存raw梯度。报告passed、compiler estimates（若可用）、device stats及headroom_verified；有完整peak/limit计数时默认要求10%余量，没有计数不声称测得余量。
- 原文验证：PDF技能核对Learn页5–6 Eq7/8与Grad页3–6 onpolicy response PG/mean raw reference/cosine/no-KL；冻结LoRA空间及hash投影仍作为明确工程适配披露，不宣称无取舍严格复现。
- 本地验证命令与结果：bundled Python `-m unittest discover -s tests/my_example -p 'alignment_*test.py'`：29项，27通过、2实际JAX项因本机缺JAX/Flax跳过；`-m py_compile`所有本次Python文件通过；`bash -n`新测试sh及原两个baseline sh通过；`git diff --check`通过。未在本机执行TPU、端到端训练或HBM测试；未提交或推送，提供用户执行命令。
- 已知风险/待办：补KL新增reference计算与编译峰值、真实v2耗时需服务器实测；two-update stress不等于完整75warmup/later allocator轨迹，也不保证691步绝无OOM。计数不可用时仅证明此次执行通过，不能声称10%测量margin。四smoke合并model约8GB需磁盘预算。目标/投影均可能改变selected subset，应重新跑两个methods全部5seed，不与v1混为新算法结果。等待服务器unit/4smoke/2HBM全部通过后再启动正式矩阵。

## 2026-09-18 — 接收服务器v2预检通过，提供备份后清理及重跑顺序

- 改动范围：无代码改动；用户报告ALL TESTS PASSED，要求清理已远端备份的旧结果及测试产物、按5/0/13/21/42重跑clean与20% mismatch双methods，仅更新日志。
- 修改文件：仅`develop.md`。
- 证据：读取附件68603108-e8e0-4a75-a9e6-c8af00df60ea完整Learn HBM JSON：passed=true，headroom_verified=true，selector v2/bucket-sign v2，seed5/noise.2，Learn beta.08/token mean，LoRA64，prompt256/completion768，8rollout/16completion backward。编译16completion program estimate33.86098GiB、尾批20.9208GiB；device buffer peak统计约4–5GiB不能当作涵盖全部XLA临时空间的完整峰值，不能把report约95% buffer headroom表述为真实整体余量。Grad通过来自用户终端PASS与ALL TESTS PASSED，未获取完整Grad JSON。
- 清理范围：服务器命令仅筛选learnalign/gradalign+已指定5seed+noise0/.2+完整日期运行目录，读metadata明确跳过v2、无metadata/无法解码/链接/未知目录；唯一测试目录selector_v2_test.vQ6OAS先保留两个HBM JSON到validation_records后允许删除。固定repo/logs边界、在运行的同用户train/suite/test进程则停止、预览目标并要求/dev/tty确认已可读远端备份，才逐个删除。未实际删除任何本机或服务器文件；不触及HF cache、其他算法、整个logs、launch/套件状态或projection_audits。
- 重跑：现有suite按参数顺序支持5 0 13 21 42且每seed Learn后Grad，无需改脚本或冻结参数。优先在两个不同节点分别noise.2/0，各10runs，勿同一worker并发。每磁盘单套model约19–20GB另cp/log，建议30GB起余量；同盘累计两套20runs需约50GB或分批已备份后清理，不能按单套30GB预算。
- 验证命令与结果：sed核对附件与suite参数循环逻辑、git status确认当前clean；git diff --check通过。未启动训练、连接服务器/核查远端备份，启动建议基于用户预检PASS。
- 已知风险/待办：远端备份可读性/完整性由用户执行前确认；v2 full691仍需观察Learn75边界。两节点需同一git revision/环境，各自确认可用磁盘；v1结果不与v2混作同一版本。

## 2026-09-18 — 核对原文筛选比例与最佳测试点

- 改动范围：无代码改动；用户要求正式重跑前依据原文确定两方法保留率，仅更新日志，未改变默认q或启动训练。
- 修改文件：仅`develop.md`，保留已有未提交日志。
- 原文证据：PDF阅读技能完整提取LearnAlign PDF第16页附录G/Table11，GSM8K/Qwen2.5-1.5B-Instruct测试规模100–6000及FULL7473；最高报告accuracy78.7对应top4000，即保留53.526%、过滤46.474%，top2000为78.3、FULL为77.0。top-p=.95是生成采样参数，不是保留率。此前两方法统一25%不能描述为LearnAlign原文最佳设置。
- Grad证据：PDF第15页附录A/Table5数学、噪声、MMLU等q4保留25%，Countdown q20保留5%；第10页消融为cosine/inner-product、validation规模等，未报告保留率搜索证明q4最优，应称原文使用设置。
- 本地验证：pypdf提取上述页及Grad第8–10页；读取alignment_baselines/config.py与curriculum.py，当前共同integer q4，Learn top-count向下对齐batch4。若后续选q2，2764池保留1380约49.93%，只是原文53.5%的邻近工程适配，不是严格同比例；此轮未实现或推荐将全套公共q2同时传给Grad。
- 已知风险/待办：原文模型/候选池/噪声不同，53.5%不能保证本实验最优；用户若要求精确保留率或两方法独立默认值，需要下一轮明确实施，冻结真实update与评测参数不需改变。本次原文数值核查不涉及TPU/HBM新测试。

## 2026-09-18 — 确认方法独立比例及Grad候选池语义

- 改动范围：无代码改动；用户选择Learn保留50%(q2)、Grad保留25%(q4)，本轮解释当前实现，未更改配置或启动命令。
- 修改文件：仅`develop.md`。
- 验证命令与结果：读取curriculum.py的Grad __iter__，正常selection interval10×train batch4=40入选，candidate40×q4=160，每次按source_cursor从完整训练池循环取下一段160，筛选40支撑随后10updates；并非每轮全2764取25%。末轮691 budget剩1update，16候选选4。Learn q2对应2764//2再向下对齐batch4=1380，约49.93%。git diff --check通过。
- 已知风险/待办：当前生产默认仍共用q4，用户选择尚未落地；后续需方法独立路由q2/q4，不能套件统一覆盖q2。候选轮次与training update需区分，25%是当轮candidate pool保留率而非全训练集保留率。

## 2026-09-18 — 解释Grad完整训练池候选覆盖

- 改动范围：无代码改动；澄清每10updates轮换160候选与全训练池覆盖，仅更新日志。
- 修改文件：仅`develop.md`。
- 验证依据与结果：基于已核对curriculum.py的source_cursor逐段取样及模len回绕逻辑；2764问题池每正常轮160候选，18轮足以覆盖全池，第18轮跨末尾回绕。691updates×4训练prompts×q4=11056候选访问，恰为2764×4；末轮候选16选4。覆盖仅指被评估，top-k未保证每个prompt曾进入真实训练。
- 已知风险/待办：重复问题的评分随模型及新rollout变化，某些问题可多次入选、其他问题可能始终未入选；这不是每轮随机从全池抽样。训练代码与参数未改。

## 2026-09-18 — 解耦Learn/Grad筛选q及训练套件启动

- 改动范围：仅独立alignment baselines参数路由与脚本，Learn默认q2、Grad默认q4；未更改原训练config/CLI、robust_trainer、目标函数、梯度/HBM调度、mismatch、4×4真实update、LR/KL、691预算及pre/post评测。
- 修改文件：`my_example/alignment_baselines/config.py`、`my_example/run_alignment_baseline.sh`、`my_example/run_alignment_baseline_suite.sh`、`my_example/test_alignment_selector_v2.sh`、`tests/my_example/alignment_config_test.py`、`ALIGNMENT_SELECTOR_V2_HANDOFF.md`、`develop.md`。保留已有未提交develop.md日志。
- 实现：Python解析独立--learnalign-selection-ratio/--gradalign-selection-ratio为当前method有效selection_ratio；dataclass直接构造也按method默认，metadata原字段自动记录有效q。单方法保留旧--selection-ratio显式覆盖兼容旧验证命令。suite独立q flags须在--之前，每seed按methods顺序派发，拒绝公共/放错位置的q extras以防双method被一起覆盖；--dry-run只打印含seed/noise/q命令，不建立run目录/不训练。兼容macOS Bash3空EXTRA_ARGS与set-u。
- 测试：新增8项默认/独立覆盖/legacy/无效q/套件seed顺序和路由/共享q拒绝/透传测试；smoke新增metadata及summary有效q断言。bundled Python unittest discover alignment_*test.py：37项，35通过，2实际JAX因本机缺JAX跳过；bash -n三个修改sh通过；clean五seed dry-run打印10条正确Learnq2/Gradq4命令；git diff --check通过。
- 已知风险/待办：未在本机运行TPU或新端到端smoke，q不改变反向静态batch/rollout shapes，之前HBM调度测试仍相关但不是全训练OOM保证。Learn真实子集变化688→1380（49.93%），不能混用旧q4 Learn结果；Grad q4不变。用户按显式git文件清单提交推送，服务器pull后host tests/dry-run再nohup分节点clean/noisy矩阵，不运行并发同worker。

## 2026-09-18 — 诊断直接unit命令触发多worker TPU初始化等待

- 改动范围：无代码改动；用户在另一v5p16 node直接执行unit discover，无单worker TPU env，出现初始化超过60秒warning及E，仅更新日志。
- 修改文件：仅`develop.md`。
- 验证依据与结果：rg/sed确认alignment_selector_objectives_test.py最后两项import JAX并调用jax.devices("cpu")，虽在CPU上做数学验证，backend枚举仍可触发TPU默认初始化；完整test_alignment_selector_v2.sh已导出四个单worker bounds/visible/task变量，上一轮单独host unit示例遗漏了防初始化env。建议Ctrl-C停止当前前台测试，然后仅本次进程env JAX_PLATFORMS=cpu执行unit，不export永久CPU变量；训练/HBM继续四个单worker TPU变量。E仅表示至少一项测试error，未取得完整traceback，不能断言永久deadlock。
- 已知风险/待办：未连接服务器或kill进程，待用户提供CPU-only unit最终summary；CPU-only不是HBM验证，也不改变后续TPU训练默认设备。

## 2026-09-18 — 根据进程附件定位卡住的单元测试

- 改动范围：无代码改动；读取用户进程清单提供精确停止目标，仅更新日志。
- 修改文件：仅`develop.md`。
- 证据与结果：附件e4df7cea进程列表位于a9c72b46-w-0，唯一可见测试PID2121240、父2117963、pts/1，命令python -m unittest discover -s tests/my_example -p alignment_*test.py。其余大部分为VSCode/SSH/systemd/dbus及gcsfuse挂载，不应清除；列表未见alignment_main或suite在运行，grep匹配自身不是套件进程。
- 建议：新terminal同节点先hostname及ps PID确认命令未变化，再TERM精确测试PID，仍存活时复核后KILL；不要pkill全部python/jason/node或重启服务器。结束后新测试仅本进程JAX_PLATFORMS=cpu。
- 已知风险/待办：PID清单是历史快照，执行前必须确认避免PID复用；前一条测试输出来自b69a87ca，当前附件是a9c72b46，两节点不要混用PID。未实际连接服务器或停止任何进程。

## 2026-09-18 — 解释CPU数学单元测试与TPU验证边界

- 改动范围：无代码改动；回应CPU-only测试为何不会改变训练、初始化等待原因及TPU替代命令，仅更新日志。
- 修改文件：仅`develop.md`。
- 证据与结果：已核对实际JAX两个unit项使用jax.default_device(jax.devices("cpu")[0])，原设计就是CPU数学验证；JAX_PLATFORMS=cpu仅限制本次进程backend初始化避免多worker TPU探测，不是从TPU训练退到CPU。其他unit使用NumPy/mock/subprocess dry-run；它们不能验证TPU编译、分片、HBM或真实rollout。完整v2脚本另有TPU smoke/HBM且已设置单worker四环境变量。
- 原因边界：缺少单worker bounds的v5p16双worker运行结合超过60秒warning与持续等待，强烈指向默认拓扑初始化/等待peer；没有完整E traceback不能排除其他初始化错误，也不把症状描述为已证实OOM或selector故障。可先停旧进程，用四变量运行小TPU枚举/运算确认单worker1process4localdevices，再进行完整TPU测试。
- 已知风险/待办：本进程CPU env不应永久export到训练；单worker参数应按曾成功配置使用；unit默认CPU上下文，即便TPUbackend可用其两项仍非TPU数学验证。未启动任何测试或修改测试代码。

## 2026-09-18 — 接收服务器37项CPU单元测试通过

- 改动范围：无代码改动；用户报告a9c72b46-w-0执行env JAX_PLATFORMS=cpu unittest discover全部37项OK、1.601s，无skip，仅记录验证结果。
- 修改文件：仅`develop.md`。
- 验证命令与结果：用户服务器`env JAX_PLATFORMS=cpu python -m unittest discover -s tests/my_example -p 'alignment_*test.py'`：37项全部通过，包含实际JAX CPU数学检查；本地git diff --check通过。
- 下一步与风险：suite --dry-run核对5/0/13/21/42共10条Learnq2/Gradq4路由，然后按已有TPU单worker nohup分节点启动noise.2/0；CPU-only env只作用此前一次命令，不影响训练。先前TPU HBM PASS与当前unit PASS不是完整691步绝无OOM保证，仍观察Learn warmup75后的selection阶段。未替用户启动或提交推送。

## 2026-09-18 — 接收q解耦dry-run正确并提供正式nohup启动

- 改动范围：无代码改动；用户贴出服务器37项unit OK及10条dry-run命令，确认路由并说明旧TPU初始化等待，仅更新日志。
- 修改文件：仅`develop.md`。
- 验证结果：用户输出5/0/13/21/42每seed先Learnq2后Gradq4，seed与rank-noise seed一致且所有fraction=.2，路径均a9服务器Project_8k repo，符合预期。dry-run不初始化TPU、不代表实际训练通过；之前HBM PASS仍为有限stress证据。
- 启动建议：检查旧unittest/alignment_main/suite进程停止、df磁盘预算，nohup显式四个已成功单worker TPU变量；清除持久JAX_PLATFORMS及JAX_PLATFORM_NAME避免人为CPU强制，以及旧AB/report result目录env；保留既定训练参数。保存PID/日志并tail观察启动。clean另节点用noise0，不同worker并发。本轮未实际启动或杀进程。
- 已知风险/待办：此前警告强烈指向缺bounds而等待另一worker，E完整traceback缺失不声称确定唯一原因；不承诺691步全程无OOM，尤其观察Learn75筛选阶段。此条仅日志无需为了启动再次修改训练代码。

## 2026-09-20 — 澄清GradAlign validation set来源与成功率

- 改动范围：无代码改动；核对GradAlign原文第4–10页和当前GSM8K实现，仅更新日志。
- 修改文件：仅`develop.md`。
- 原文结论：GradAlign假设一个小型、可信且能代表目标任务的独立validation set Pv；原文不同实验使用目标域validation split、AMC22、Countdown-only或SuperGPQA/TheoremQA组合，不规定按当前model成功率筛选validation prompts。每轮保持validation问题身份，重新rollout并重算平均validation gradient；成功率只通过binary reward/advantage影响梯度贡献，不用于选择validation身份。
- 当前实现：原始GSM8K train split先按seed(42+experiment seed)确定性shuffle，前90%即2764条作为training_examples，尾10%即308条作为heldout_examples；Grad取heldout前30条作固定validation identities。因此是同源GSM8K训练split的随机化、互斥heldout proxy，不是从2764个实际training candidates内再抽30条，也没有按pass rate/成功率筛选。validation selector reward保持clean；每10updates对相同30条重新生成answers/计算gradient。
- 验证命令与结果：读取data.py、seeding.py、alignment_main.py、curriculum.py对应路径；PDF技能提取GradAlign论文第4–10及15页完整相关段落/算法/实验设置。git diff --check通过。
- 已知风险/待办：当前heldout-GSM8K设计满足同任务独立probe但弱于原文某些明确目标域validation构造，论文中应表述为deterministically shuffled held-out GSM8K subset，而非curated high-success set或training candidates的一部分。没有完整策略保证30条都产生非零梯度；全对/全错组可能在某轮贡献近零。

## 2026-09-21 — 分析当前LearnAlign优于GradAlign的合理性与复现边界

- 改动范围：无代码改动；用户报告当前JAX/Gemma五seed趋势中LearnAlign优于GradAlign，核对两篇原文方法/实验条件并评估原因，仅更新日志。
- 修改文件：仅`develop.md`。
- 方法结论：LearnAlign不是仅凭成功率筛选，而是V=p(1-p)乘以训练池内pairwise gradient cosine后取row mean；V提供显式中等难度/非零学习潜力门控。GradAlign把candidate gradient与clean heldout validation平均梯度做cosine，没有独立V，但GRPO组内advantage使全对/全错组隐式产生零或近零梯度。Grad论文的优势依赖validation probe代表目标方向、梯度估计稳定以及其noise/domain-shift/low-utility设置，不是普适支配定理。
- 当前适配差异：Gemma/JAX本身不构成算法劣势证据，主要变化是Gemma-3-1B-IT/LoRA及当前奖励；Grad当前candidate/validation均4rollouts、30 validation、4096 signed-hash LoRA梯度、20% within-group rank reversal、q4局部动态筛选，而原文典型Grad估计16rollouts、noise设置64、validation可至200、真实训练128rollouts、50% Bernoulli reward decoupling、Qwen math/base模型。Learn当前估计8rollouts更接近其GSM8K原文8，q2近似原文最佳报告53.5%。在binary p=.5时4rollouts至少混合一次的概率为1-2*(.5^4)=.875，8rollouts为.9921875；Grad validation方向更容易受零组/采样噪声影响。
- 公平性边界：当前两个方法真实updates/4x4/LR/KL/eval一致，但selector信息预算、q和原文适配程度不同；Learn全局静态top50%，Grad每轮局部top25%。结果可以作为按各原文推荐/邻近设置的baseline比较，不能单独归因CUDA vs JAX或宣称Grad算法普遍较弱。Grad论文表格只证明其报告场景中优于其Align复现。
- 建议诊断：在不先改算法的前提下，以5seed post-train mean±std及paired difference为主；结合Grad每轮validation_success_rate、candidate score分布/零分比例、mismatch selected/effective fraction、不同轮selected overlap，判断是target gradient稀疏/噪声还是确实选择无效。若要做机制归因，最小额外消融是Grad validation/candidate estimation rollouts，不应把框架差异作为首要解释。
- 验证：PDF技能提取LearnAlign第4–6/16页与GradAlign第4–10/15页完整相关方法、实验、消融及参数内容；结合已核对的当前代码配置分析；git diff --check通过。未读取用户尚未提供的五seed具体数值，因而不判断统计显著性。

## 2026-09-21 — 澄清真实训练与selector rollout及当前混合折中

- 改动范围：无代码改动；回应Learn8/Grad4是否违反冻结4-rollout配置，仅核对当前实现并评估公平性。
- 修改文件：仅`develop.md`。
- 结论：冻结的真实GRPO update对两个方法始终是每prompt4 completions；LearnAlign estimation_rollouts=8、Grad candidate=4/validation=4仅属于额外selector数据生成，不改变真实update batch。Learn8遵循其GSM8K原文估计设置，Grad4则是算力/时长适配而非原文最忠实值；当前组合不能描述为selector预算完全对称。
- 资源量：Learn静态筛选一次约2764×8=22112 selector rollouts。Grad 691updates/interval10共70轮，候选访问11056×4=44224，加30×4×70=8400 validation rollouts，共约52624，当前已约Learn的2.38倍；若Grad candidate/validation均16约210496，是Learn的9.52倍且远超冻结真实训练成本比例。原文真实训练每problem128rollouts使selector开销相对可控，当前真实update仅4导致照搬16/64比例失衡。
- 方法忠实度：Grad原文明确kr<kv；当前4/4没有体现该关系。较小且更合理的折中是保持真实train4与candidate4、仅将validation4→8，提高目标方向稳定性且selector rollout总量约61024（比当前增加8400、约16%）；Learn保持8。若追求严格计算预算对称可两者selector都4，但会使Learn偏离原文且仍无法解决Grad动态重复筛选的总成本差。
- 验证：rg/sed确认config与curriculum实际8/4/4、每轮重新计算validation/candidates；git diff --check通过。未改参数、未启动训练。若采用Grad validation8需代码/启动参数变更并重跑全部Grad seeds，不能与4-rollout结果混合。
- 已知风险/待办：以上建议是复现忠实度与成本折中，不是已验证最优超参；用户需决定继续使用当前资源约束版，还是在最终矩阵前调整validation rollouts。论文必须披露selector rollout设置。

## 2026-09-21 — 截止期约束下冻结Grad 4/4并撤回重跑建议

- 改动范围：无代码改动；用户明确剩余时间不允许重跑GradAlign，承认此前未在冻结配置时充分前置说明4/4相对原文的取舍，冻结当前结果，仅更新日志。
- 修改文件：仅`develop.md`。
- 决策：不把Grad validation rollouts改为8，不重跑已完成/运行中的Grad seeds，不改任何训练脚本或参数。当前candidate4/validation4是资源约束适配，算法仍执行固定heldout identities、每10updates重新rollout/重算target gradient、candidate cosine top25%；不是伪GradAlign，但不能表述为原论文16/64-rollout严格复现。
- 公平性说明：所有真实GRPO updates均4 rollouts。Learn selector8为原文且静态一次；Grad selector4/4虽单轮较少但动态约70轮，总selector rollouts约52624，仍为Learn22112的2.38倍。可称compute-constrained adaptation，不应声称selector per-prompt budget相同。Grad理论只要求多rollout方向估计，4导致方差提高而非公式改变。
- 时长澄清：validation4→8只新增约8400 selector rollouts，为当前selector生成量约16%，未必把总墙钟12h变18h；TPU编译/同步与生成长度会非线性，未经实测不能给准确墙钟。无论估值，截止期与5seed矩阵优先，事后因结果较弱调参并重跑也会引入选择偏差。
- 论文披露建议：写明candidate/validation各4、30 heldout GSM8K、interval10、q4、4096维LoRA signed-hash，以及Learn8/q2；把比较限定为matched frozen training budget下的adapted baselines。Grad未胜Learn可报告为当前同分布、低rollout regime结果，不做CUDA/JAX因果结论。
- 验证：本轮仅决策/表述，无测试或训练；git diff --check通过。

## 2026-09-21 — 估算Grad validation rollout 4→8墙钟

- 改动范围：无代码改动；按用户实测Learn约6h、当前Grad约12h和已核对selector调用量做资源估算，仅更新日志。
- 修改文件：仅`develop.md`。
- 计算：当前Grad selector约candidate44224+validation8400=52624 rollouts；validation翻倍仅新增8400，总计61024，selector生成量倍率1.1596。真实691updates、candidate筛选、pre/post eval、保存均不变，因此总墙钟倍率应低于纯selector上限1.16附近，而动态同步/生成长度使线性估计有误差。
- 估计：以当前12h/seed为基准，中心约13.5–14h，实用区间13–15h；18h意味着总墙钟+50%，除非出现新编译、异常长生成、重试或资源争用，否则不由validation rollout翻倍本身支持。5seed串行约67.5–70h中心，保守65–75h，相比当前约60h多约7.5–15h。
- 风险：Learn6h不能直接线性外推Grad，因为Grad动态70轮、同步/反向/validation重复而Learn静态一次；估算不是实测。当前bounded4-rollout子批调度若validation8仍分两批4，理论峰值shape不增但持久时间增长；任何改动仍需重跑Grad并不得混用4/4结果。本轮不建议因估算自动改参数。

## 2026-09-21 — 评估双worker并行与Grad rollout参数解耦

- 改动范围：无代码改动；用户询问两个v5p16节点的空闲worker1利用、Grad train/candidate/validation rollout参数及解耦复杂度，仅核对实现与估算。
- 修改文件：仅`develop.md`。
- 参数结论：三者已独立：真实GRPO `--num-generations 4`；Grad candidate `--gradalign-candidate-rollouts 4`；Grad validation `--gradalign-validation-rollouts 4`。validation改8无需代码，只在单method Grad suite的`--`后透传flag；若希望suite顶层专用flag仅是小型UX修改（约脚本/测试十余行），算法不需要解耦。
- worker结论：v5p16两个worker各有本地4chips，可在worker1用单进程bounds/visible0..3/task0独立训练，不与worker0组成JAX多进程。两个空闲worker1将5个Grad seeds按3+2分配，按13–15h/seed墙钟约39–45h中心约42h；若四个worker最终都可用，可2+1+1+1，最长约26–30h。每个worker磁盘、venv、HF cache、repo/log通常独立，不能假定worker0设置自动出现。
- 同步建议边界：代码优先worker1独立git clone/pull同commit；venv用相同freeze/requirements重建而非直接复制整个venv（绝对路径/本地二进制风险）；安全传递.env/HF token并chmod600，不在命令输出暴露；核对TFDS data/model cache/磁盘，CPU unit及单worker JAX 1process/4devices smoke后启动。输出留在各worker本地需分别收集，或明确使用无目录冲突的共享盘。
- 启动语义：Grad-only示意为suite `--methods gradalign ... -- --gradalign-validation-rollouts 8`；extra会被alignment parser消费，不影响冻结GRPO parser。若双methods一起跑该flag虽Learn不使用但metadata会含配置，建议Grad-only避免歧义。本轮不提供实际SSH hostname命令，因为节点名/zone/worker互通方式尚未核实，也不改代码或训练。
- 验证：读取config.py、run_alignment_baseline.sh与suite参数透传，确认现有独立flags；git diff --check通过。未登录TPU、未测试worker1网络/环境或启动任务。

## 2026-09-21 — 设计ziao1 worker0到worker1的无logs同步流程

- 改动范围：无代码改动；依据用户提供的gcloud TPU VM SSH命令、同绝对路径及目标OS Login用户差异，给出安全同步步骤，仅更新日志。
- 修改文件：仅`develop.md`。
- 方案：worker0从`/home/jason_chia925_gmail_com/Project_8k`打包整个`tunix`，仅排除`tunix/logs`及可再生Python缓存；保留.git、.venv_jax081、data、my_example/.env及代码。用`gcloud alpha compute tpus tpu-vm scp --worker=1`传到目标/tmp，校验sha256，再由目标当前`sa_109...`用户用tar `--no-same-owner`解包到同一绝对父目录并创建空logs。
- 所有权结论：路径名`/home/jason_chia925_gmail_com`不要求登录用户名相同；worker1该目录当前由sa用户拥有，因此解包后自然由sa拥有且可训练。不要chown到worker0用户名，目标可能不存在该OS账号。相同绝对venv路径提高可移植性，但仍需`pip check`/CPU unit；若系统Python或wheel ABI不同则重建venv而非修权限。
- 安全边界：目标`tunix`已存在时预检应停止，不能自动覆盖/删除；临时archive使用唯一tag、mode600、校验后仅删除两个明确/tmp文件。`.env`含HF token，传输后chmod600且禁止输出内容；HF cache位于repo外不会随包复制，首次运行可能重新下载模型。各worker本地logs/磁盘独立，后续分别收集。
- 验证：仅本地git diff --check通过；未执行gcloud、打包、复制、解压或远程命令，节点磁盘和目标是否已有Project_8k需用户预检。

## 2026-09-21 — 接收ziao1 worker1同步及TPU环境验证通过

- 改动范围：无代码改动；用户报告worker1目录/venv/unit/TPU检查结果，判断是否需重建环境，仅更新日志。
- 修改文件：仅`develop.md`。
- 结果：worker1以sa_109...登录，已存在同绝对路径`/home/jason_chia925_gmail_com/Project_8k/tunix/.venv_jax081`并能source；37项unit全部OK(1.638s)；单进程TPU检查process_count1/index0/device_count4/local4且coords完整。因此复制venv在当前相同绝对路径和系统镜像上可运行，无需重建。
- 下一步验证：在worker1检查`command -v python`/sys.executable/sys.prefix确实指向该venv，`python -m pip check`必须明确No broken requirements，记录Python/JAX/JAXLIB版本；检查`my_example/.env`存在、非空、mode600且HF_TOKEN键非空但绝不输出token；检查data和磁盘。可与worker0分别对排序后的pip freeze做SHA256对比，hash相同则依赖一致。
- 边界：`.venv_jax081`是Python环境，`my_example/.env`是秘密环境变量文件，两者不同。HF缓存位于实际sa用户HOME而非repo/venv，首次模型加载仍可能下载；38GB当前可用需按每run约2GB模型导出/其他日志管理。Ubuntu restart required与本次验证无关，不应在运行任务时重启。
- 验证：依据用户终端输出；本地git diff --check通过。未登录worker1、未查看pip check被截掉的具体输出、未启动训练。

## 2026-09-21 — 确认ziao1 worker1 venv与.env完整

- 改动范围：无代码改动；接收worker1最终环境检查输出并判定可用，仅更新日志。
- 修改文件：仅`develop.md`。
- 验证结果：worker1解释器/sys.prefix均指向同绝对路径`.venv_jax081`，Python3.11.13、JAX/JAXLIB0.8.1，pip check为No broken requirements。pip freeze排序SHA256为`dc512238fe4a8a4c9b64ae6d35c335b8875b2c45c6f91cb8c17be67d0ab9a44f`且用户确认与worker0相同。`my_example/.env`存在非空、HF_TOKEN键非空、owner/group为当前sa用户、mode600；未暴露token。
- 结论：venv与secret配置正常，无需重建、chown或再次同步；结合此前37unit OK和1process/4devices TPU检查，worker1可进入模型缓存/数据检查及smoke或正式训练阶段。
- 已知风险/待办：依赖hash一致不包含repo commit、数据文件和HF cache；正式启动前仍核对git HEAD、data、磁盘及无重复进程。首次模型下载属正常，不能把环境通过等同于完整训练绝无OOM。
- 验证：本轮依据用户终端输出；本地git diff --check通过，未远程执行命令或启动任务。

## 2026-09-21 — 诊断ziao2 worker1的gcloud SSH停滞

- 改动范围：无代码改动；用户从ziao2 worker0执行gcloud alpha TPU VM ssh worker1停在Attempting to connect，提供分层只读诊断，仅更新日志。
- 修改文件：仅`develop.md`。
- 初步定位：gcloud已解析TPU及worker编号，停滞发生在SSH网络连接/握手/认证阶段，与GradAlign、venv和TPU JAX初始化无关。潜在原因依次为默认外部路径不通而内部IP可达、worker1/sshd或guest agent未响应、OS Login/SSH key传播或host-key问题、节点health异常/高负载。
- 安全流程：Ctrl-C停止卡住gcloud；describe查看state/health/networkEndpoints，dry-run查看底层ssh；优先同VPC`--internal-ip --command=hostname`并加ConnectTimeout15/ConnectionAttempts1；失败用`-- -vvv`收集最后握手阶段。可取worker1内部IP只读测试TCP22。不要直接pkill所有ssh/gcloud，不要重启/stop/delete整个ziao2，因为worker0可能有clean训练。
- 判断：TCP22 timeout/refused指向worker1网络/sshd，Permission denied/publickey指向OS Login/key，host identification changed指向known_hosts，命令成功则改用internal-ip完成同步。`--force-key-file-overwrite`只在日志明确本地key损坏时用，不作为第一步。
- 验证：查阅Google Cloud官方TPU VM SSH命令文档确认`--worker`、`--internal-ip`、`--dry-run`、`--ssh-flag`及`-- SSH_ARGS`语法；本地git diff --check通过。未连接云端或更改节点状态。

## 2026-09-21 — 定位ziao2 worker1公网TCP22超时

- 改动范围：无代码改动；根据用户describe/dry-run/SSH输出进一步定位连接问题，仅更新日志。
- 修改文件：仅`develop.md`。
- 证据：TPU state READY，两个endpoints内部IP为10.128.0.27/10.128.0.26，worker1公网IP34.58.2.45；dry-run明确底层ssh目标为`jason...@34.58.2.45`。实际从ziao2 worker0连接该公网IP port22多次Connection timed out，说明失败在TCP建立前，尚未进入host key、OS Login或publickey认证。
- 下一步：在ziao2 worker0运行相同gcloud命令加`--internal-ip --dry-run`确认worker1内部IP映射，再用internal-ip+command+15秒超时连接。同VPC内优先内部路径；成功后所有ssh/scp均带internal-ip。若内部也timeout，取dry-run IP做TCP22探测；从Mac可尝试IAP作为独立路径诊断。
- 判断边界：外部timeout最可能为external SSH ingress/firewall/routing，不代表worker1系统或TPU故障；state READY也不保证sshd健康。internal TCP open而认证失败才进入key/OS Login处理。不要使用force-key、删除known_hosts或重启整个TPU解决当前TCP timeout，更不能影响正在训练的worker0。
- 验证：仅分析用户终端输出，本地git diff --check通过；未远程执行、未修改云资源。

## 2026-09-21 — ziao1 worker1无git条件下启动Grad五seed方案

- 改动范围：无代码改动；用户确认worker1无git命令、可用磁盘36GB并准备启动GradAlign，仅提供启动/监控命令并记录假设。
- 修改文件：仅`develop.md`。
- 环境结论：git CLI缺失不影响已同步工作树运行；前序archive SHA、venv依赖hash、37unit、pip check、1process/4TPU和.env均已通过。不能在worker1用git HEAD再核查，但无需为训练安装git。36GB通常足够Grad-only 5runs约10GB模型导出加checkpoint/log/cache，仍需监控磁盘。
- 启动假设：根据历史节点分配，ziao1运行mismatch0.2；采用用户刚讨论的新Grad设置candidate4、validation8、q4，seeds顺序5/0/13/21/42，真实GRPO rollouts仍4。suite仅运行gradalign，避免Learn重复；若节点实际应跑clean需在启动前将noise改0，不能运行后混淆。
- 操作边界：启动前pgrep确认无alignment任务，unset CPU强制和旧AB/result env，nohup显式单worker四变量，保存PID/日志。未替用户远程执行或启动；运行后必须从首行确认method/seed/mismatch并在selection metadata确认candidate4/validation8。
- 已知风险/待办：单worker串行5seed预计约65–75h；若第二空闲worker准备好，3+2拆分可降至约39–45h，但不要重复seed。36GB不是硬保证，模型cache及每run导出需df监控，完成并备份后可按既定流程清理model。
- 验证：本地git diff --check通过；未运行TPU训练。
- 验证：仅算术与现有代码路径推断，git diff --check通过；未运行TPU benchmark。

## 2026-09-21 — ziao2 worker1内网与IAP SSH均超时的归因

- 改动范围：无代码改动；根据worker0内网SSH与Mac IAP SSH的新输出进一步定位worker1不可达问题，仅更新日志。
- 修改文件：仅`develop.md`。
- 证据：`--internal-ip --dry-run`将worker1正确映射为`10.128.0.26`且使用sa账号；worker0到该地址TCP22持续timeout。Mac经IAP已完成key传播并建立代理流程，但在`SSH banner exchange`阶段timeout，说明仍未从目标worker1的sshd收到协议banner。公网、同VPC内网、IAP三条路径均失败，已基本排除本地SSH key、用户名、known_hosts和单一公网路由问题。
- 初步判断：优先级为worker1 VM/OS或sshd无响应，其次为针对worker1的防火墙/网络策略阻断TCP22，再次为worker1系统严重负载或启动不完整。IAP需放行`35.235.240.0/20 -> tcp:22`，但该项无法单独解释worker0内网TCP22也超时；因此不能只创建IAP规则后就认定修复。
- 后续只读诊断：从worker0分别探测worker1的22与8470端口，并用worker0自身作对照；查看项目网络、防火墙与TPU worker日志。若8470可达而22不可达，更像sshd/SSH ingress；两者都不可达更像worker1或其网络接口异常。避免在worker0训练期间stop/start或reset整台v5p-16。
- 恢复边界：若只读诊断确认worker1不可用，安全选项是暂用其他空闲worker；只有确认worker0无任务且结果已备份后，才考虑对整个TPU资源stop/start/reset，因为相关操作可能同时中断两个workers。
- 验证：查阅Google Cloud官方IAP TCP forwarding、TPU资源管理与TPU VM排障文档；本地`git diff --check`通过。未远程执行、未更改防火墙或节点状态。

## 2026-09-21 — 确认ziao2 worker1整体网络端点不可达

- 改动范围：无代码改动；根据用户完成的最小只读端口与worker0健康检查作最终归因，仅更新日志。
- 修改文件：仅`develop.md`。
- 证据：从同一TPU节点的worker0探测worker1内部IP`10.128.0.26`，TCP22与TCP8470均timeout/closed；worker0自身sshd正常监听IPv4/IPv6端口22，主机已运行23天，当前仍承载训练。worker1过去可用同一条gcloud命令直接登录，因而静态SSH命令、用户名或长期缺失的通用防火墙规则不是首要解释。
- 判断：worker1更可能是VM/网络接口/底层host失联或严重卡死；TPU控制面`READY`可能是节点级/滞后状态，不能证明每个worker OS与endpoint健康。两端口同时不可达也不符合单纯sshd故障。
- 操作边界：已完成探测为只读且每端口最多5秒，不改变训练、TPU状态或网络配置；停止继续从worker0诊断。worker0训练完成并备份前，禁止对ziao2执行stop/start/reset/delete，因为这些资源级操作可能同时终止两个workers。当前使用其他健康worker承载新增实验，待worker0完成后再维护ziao2。
- 额外风险：worker0根分区仅余11GB（89%使用），与worker1失联无直接因果，但当前训练需要只读监控剩余空间，避免生成模型/checkpoint耗尽磁盘；监控不得清理活跃run。
- 验证：仅依据用户终端输出；本地`git diff --check`通过，未远程执行或修改云资源。

## 2026-09-21 — 排除worker1 TCP22“被其他进程占用”为主要原因

- 改动范围：无代码改动；解释TCP连接现象与端口占用的区别，仅更新日志。
- 修改文件：仅`develop.md`。
- 判断：若其他进程已占用并监听22端口，TCP连接通常能够建立，随后返回非SSH内容、立即断开或SSH banner异常；若sshd因端口冲突未能监听且网络/主机正常，客户端通常很快收到Connection refused。当前公网、内网和IAP均表现为timeout/banner timeout，且内部8470也timeout，更符合数据包被丢弃、worker1网络/VM无响应或防火墙DROP，而不是端口被占用。
- 边界：无法登录worker1时不能直接运行`ss -ltnp`确认监听者，但现有三路径及双端口证据已足以把端口冲突降为极低概率；不建议为此触碰正在训练的worker0或重启整个节点。
- 验证：本地`git diff --check`通过；未远程执行命令或修改云资源。

## 2026-09-21 — 估算GSM8K DTV-Loo单seed运行时长

- 改动范围：无代码改动；读取用户提供的`group_loo_policy` seed0完整stdout与run目录时间戳截图，区分训练循环和完整墙钟，仅更新日志。
- 修改文件：仅`develop.md`。
- 日志证据：seed0的691-step Actor Training由tqdm记录为`4:34:22`；pre-train 1319样本评测为`12:19`，post-train评测为`14:28`，三项合计最低`5:01:09`，尚未包含模型初始化/JIT、数据准备、模型合并保存和结果导出。
- 时间戳估计：在连续suite假设下，seed5 LOO到下一baseline为5:39:30，seed21为5:34:22，seed13为5:22:18，三次均值约5:32:03。因此当前配置下DTV-Loo完整单seed可按约5.5小时、排期保守按6小时估算。
- 边界：seed0目录起点20:37:08到下一run 07:29:17为10:52:09，但与日志最低时长相差近6小时，显然可能包含队列/人工空闲，不能作为纯运行时间。精确完整墙钟需用run根目录`exit_code`或最终结果文件mtime减目录名中的启动时间。
- 验证：本地`git diff --check`通过；未运行训练或修改实验代码。

## 2026-09-21 — 评估ziao2 worker1的替代登录与启动路径

- 改动范围：无代码改动；核对Cloud TPU官方管理/SSH能力并评估在不影响worker0训练前提下的恢复方式，仅更新日志。
- 修改文件：仅`develop.md`。
- 结论：worker1的公网SSH、同VPC内网SSH、IAP SSH以及内部22/8470均不可达后，浏览器SSH、SCP、ProxyJump/worker0中转和`--command`都不会形成新的独立执行通道；它们最终仍依赖worker1 VM的TCP22。除非worker1上事先部署了可用的调度agent/cron（当前没有证据），无法远程启动训练。
- 官方能力边界：`gcloud compute tpus tpu-vm`对连接支持`--worker`，但生命周期命令仅提供node级start/stop，没有官方单worker restart。串行控制台日志可用于诊断，但不是启动训练的替代交互通道。
- 安全方案：worker0训练期间保持ziao2不变，改用另一健康worker或新建独立TPU资源；worker0完成并备份后，再对整个ziao2执行stop/start并复测worker1。若无法等待，可向Google Cloud Support请求后端修复，但不承诺不影响node。
- 验证：查阅Google Cloud官方TPU VM命令索引、SSH、架构、监控与排障文档；本地`git diff --check`通过。未修改云资源或启动任务。

## 2026-09-21 — 解释ziao2单worker失联而worker0继续训练

- 改动范围：无代码改动；说明v5p-16多host架构、列出局部故障原因和无侵入控制面核查方法，仅更新日志。
- 修改文件：仅`develop.md`。
- 架构判断：v5p-16由两个TPU hosts组成，每个worker是一台独立Linux VM并连接4颗TPU芯片；两者分别拥有guest OS、boot disk、NIC、sshd和用户进程。当前训练以单process/4devices约束在worker0，不需要worker1参与collective，因此worker1 VM或网络局部故障不会自动终止worker0。
- 原因排序：worker1 guest OS/kernel/network stack或底层host卡死最可能；其次为worker1 NIC/路由状态异常或控制面endpoint陈旧；再其次为worker1磁盘/系统资源故障造成整机失去响应。单纯SSH key、用户名、22端口占用或仅sshd故障与22和8470三路径同时timeout不符；统一VPC firewall变更也因worker0仍可达且过去worker1可登录而概率较低，但不能在没有审计日志时绝对排除。
- 安全诊断：可从Mac读取`get-guest-attributes`并按worker_id 0/1对照，或在Cloud Monitoring/Logs Explorer以`resource.type=tpu_worker`、node_id和worker_id筛选CPU、内存、网络及runtime_monitor最后上报时间。这些为控制面只读查询，不访问worker0训练进程。若worker1指标在某时刻整体停止而worker0连续，强烈支持局部VM/host失联。
- 验证：查阅Google Cloud官方TPU VM架构、guest attributes命令和TPU Worker监控文档；本地`git diff --check`通过。未远程执行或改变云资源。

## 2026-09-21 — 排除ziao2因容量不足仅启动半个v5p-16

- 改动范围：无代码改动；分析用户提供的worker0/1 guest attributes和控制面endpoint，判断是否属于半分配，仅更新日志。
- 修改文件：仅`develop.md`。
- 关键证据：控制面为v5p-16返回两个networkEndpoints；worker0与worker1均有独立hostname、三类SSH host keys、guest-agent `sshable`和lifecycle属性。`sshable`值分别为1787970763与1787970751，换算为2026-08-29 02:32:43/02:32:31 UTC，仅差12秒，并与worker0在2026-09-21显示约23天uptime相吻合，证明该轮启动时两个worker均完整启动并由guest agent上报可SSH。
- 结论：不是central1容量不足导致只分配worker0。多host slice作为完整拓扑配置；若启动时不足以满足v5p-16，正常表现应是等待资源、provisioning/failed或整个slice无法可用，而不是READY同时留下完整worker1 endpoint/host keys/sshable记录。当前属于成功启动后的worker1局部失联或控制面/底层host异常。
- 容量的间接可能：区域缺少空闲备件可能影响Google后台对故障host的迁移/替换速度，但现有证据不能证明这一点；它与“最初只启动一个worker”是两个不同命题。
- 限制：guest attribute `sshable`更像启动/配置事件而非持续心跳；两个instance-state均包含localhost:3201 health-agent timeout，且worker0当前可正常训练，因此该字段不能单独判定worker1故障原因。应以TPU Worker监控中两个worker最后上报时间作进一步对照。
- 验证：查阅Google Cloud多host slice、queued resources与TPU资源文档；本地`git diff --check`通过。未更改云资源或运行训练。

## 2026-09-21 — 纳入ziao2 worker1历史磁盘满与AIME停训线索

- 改动范围：无代码改动；结合用户补充的AIME/GSM8K使用时间线重新评估worker1失联原因，仅更新日志。
- 修改文件：仅`develop.md`。
- 时间线：worker1此前长期运行GRPO AIME extension；曾因根盘占满停止一次，但用户清理后恢复正常且AIME停训时仍可登录。约一周半前转向GSM8K后未再登录worker1，直至当前发现公网/内网/IAP及22/8470均不可达。因此故障发生窗口只能确定在最后一次成功登录至当前之间，并非上次v5p-16启动时缺少容量。
- 磁盘判断：历史磁盘满可能造成服务写入失败、journal/agent异常、残留大文件或间接诱发系统不稳定，值得作为线索；但若只是当前磁盘100%而kernel/network仍健康，TCP22通常仍能建立并返回SSH banner，随后才可能在认证/建session时失败。当前连8470也timeout，说明单纯“磁盘又满了”不足以解释，更像磁盘/负载问题进一步引发guest OS、kernel、NIC或底层host无响应。
- 其他可能：AIME残留进程持续运行并耗尽host RAM/CPU、kernel OOM/hang、日志再次增长填盘、底层维护/硬件故障或worker1网络状态异常。普通TPU HBM OOM只终止XLA/JAX任务，通常不会使SSH与8470同时消失。
- 无侵入核查：从Mac按worker_id比较Cloud Logging/Monitoring最后上报时间与CPU、memory、network。如果worker1在某一时刻全部停止，定位失联时点；若停止前memory/CPU异常或日志出现disk/OOM，可确定原因。查询控制面日志不触碰worker0训练。
- 验证：本地`git diff --check`通过；未远程执行或修改资源。

## 2026-09-21 — 定位ziao2 worker1监控中断时间

- 改动范围：无代码改动；读取用户从Cloud Logging导出的worker0/1 runtime_monitor记录并确定故障窗口，仅更新日志。
- 修改文件：仅`develop.md`。
- 时间证据：worker0在2026-09-21 06:14 UTC仍约每32.55秒持续上报；worker1最后一条为2026-09-17 18:40:36.611523088 UTC，即北京时间2026-09-18 02:40:36，此前同样约每32.55秒稳定上报，随后完全停止。
- 资源证据：worker1停止前约16分钟可用host memory稳定在428.2–428.3GiB，没有逐步下降或临界耗尽，故host RAM OOM不受当前数据支持。新增GSM8K baseline在9月13日已经开始而worker1继续监控至9月17日，说明该实验启动本身没有立即使worker1失联。
- 判断：监控周期从正常稳定状态突然中断，加之当前SSH/IAP/22/8470不可达，更像worker1 VM/kernel/NIC/底层host突然失联，或runtime monitor与整机服务一并停止。它不能单独证明键控/SSH密钥丢失；密钥问题不会令runtime_monitor停止或8470不可达。历史磁盘问题仍可能间接诱发系统故障，但需故障时间窗内的error/serial日志支持。
- 后续只读核查：从Mac读取2026-09-17 18:30–19:30 UTC的worker1全部日志（不仅runtime_monitor）以及同时间Cloud TPU审计日志，搜索OOM、disk、filesystem、kernel、maintenance、reset、stop/update事件。不会触碰worker0训练。
- 验证：本地`git diff --check`通过；未远程执行或修改云资源。

## 2026-09-21 — 尝试读取ziao2 worker1故障窗口JSON

- 改动范围：无代码改动；尝试读取用户提及的故障窗口日志，仅更新日志。
- 修改文件：仅`develop.md`。
- 结果：用户给出的本机路径`/Users/jason/Desktop/ziao2_worker1_failure_window.json`在当前执行环境不存在，附件目录中也未发现同名文件，因而本轮无法检查日志内容。
- 待办：请将JSON实际附加到任务，或复制到当前workspace可访问路径后重新提供；收到后检查最后正常心跳、severity、logName以及disk/OOM/kernel/network/maintenance事件。
- 验证：本地`git diff --check`通过；未修改实验代码或云资源。

## 2026-09-21 — 成功读取并分析worker1故障窗口JSON

- 改动范围：无代码改动；用户确认后再次检查Desktop路径，文件已出现并完成内容分析，仅更新日志。
- 修改文件：仅`develop.md`。
- 文件情况：`/Users/jason/Desktop/ziao2_worker1_failure_window.json`为40KB，共38条记录；首次检查时文件尚不存在，二次检查时已可读取，并非权限错误。
- 内容：全部为`runtime_monitor`的INFO级`memoryanalyzer`事件，覆盖2026-09-17 18:20:32至18:40:36 UTC；每约32.55秒一条。可用host memory最小428.2145、最大428.3329、均值428.2682GiB，首尾增加0.0362GiB，无内存耗尽趋势。最后一条evententry在18:40:34、Cloud Logging接收于18:40:37，随后至导出窗口结束无任何记录。
- 结论：文件确认监控在稳定状态下突然中断，但没有包含warning/error、kernel、disk、network或maintenance事件，无法单独确定根因。它排除明显host-memory逐步耗尽，但不排除磁盘、kernel/NIC/host突然故障。需另查审计日志和非runtime_monitor日志。
- 验证：使用`jq`检查记录数、首尾完整JSON、payload字段及内存统计；本地`git diff --check`通过。未更改云资源或训练。

## 2026-09-21 — 停止追查ziao2 worker1并保留worker0执行GradAlign

- 改动范围：无代码改动；用户反馈非runtime与audit日志查询未成功并决定停止诊断，仅更新日志。
- 修改文件：仅`develop.md`。
- 决策：现有公网/内网/IAP、22/8470和监控中断证据下，worker1无法通过用户态命令恢复；大概率需要node级stop/start或Google后端处理。节点级重启会中断worker0，且可能触发区域容量重新分配风险，因此截止期前不为恢复worker1重启ziao2。
- 执行安排：保持worker0当前训练不动；训练结束、结果验证和备份后，继续在健康worker0运行GradAlign的validation rollouts=8实验。保持candidate rollouts=4、真实training rollouts=4、GradAlign q=4及其他冻结参数不变，避免把“rollouts=8”误扩展到其他阶段。
- 启动前风险：worker0此前仅余11GB，正式下一轮前必须确认当前任务退出、备份必要结果并安全释放已完成run的模型/检查点空间；否则新run可能因磁盘不足失败。不要删除活跃run。
- 验证：本地`git diff --check`通过；未停止/重启TPU、未启动新训练。

## 2026-09-22 — 复核GradAlign的候选与验证rollout设定

- 改动范围：无代码改动；逐页复核GradAlign正文第4.3/5.2节、附录A表5及附录F，仅更新日志。
- 修改文件：仅`develop.md`。
- 原文证据：第4.3节把`k_r < k_v`写成因训练候选池远大于验证集而可减少候选rollout的设计动机；但第5.2节和附录F明确给出标准配置`k_r = k_v = 16`，并另列真实RL更新rollout数`n_t = 128`。因此论文没有要求验证rollout必须高于候选或真实训练rollout。
- 更正：此前建议在当前适配中采用candidate=4、validation=8，是基于第4.3节动机作出的工程折中，并非论文规定或论文标准超参数；也不应把候选估计的`k_r`称为真实training rollout。
- 当前建议：若目标是冻结GSM8K训练预算并保持GradAlign两类估计对称，使用`k_r = k_v = 4`更直接且无需因论文重跑4/8；若追求原文超参数则应两者同时为16，但计算代价显著且真实更新仍是独立参数。任何4-rollout设置都应在论文中披露为框架适配。
- 验证：渲染并目视检查PDF第5、7、15、20页；本地`git diff --check`通过。未修改实验代码或启动训练。

## 2026-09-22 — 分析GSM8K中GradAlign弱于LearnAlign的原因

- 改动范围：无代码改动；对照两篇论文与当前selector实现分析结果差异，仅更新日志。
- 修改文件：仅`develop.md`。
- 主要混杂因素：当前LearnAlign selector使用8 rollouts而GradAlign候选/验证均为4；论文原配置分别为LearnAlign 8以及GradAlign `k_r=k_v=16`。真实GRPO update均为4不等于selector估计预算相同，GradAlign的cosine需要同时估计候选和validation两侧方向，对低rollout更敏感。
- validation实现：当前每seed从打乱后的3072个GSM8K训练样本取约2764个训练prompt，剩余held-out部分的前30个作为固定validation prompt；每10步重新生成rollouts并重算方向，但prompt身份不重选。它是干净同域参考集，却没有按难度或有效梯度分层。
- 稀疏梯度机制：二元GRPO在一个prompt的rollouts全对或全错时组内advantage为零。有效非零信号概率为`1-p^k-(1-p)^k`；例如`p=0.1`时，k=4/8/16分别约0.344/0.570/0.815。因此GradAlign的4-rollout validation/candidate方向可能明显更稀疏、更高方差，而LearnAlign的8-rollout learnability与全训练池聚合更稳。
- 任务差异：GradAlign原文优势集中在外部validation能提供额外目标信息的噪声、分布失衡和低效用数据场景；当前GSM8K训练与validation同域且较均质，LearnAlign的`p(1-p)`中等难度偏好本身就与其原文GSM8K优势匹配。20% deterministic rank reversal也不同于GradAlign论文的50% Bernoulli随机奖励污染。
- 结果解释边界：修复签名哈希前的GradAlign结果受已量化的排序/符号误差影响，不能用于判断方法优劣；修复后若仍较差，应结合selection JSONL检查validation/candidate混合结果比例、cosine分数塌缩、跨轮稳定性、污染入选率及clean/mismatch差异，再区分估计噪声、过强25%保留和目标不匹配。
- 验证：检查当前`alignment_main.py`、`curriculum.py`、`config.py`、`scoring.py`及两篇PDF相关章节；本地`git diff --check`通过。未修改实验代码或运行训练。

## 2026-09-22 — 解释GradAlign validation rollout 8在单seed低于4

- 改动范围：无代码改动；复核GradAlign附录E的梯度噪声实验、当前采样实现和五seed统计含义，仅更新日志。
- 修改文件：仅`develop.md`。
- 论文边界：附录E把`k_v`从32提高到128/512时，报告的是两次独立采样所得cosine similarity score的Pearson相关性从0.30提高到0.49/0.79；这证明更多rollout可提高评分稳定性，不证明最终模型accuracy随`k_v`逐seed或单调提高。主实验仍为`k_r=k_v=16`，没有4对8的最终性能消融。
- 当前对比：只把validation从4改为8而保持candidate为4，并非论文标准的对称配置；它降低reference方向方差，但candidate梯度仍高方差，而且改变筛选集合后会引导完全不同的在线训练轨迹。因此seed5低约2个百分点可能是seed波动、选择轨迹差异或当前任务中更稳定的reference并未带来更好数据，而不是实现必然错误。
- 随机性核查：Tunix vanilla sampler每次generate使用配置中的固定无状态seed，不存在“8比4额外消耗全局RNG导致后续随机流错位”的状态机；但不同validation方向会改变选中数据和模型参数，后续rollout即使同seed也会因模型不同而分叉。
- 统计结论：paired t-test检验的是五个seed差值的均值相对差值标准差，并不要求五个差值同号；但n=5、df=4时双侧0.05临界值约2.776，功效很低。一个seed为-2pp会增加方差，但不会数学上自动导致检验失败。不能在其余seed完成前声称8优于4，也不能由单seed断言8更差。
- 排期建议：validation=8只是可选消融，不是忠实复现要求。截止期约束下优先保留修复后统一`k_r=k_v=4`的五seed主baseline并披露计算适配；除非需要专门研究estimation budget，否则无需为证明8优于4追加整套五seed。
- 验证：检查GradAlign PDF附录E表6、当前sampler/rollout seed路径和selector配置；本地`git diff --check`通过。未修改实验代码或启动/停止训练。

## 2026-09-22 — 估算GradAlign从4/4提高到16/16的墙钟

- 改动范围：无代码改动；依据当前curriculum规模、内存分块实现和已观测12小时墙钟估算，仅更新日志。
- 修改文件：仅`develop.md`。
- 工作量：当前约70个selection rounds，每轮常规为160 candidate和30 validation prompts；4/4约产生5.26万次selector rollouts，16/16约21.05万次，selector生成与梯度工作量接近4倍。真实691-step GRPO update仍是4 prompts×4 completions，前后1319题评测、保存和大部分初始化不会变成4倍。
- 墙钟模型：以当前4/4约12小时、普通冻结训练/评测约5–6小时估算，selector部分约6–7小时；16/16约为`5.5 + 4×6.5 = 31.5`小时，现实范围约30–36小时/seed。48小时是把固定阶段也错误乘4所得保守上界。
- HBM/编译：代码对`num_rollouts>4`会把completion梯度按4-rollout subbatch顺序执行，因此反向峰值不会直接按4倍增长；但每个4-prompt generation chunk会从16条completion增至64条，并触发新shape编译，仍需先做16/16 HBM smoke test，不能仅由4/4通过推断正式运行必过。
- 排期：单worker五seed约150–180小时（6.3–7.5天）/condition，clean与mismatch两套约12.5–15天；因此截止期下完整16/16矩阵不可取，修复后的4/4五seed并披露计算适配更现实。
- 验证：检查`gradient_features.py`的`num_rollouts>4`分块路径、GradAlign每轮candidate/validation规模及论文标准参数；本地`git diff --check`通过。未修改实验代码或运行TPU任务。

## 2026-09-22 — 对齐LearnAlign、GradAlign与本项目的AIME评测指标

- 改动范围：无实验代码改动；复核两篇论文的AIME数据集、采样数与聚合定义，并解释本项目表格中的`Pass@1`、`Pass@16`、`Maj@16`、`Extractable`和条件准确率，仅更新日志。
- 修改文件：仅`develop.md`。
- LearnAlign：在AIME2024的30道题上报告`pass@8`，即每题采样8次、至少一次正确的问题比例；Qwen2.5-3B/7B对应23.3%/30.0%。它不是单次生成准确率，不能与本表`Pass@1`直接比较。
- GradAlign：在合并AIME24/25上报告的AIME曲线指标标为`reward/mean@16`，即每题16次生成的平均正确奖励；其18.3%或20.5%最接近本项目用16个completion估计的`Pass@1`，但模型、题集、训练数据与训练计算均不同。
- 本项目表格：若每题生成16次，则`Pass@1=(1/N)\sum_i c_i/16`；`Pass@16=(1/N)\sum_i\mathbf{1}[c_i\ge1]`；`Maj@16`为16次答案多数/众数聚合后的题目准确率。`Extractable × Acc. given extractable = Pass@1`，截图中的DTV-Loo约为`0.7521×0.1773=0.1333`，验证了指标解释。
- 结论：TPU/JAX本身不是绝对分数低的主要解释。更大的混杂因素是评测指标、AIME版本、模型规模、训练数据、rollout预算、解码参数、最大生成长度以及答案解析/判分器。两篇论文所称“效果好”主要是各自在匹配设置下相对baseline的提升，而不是一个可跨设置直接比较的统一AIME accuracy。
- 验证：使用`pdftotext -layout`提取两篇论文并渲染目视检查LearnAlign表2和GradAlign的AIME曲线/实验表；按截图数值验证分母与恒等关系；`git diff --check`通过。未修改或运行训练代码。

## 2026-09-22 — 比较AIME实验所用模型参数规模

- 改动范围：无代码改动；按名义参数量比较本项目DeepSeek-R1-Distill-Qwen-1.5B与LearnAlign/GradAlign模型，仅更新日志。
- 修改文件：仅`develop.md`。
- 参数量比例：Qwen2.5-3B约为1.5B的2倍，Qwen2.5-7B约4.67倍，Qwen3-8B约5.33倍；因此8B可描述为约5.3倍，而不是严格6倍。
- 解释边界：参数量比例不等同于AIME准确率比例，也不等同于端到端训练时间比例。蒸馏数据、预训练与后训练、模型代际、上下文/生成长度、rollout数量和评测协议都会影响结果；DeepSeek-R1-Distill-Qwen-1.5B的推理蒸馏也使其不能仅按参数量与普通Qwen基座线性比较。
- 验证：算术核对`3/1.5=2`、`7/1.5≈4.67`、`8/1.5≈5.33`；未修改或运行训练代码。

## 2026-09-22 — 核对GradAlign clean五seed、validation-rollouts=8启动命令

- 改动范围：无实验代码改动；检查suite参数解析、额外参数透传、TPU单worker环境变量及nohup重定向语法，仅更新日志。
- 修改文件：仅`develop.md`。
- 参数核对：`--methods gradalign`、`--mismatch 0`、`--gradalign-selection-ratio 4`均由suite直接解析；`--`后的candidate rollouts 4和validation rollouts 8会透传到`alignment_main.py`。seed顺序`5 0 13 21 42`有效。
- 发现问题：原命令在日志/PID文件名中写入字面量`*`，虽可创建但不便后续引用且有glob风险；最后参数行以反斜杠续行后又插入空行，可能提前结束`nohup`命令，使后续重定向成为独立命令。
- 修正：文件名改用普通下划线；重定向紧跟最后一个续行块；正式启动前要求`pgrep`无现存alignment进程，并先用同参数`--dry-run`确认展开结果。
- 验证：读取`run_alignment_baseline_suite.sh`和`run_alignment_baseline.sh`参数处理逻辑；`git diff --check`通过。未启动或停止TPU任务。

## 2026-09-23 — ziao2 worker1重启后的检查与clean seed21启动准备

- 改动范围：无实验代码改动；分析worker0向重启后的worker1同步归档失败的日志，并制定不影响worker0的检查、轻量同步和单seed启动流程，仅更新日志。
- 修改文件：仅`develop.md`。
- 当前状态：worker1的SSH/SCP连接已经恢复；失败原因不是网络，而是远端写入`/tmp/tunix_worker1_20260923_131400.tar.gz`时报`No space left on device`。606MB归档未成功落盘，不能视为同步完成。
- 风险：多次SCP重试使用同一目标名，通常只留下一个截断文件，但仍需在worker1核对`df -h/df -ih`以及该文件实际大小；同时检查重启前的`Project_8k/tunix`、虚拟环境、数据和`.env`是否仍在。
- 同步策略：若旧环境和数据完整，仅同步源码，排除`logs`、`.venv_jax081`、`data`、`.git`及缓存，避免再次传输606MB环境归档。同步后比较关键脚本SHA、运行CPU单元测试并确认TPU只暴露本worker的4颗芯片。
- 启动目标：确认无活跃alignment进程后，在worker1单独启动GradAlign clean seed21，保持candidate rollouts=4、validation rollouts=8、selection ratio=4和真实GRPO冻结参数不变。
- 验证：读取用户提供的完整SCP输出并复核suite启动参数；`git diff --check`通过。未远程删除文件、未启动或停止TPU任务。

## 2026-09-23 — 制定worker0到重启worker1的完整训练环境流式同步方案

- 改动范围：无实验代码改动；针对worker1缺少代码、`.venv_jax081`、数据和`.env`的情况，设计完整项目同步与验证流程，仅更新日志。
- 修改文件：仅`develop.md`。
- 同步内容：复用worker0已生成的`/tmp/tunix_worker1_20260923_131400.tar.gz`，其中仅排除了`logs`、Python缓存和pytest缓存，因而包含代码、Git元数据、虚拟环境、训练/测试数据及`.env`。
- 空间处理：先删除worker1上同名的失败截断包并检查块空间与inode；远端至少要容纳项目解压后的实际大小并预留训练输出空间。采用`cat archive | gcloud ... ssh --ssh-flag=-T --command='tar -xzf - ...'`流式解压，避免远端再保存一份606MB压缩包。
- 完整性验证：传输前在worker0运行`gzip -t`和SHA256核对；传输后在worker1检查关键目录、Python/JAX版本、`pip check`、`.env/HF_TOKEN`、CPU单元测试和4颗本地TPU枚举。虚拟环境绝对路径在两端一致，具备直接复用条件。
- 启动边界：所有检查通过且无alignment进程后，才启动GradAlign clean seed21（candidate=4、validation=8、q=4）；如流式解压出现空间错误，不得继续训练。
- 验证：复核原tar创建命令的排除项、已记录SHA256及目标绝对路径；`git diff --check`通过。未实际连接TPU或执行同步/训练。

## 2026-09-23 — 修复worker1完整同步后的Unix所有权并重新核对环境hash

- 改动范围：无实验代码改动；分析worker1上`.env`权限失败和pip-freeze hash变化，制定一次性所有权修复及当前两端环境对比流程，仅更新日志。
- 修改文件：仅`develop.md`。
- 根因：同步后的项目文件仍归worker0用户`jason_chia925_gmail_com`所有，而worker1登录身份为`sa_109738781960981123169`。`.env`为600权限，因此worker1无法读取或chmod；仓库根目录对other仅有读/执行权限，训练时也无法正常创建`logs`。
- 修复原则：只对`/home/jason_chia925_gmail_com/Project_8k/tunix`及其直接父目录执行一次精确的`sudo chown`，不对系统或整个home做递归修改；之后测试和训练全部以普通`sa_...`用户运行，禁止用sudo启动训练，以免产生新的root-owned输出。
- 环境判断：Python 3.11.13、JAX/JAXLIB 0.8.1以及`pip check`无错误说明复制环境基本可用。`pip freeze`旧参考hash`dc512...`来自之前时点/节点，不能单凭worker1当前hash`763167...`判定损坏；应分别在当前worker0和worker1生成排序后的freeze清单并比较。hash一致即可，若不一致再用`comm/diff`定位具体包。
- 后续验证：修复所有权后确认`.env/HF_TOKEN`可读、仓库无异主文件、CPU测试通过、TPU为单进程4设备、磁盘充足且无旧alignment进程，再启动clean seed21。
- 验证：根据用户提供的`ls -l`、权限错误、Python版本和pip输出完成诊断；`git diff --check`通过。未远程变更所有权或启动训练。

## 2026-10-01 — 复核LearnAlign/GradAlign模型规模并评估7B rebuttal实验

- 改动范围：无实验代码改动；重新逐页核对两篇论文的训练模型、judge模型、训练超参数、rollout预算和资源披露，并评估从1B/1.5B扩展到7B的必要性，仅更新日志。
- 修改文件：仅`develop.md`。
- LearnAlign模型：GSM8K子集实验使用Qwen2.5-1.5B-Instruct；DAPO-MATH-17K的跨基准/AIME实验使用Qwen2.5-3B和Qwen2.5-7B。AIME2024结果因此不是1.5B结果。DAPO配置为选1000题、每题探索8个rollout、batch 64、prompt 512、response 2048、2 epochs、AdamW、LR 1e-6、KL 0.04、训练温度1.0和评测温度0.8；warmup使用1000题，梯度估计主要取每题一个正确rollout。论文只说明Qwen2.5-3B时间在单GPU统计，未披露GPU型号；LoRA-space gradient被列为可选扩展而非明确的主实验设置。
- GradAlign模型：AIME/AMC、SuperGPQA/TheoremQA和noisy-reward场景均训练Qwen3-8B-Base；MMLU-Pro与Countdown场景使用Qwen2.5-1.5B-Math系列。所有稀疏正确性reward由Qwen2.5-72B-Instruct judge提供。AIME/AMC配置为每步128个训练问题、每题128个真实训练rollout、每10步重选、标准估计rollout 16、q=4保留25%；标准计算分析使用candidate/validation均16。论文未披露GPU型号、数量或绝对墙钟，只报告选择带来约65%相对计算开销。
- 参数比例：相对1.5B，3B/7B/8B分别约2倍/4.67倍/5.33倍；相对1B分别3倍/7倍/8倍。BF16纯权重大约为6GB/14GB/16GB；若按GradAlign附录所述AdamW全参数训练峰值约16 bytes/parameter，则约48GB/112GB/128GB，尚未计入参考模型、KV cache和长序列activation。72B judge的BF16权重约144GB，但它只用于推理判分。
- rebuttal判断：1B/1.5B上的同规模公平对比仍然有效，不因其他论文使用大模型而失效；但两篇在AIME上的核心证据来自7B/8B，审稿人可能质疑scale generality。最有性价比的准备是先做DeepSeek-R1-Distill-Qwen-7B的HBM/编译smoke，再只扩展最核心AIME条件和Vanilla/DTV/DTV-Loo，不应直接复制GradAlign原始128训练rollout预算或立即承诺完整clean×mismatch×5-seed矩阵。
- 资源估计：同token/rollout预算下，7B相对1.5B的参数相关计算约4.67倍，实际墙钟通常约3–6倍并取决于分片和生成长度；全矩阵成本远高于单一scale验证。建议先用1个seed验证趋势，再根据rebuttal问题决定是否扩展到3个seed；单seed只能作为补充趋势证据，不能支撑显著性结论。
- 当前AIME代码可行性：现有正式配置使用`DeepSeek-R1-Distill-Qwen-1.5B`、8个generation、8192最大response、actor/reference与rollout分离到v5p-16双worker，并且当前`lora_config`为空，属于全参数训练。活跃模型配置中只明确注册了1.5B变体，因此7B并非只替换Hugging Face模型名；还需先补齐/验证7B模型配置、checkpoint转换与加载、tokenizer、FSDP/TP分片及vLLM兼容性。8192长生成与rollout KV cache预计比纯权重大小更容易成为HBM瓶颈。
- 7B预备策略：先做只覆盖加载、一次rollout、一次真实更新、DTV/DTV-Loo梯度计算和checkpoint/eval恢复的兼容性smoke；通过后再运行最核心条件的Vanilla/DTV/DTV-Loo。若只为预防rebuttal，1个seed可验证工程和趋势，3个seed才适合形成较可信的规模证据；在收到明确scale质疑前，不建议预先跑全方法五seed矩阵。若预算不足，3B是与LearnAlign较小AIME设置直接对齐、成本约为1.5B两倍的中间选项。
- 验证：使用Bundled Poppler完整抽取并渲染目视检查LearnAlign实验设置/表2/表4/表5/表6/限制与GradAlign实验设置/表1/表5/附录F；`git diff --check`通过。未修改或运行训练代码。

## 2026-09-23 — 核对论文GRPO超参数表中的GSM8K列

- 改动范围：无实验代码改动；沿正式GSM8K launcher、参数解析、数据切分、优化器构造、GRPO配置和前后评测路径逐项核对论文表格，仅更新日志。
- 修改文件：仅`develop.md`。
- 核对结果：4 prompts/update、4 completions/prompt、256/768最大prompt/生成长度、AdamW与`1e-6`峰值学习率、69-step warmup后cosine decay、691次更新、KL系数0.08、clip epsilon 0.2、Adam `(0.9, 0.99)`、weight decay 0.1、`sequence-mean-token-mean`、完整1319题test评测、greedy decoding和最大评测生成768均与正式代码一致。
- 表格问题：GSM8K的`Train micro-batch size`不应写`--`，正式launcher明确设置为4；为避免歧义，首行宜写作`Prompts per update / completions per prompt`，其值仍为`4 / 4`。评测温度/top-p实际为`None / None`并配合`top-k=1`实现greedy，表中写`greedy`语义正确，但列名可改为`Evaluation decoding`。
- 计算证据：3072个样本按4组成768个batch，90%训练切分为`int(768×0.9)=691`个batch/更新；默认warmup fraction为0.1，故`int(0.1×691)=69`步。
- 已知边界：结论针对正式launcher未额外传入覆盖这些参数的CLI选项；smoke test或手工override运行不属于论文正式配置。
- 验证：静态检查`my_example/run_grpo_gemma.sh`、`config.py`、`main.py`、`train.py`与`tunix/rl/grpo/grpo_learner.py`；未运行TPU训练。

## 2026-09-25 — 向匿名GRPO/GSM8K仓库增量加入LearnAlign与GradAlign

- 改动范围：源训练仓库无实验代码改动；将当前已提交的LearnAlign/GradAlign实现、正式launcher、suite、投影审计、TPU smoke入口和六个host测试增量整理到同级匿名仓库`anonymous_tunix/grpo_gsm8k`，并更新匿名README与根README。本仓库仅更新本日志。
- 匿名仓库新增范围：`my_example/alignment_main.py`、`my_example/alignment_baselines/*.py`、`run_alignment_baseline.sh`、`run_alignment_baseline_suite.sh`、`audit_alignment_projection.py/.sh`、`test_alignment_selector_hbm.py`、`test_alignment_selector_v2.sh`、`verify_learnalign_feature_equivalence.sh`及`tests/my_example/alignment_*_test.py`。
- 匿名化处理：把`runs_xuesong`默认目录改为通用`artifacts/alignment_baselines`；launcher改用匿名仓库已有的`export_results.py`和`result_tools/plot_global_eval_rewards_sum.py`；未复制源Git历史、handoff/develop记录、训练结果、checkpoint、`.env`、服务器队列或机器路径。公开上游Google Tunix的许可证归属和链接按第三方来源说明保留。
- 文档：匿名README现列出七种方法，新增LearnAlign `q=2`、8个selector rollouts、300-prompt warmup，以及GradAlign `q=4`、30个clean validation prompts、4/4 candidate/validation rollouts、10-step重选间隔；说明二者保持691次真实GRPO更新并支持相同确定性reward-rank mismatch。
- ICLR边界：依据ICLR 2027 Author Guidelines复核双盲要求；补充代码不得暴露作者身份，允许使用完全匿名仓库链接。匿名扫描未发现个人姓名、邮箱、macOS/Linux用户路径、主机名、私有远程地址或凭证；仅发现Tunix公开上游链接与一个通用`/home/user/project/...`文档示例。
- 验证：匿名仓库37个host alignment tests通过、2个JAX/TPU测试按设计跳过；所有shell脚本通过`bash -n`；alignment suite的seed0/5、mismatch0.2 dry-run与独立projection self-test通过；全Python语法编译通过。未在本机运行TPU端到端训练。
- 已知风险/待办：最终发布前仍需在匿名托管页面用无痕窗口复查渲染后的文件、仓库名称和下载包元数据；TPU smoke应在空闲四设备host运行。匿名仓库提交使用`Anonymous Authors <anonymous@invalid.example>`，不得把源仓库历史推入匿名remote。

## 2026-11-07 — 评估rebuttal要求的PODS、DAPO dynamic sampling、PCGrad与CAGrad

- 改动范围：无代码改动；核对四项工作的原文和当前GRPO过滤/污染链路，仅更新本日志。未启动训练或修改冻结配置。
- 修改文件：仅`develop.md`；保留已有未提交日志。
- 原文来源：PODS arXiv:2504.13818v1（2025-04-18）及v5（2026-04-22，当前页面标注TMLR 2026）；DAPO arXiv:2503.14476v1 §3.2；PCGrad arXiv:2001.06782v4 §2.3；CAGrad arXiv:2110.14048v1 §3.1。
- PODS：与组内completion过滤直接相关，推荐优先补GSM8K baseline。每prompt先生成n条，选固定m条最大化reward方差，然后按入选子集重新计算advantage；不应仅在现有全组advantage后附加mask。冻结n=4可评估m=2/3，不额外增加rollout；需明确小group适配及固定保留预算。连续reward可求精确最大方差子集，不应默认总是最高/最低各半。TPU可固定shape gather，但只有loss mask不自动节省反向计算。
- DAPO dynamic sampling：在binary reward下删除全对/全错prompt组并重采样，补足有效batch；只删不补不是完整流程。当前`tunix/rl/grpo/dapo_learner.py`第64行仍为TODO，不能将该flag视为实现。建议单独比较GRPO+dynamic sampling，保留其余冻结loss/KL/clip；dense reward下按训练可见reward方差过滤属于明确适配。记录rollout/token/wall-clock及cap防止补样无界。
- PCGrad/CAGrad：原文为task/objective级梯度冲突处理，分别投影梯度/求约束合成方向，不是样本过滤；可做per-unit adaptation但需声明粒度，不能简单称不适用RL（两篇均含RL实验）。独立训练的两个MiniGrid环境不构成天然联合多任务。若只补一个梯度方法，PCGrad优先，复用已有per-unit梯度；CAGrad还需Gram矩阵、约束求解与参数选择，TPU验证成本较高。
- mismatch要点：当前rank reversal只是重分配同组reward，保持多重集/mean/variance不变。因此按observed reward方差判定的dynamic sampling在同一rollout组上无法识别该污染；PODS也不天然抗rank reversal，但不能据此预断其最终性能。PODS和DS都必须接入污染后的可见reward，不能选择阶段使用clean correctness获得oracle优势。
- 推荐实验优先级：PODS GSM8K clean+mismatch五seed > GRPO+dynamic sampling（适配和预算说明）> 有余量时PCGrad per-unit消融；CAGrad先做related-work/方法区别。全部工作应补引用，不能用LearnAlign/GradAlign代替对PODS的直接回应；避免声称首个RL rollout selection或首个gradient conflict处理方法。
- 验证：联网阅读上述一手论文HTML及PODS版本记录；静态检查GRPO reward/advantage顺序、group LOO统计、dense reward、rank reversal和DAPO TODO；`git diff --check`通过。评估为方法与适配可行性判断，未做新baseline的TPU端到端验证。

## 2026-11-07 — 核对作者PODS仓库的可复用实现

- 改动范围：无代码改动；通过GitHub只读接口核查作者仓库`YixuanEvenXu/pods`，固定main提交`187f43b648f69385103029c2dd0934521e17bb71`，评估JAX/TPU移植。修改文件：仅`develop.md`，保留已有未提交内容。
- 作者实现：README提供Unsloth单GPU与Open-R1多GPU两条路径，Apache-2.0许可证；单GPU核心位于`trainer/maxvargrpo_trainer.py`第515–538行，多GPU核心位于`open-r1/src/open_r1/grpo_trainer.py`第1099–1143行。多GPU版本明确按组reshape、比较所有高/低reward端点组合的子集方差、gather入选completion，再按入选子集计算advantage。
- 参数辨析：单GPU`num_generations_reward=n`、`num_generations_grad=m`；多GPU`pods_full_size=n`、`num_generations=m`。根目录`config/train.yaml`当前n=m=16，是无下采样对照配置；单GPUconfig类默认32/8，多GPU`exp.sh`包含128/32和32/32对照，不能只根据默认YAML认定保留比例。作者reward是correctness+format+xmlcount之和，支持dense组合reward。
- 细节：作者使用样本标准差（PyTorch默认correction=1）和1e-4，与当前Tunix的`compute_advantages`中ddof=1及epsilon一致；同方差候选只在严格更优时替换。全同reward仍保留m条，advantage全零，PODS自身不包含DAPO补采样。单GPU实现对扁平reward排序而默认每设备一个prompt，因此移植本项目四prompt batch应以Open-R1的逐组实现为依据，不能直接全batch排序。
- 适配判断：移植reward子集选择和gather逻辑，无需导入CUDA/Unsloth/DeepSpeed依赖，无需逐样本梯度/投影或额外reference set。保留冻结n=4、prompt batch=4、691 updates、LR/KL/reward/mismatch/eval；新增独立PODS入口和learner分支，处理生成n与训练m的尺寸差异。m=2代表50%保留，m=3代表75%保留，为当前小group配置而非声称作者最佳参数；不要将作者beta=0和LR直接覆盖冻结配置。
- mismatch：必须在全部n条生成回答的dense reward上先应用现有rank reversal，再选m条并重新计算advantage，不能先选子集再污染。数据记录应保留pre/post eval schema并增加n/m、选择索引、污染后reward与保留率。真正HBM/速度收益需物理缩小训练tensor并在TPU验证，不能仅凭mask宣称。
- 验证：通过临时内联Python复写作者选子集循环，对n=2..8、m=2..n、连续离散reward/重复reward共1400组与穷举最优方差逐一核对，全部通过；示例包含binary、dense和全同reward。该测试只验证算法逻辑，未导入运行作者Torch trainer，也未运行TPU。`git diff --check`通过。
- 已知风险/待办：后续实现需测试prompt组隔离、tie规则、所有token/mask/logps索引对齐、训练微批shape、KL与原日志保存；冻结配置下的clean/mismatch端到端与HBM smoke尚未执行。

## 2026-11-07 — 澄清PODS最高/最低reward配额的含义

- 改动范围：无代码改动；仅补充方法解释。修改文件：仅`develop.md`。
- 结论：生成数量n与保留数量m属于用户设置；最高reward配额k不是需要调参的超参数。固定m后算法比较k=0..m的端点组合，选择reward方差最大的k；不同prompt/训练step可有不同k。binary reward在类别数量足够且m为偶数时偏好高低各半；一般dense reward不能预设等额。
- 验证依据：此前已核对PODS原文Lemma 3.1/Algorithm 2以及固定提交的作者两个trainer实现，1400组穷举最优测试已通过；本次未重复运行训练或测试。

## 2026-11-07 — 检查GSM8K当前分支并设计独立PODS模块接入

- 改动范围：无代码改动；完成分支/工作区及训练链路静态检查，并设计后续实现；仅修改`develop.md`。未切换分支、提交、推送或启动训练。
- 分支证据：当前`for_GRPO_8kBaseline`，HEAD `4d662c2`（Decouple LearnAlign and GradAlign selection ratios）；与本地tracking ref `origin/for_GRPO_8kBaseline`双向差异0，未fetch故不声称已在线确认远端。工作区仅`develop.md`未提交，保留既有内容。
- 接入位置：`my_example/main.py`经`train.py:build_trainer`构造普通或RewardRankNoiseGRPOLearner；`RLLearner._prepare_data`按num_generations=4重复prompt，`GRPOLearner._generate_and_compute_advantage`生成/准备TrainExample，`RLLearner._process_accumulated_batches`按原4倍尺寸拆分。PODS缩为m条后必须同时修正子类中的拆分尺寸，否则可能跨microbatch切错/产生空chunk；不能仅gather completion。
- 推荐文件设计：新增`my_example/pods.py`集中放max-variance选择、子集advantage、独立PODS learner/mixin、数据gather和PODS指标；在`train.py:build_trainer`增加显式opt-in工厂分支，复用原reward_fns、grpo_config和clean/mismatch learner。新增独立`run_pods_baseline.sh`/suite封装原main和原结果导出，新增`tests/my_example/pods_test.py`。本次仅设计，尚未创建这些文件。
- 配置设计：优先使用独立PODS环境变量如`TUNIX_PODS_KEEP_COUNT`，由专用shell设置，避免修改既有CLI、RLTrainingConfig或其他方法开关。默认不启用PODS；启用时检查2<=m<=n、拒绝与DTV/DBC/random/reward梯度过滤叠加。n始终是生成数4，m是更新数，不能临时修改共享algo_config造成生成/污染/eval语义变化。
- 训练流程：完整生成n条 -> 原dense reward -> 原确定性rank reversal（仅TRAIN）-> 逐prompt最大方差选择 -> 对选择的m条重算ddof=1/epsilon=1e-4 advantage -> 同步gather tokens/masks/logps -> 按prompt_count*m拆分后交原actor trainer。PODS子类可覆写生成准备与微批拆分；其余trainer/optimizer/checkpoint/eval复用。评测不应用PODS；KL仍按冻结beta在入选训练数据计算，不将未入选数据残留在KL项。
- 冻结预算：每次4 prompts×4生成、总691更新、2764训练prompt访问、LR1e-6、KL0.08、prompt256/response768、原LoRA/模型/seed与1319题greedy pre/post eval均保持；m=2为候选起点，每次入选8 completions是PODS本身引入的训练子集变化，不冒充仍训练16条。
- 验证计划：作者算法对照/穷举最优、组隔离、tie规则、m=n identity、全同reward、mismatch先后顺序、gather字段一致性、跨microbatch拆分和固定shape；CPU测试之后执行clean/mismatch短TPU训练检查生成16/入选8且optimizer只更新一次，再做满冻结序列长度的HBM smoke及pre/post结果schema核对。m=3、m=4可作消融/退化对照；不根据test结果选择m。
- 已知风险：真正TPU适配尚未实施，需验证固定8/12条更新张量的分片和队列/step计数；不保证mask等同于计算提速，不预先声称HBM通过。保留所有既有未提交文档，不更改robust_trainer或冻结方法行为。
- 验证：读取git branch/status/log、GRPO生成/advantage、RLLearner重复/拆分/更新队列、训练factory、rank noise与launcher；`git diff --check`通过。

## 2026-11-07 — 复核GSM8K每prompt回答数并解释PODS尺寸语义

- 改动范围：无代码改动；读取正式launcher、selector配置与历史日志，澄清每题rollout和整批completion总量；仅更新`develop.md`。
- 当前证据：`run_grpo_gemma.sh:108/110`与`run_alignment_baseline.sh:74/76`均显式4 prompts、每prompt4 generations，故正式一次update生成16回答；底层config parser默认num_generations=2被launcher的4覆盖。历史2026-09-13实现记录及冻结参数核对同样明确4×4。
- 8/16来源：LearnAlign额外selector每prompt8回答；GradAlign默认candidate/validation各4，后续validation8实验仅提高参考梯度估计的回答数；GradAlign论文kr=kv=16亦是额外selector参数。AIME训练8 generations属于不同repo/实验，不能据此改GSM8K。本地未找到实际服务器run metadata，结论依据当前脚本与既有日志，手动CLI覆盖的个别run需另查其stdout/metadata。
- 原算法解释：PODS以每prompt生成n条、固定保留m条为定义；m不是prompt数量。n=4,m=2时每步依旧4个prompt、生成16条、实际更新8条；m为设计候选未实施。先原reward与污染再最大方差选子集，并以子集mean/std计算advantage。
- 尺寸问题：现有代码记录微批展开后的原尺寸（例如4 prompts×4=16）；PODS若缩到4×2=8，后续拆分必须使用8。累计两个微批时原切分[16,16]不能用于筛选后的16条，否则第一块包含两个微批而第二块为空；应切为[8,8]。此项属于子类内部索引适配，不要求改变模型或生成预算。
- 验证：定向rg与行号读取launcher/config、历史工作日志、RLLearner拆分实现；`git diff --check`通过。未修改配置或运行训练。

## 2026-11-07 — 实现PODS在冻结GSM8K流程中的独立适配

- 改动范围：在`for_GRPO_8kBaseline`新增PODS模块并接入原训练入口，原有已跟踪训练文件只修改`my_example/train.py`的8行opt-in工厂分支；未改RLTrainingConfig、CLI、原main、robust_trainer、GRPOLearner或LearnAlign/GradAlign。保留本轮之前全部未提交日志，未自动git commit/push。
- 修改/新增文件：`my_example/train.py`；新增`my_example/pods.py`、`my_example/run_pods_baseline.sh`、`my_example/run_pods_baseline_suite.sh`、`my_example/test_pods_smoke.sh`、`my_example/test_pods_hbm.py`、`tests/my_example/pods_test.py`、`tests/my_example/pods_jax_test.py`、`PODS_BASELINE_HANDOFF.md`；同步本日志。
- 核心算法：参考作者Apache-2.0代码提交`187f43b648f69385103029c2dd0934521e17bb71`，逐prompt枚举top-k/bottom-(m-k)最大reward方差子集；先沿用原dense reward和完整n条上的rank reversal，再按m条重算ddof=1/epsilon=1e-4的advantage，所有tokens/masks/ref/old-logps/filter_random_values共同gather。默认n=4/m=2，每step4 prompts、生成16、actor更新8条；m=n保持输入顺序/原TrainExample作为退化对照。全同reward不补采样。
- 训练接入：PODSMixin复用factory已选择的普通/RewardRankNoiseGRPOLearner；只在显式TUNIX_PODS_KEEP_COUNT时启用，TUNIX_PODS_ARTIFACT_DIR指定选择记录。子类重写prepare后的微批拆分以使用prompt_count*m，生成/共享num_generations始终保留n；EVAL完全旁路。拒绝和use_dynamic_batch_curation梯度过滤叠加。
- 最小取舍：为复用原生成、mask、reward与logps实现，不复制通用生成代码；reference/old-policy logps仍在n条上计算后gather，因此只缩小actor update而不声称reference阶段提速。无逐样本梯度、投影、候选池、额外validation或额外rollout。不覆盖冻结LR/KL/LoRA/生成长度/优化器；KL仅由入选回答进入原loss。
- 结果：新增run_metadata、按prompt记录observed_rewards/selected_indices/selected_rewards/selected_advantages/mismatch成员、会话累计pods_summary及TensorBoard保留率；原stdout、TensorBoard、checkpoint/model和pre/post eval_accuracy完整字段通过原main/exporter保存。suite默认seed显式传入，遇错停止并记status.tsv；launcher保留Python/tee错误码。smoke产物不自动删除。
- 本地验证：bundled Python运行`python -m unittest discover -s tests/my_example -p 'pods*test.py'`共11项，其中10项通过、1项真实JAX/Flax结构测试因本机无依赖按设计skip；覆盖穷举最优、group隔离、tie、m=n、零方差、subset advantage、20%生产rank noise前置、字段gather、两个微批8/8拆分、EVAL旁路及DBC拒绝。原`alignment_*test.py`共37项，35通过/2依赖相关skip。新增Python文件及train.py语法编译通过，三个shell脚本`bash -n`通过，单次及五seed suite dry-run通过，`git diff --check`通过。
- 服务器验证入口：`bash my_example/test_pods_smoke.sh`在已配置单worker四TPU设备的空闲host上运行CPU测试、clean/mismatch各2次真实update（仅缩小数据为16、eval为1题，长度保持256/768）、断言生成32/入选16/两个step和完整pre/post schema，再启动独立HBM进程。HBM进程先1次真实rollout/update驻留cache/Adam状态，再执行2次满256/768长度、非零advantage合成更新，记录设备内存统计；若peak/limit可得要求至少5%headroom，否则注明headroom_verified=false。合成补丁仅在测试文件，生产无此开关。
- 已知风险/待办：本机没有JAX/Flax/TPU，未执行真实设备gather、端到端smoke、checkpoint/eval恢复或HBM压力程序；不得把host测试通过当作TPU验收。HBM程序执行通过也不保证未来所有分配峰值。正式五seed clean/mismatch需服务器验证通过再启动。m=2是冻结4-rollout预算下的适配，不声称为论文最优值；不要依据test准确率选m。重复同artifact目录时JSONL追加、summary只计当前会话，metadata已注明。

## 2026-11-07 — 固定PODS测试与训练仅使用当前v5p-16 worker

- 改动范围：按用户双worker硬件约束为新增PODS入口固化单worker环境；不更改PODS数学、冻结训练参数或其他方法。
- 修改文件：`my_example/run_pods_baseline.sh`、`run_pods_baseline_suite.sh`、`test_pods_smoke.sh`、`test_pods_hbm.py`、`PODS_BASELINE_HANDOFF.md`及本日志。
- 行为：shell入口均设置TPU_PROCESS_BOUNDS=1,1,1、TPU_CHIPS_PER_PROCESS_BOUNDS=2,2,1、TPU_VISIBLE_CHIPS=0,1,2,3、CLOUD_TPU_TASK_ID=0；读取.env的脚本在读取后设置，避免旧配置覆盖。suite与单run dry-run也展示四个变量。直接Python HBM入口在导入JAX前设置相同变量，并记录process/device counts到报告。
- 语义：worker0和worker1各自运行时均使用逻辑process0及当前host的四颗本地芯片；task0不表示跨机器连接物理worker0。未使用SSH、多worker启动器或jax.distributed.initialize，不改变其他worker已运行进程的环境。
- 验证：三个shell语法、Python语法、单run与suite dry-run、PODS host测试及git diff --check通过；本机无TPU，需在当前空闲worker执行smoke并验证报告1进程/4本地设备。CPU单元测试继续显式JAX_PLATFORMS=cpu。

## 2026-11-07 — 对齐PODS正式rebuttal结果目录命名

- 改动范围：仅调整新增PODS正式run/suite目录名称及说明，不改算法、参数、训练或产物内容；保留正在运行和历史测试目录。修改文件：`my_example/run_pods_baseline.sh`、`run_pods_baseline_suite.sh`、`PODS_BASELINE_HANDOFF.md`、`develop.md`。
- 历史核对：LearnAlign/GradAlign使用`METHOD_seedX_mismatchY_TIMESTAMP`；原GSM8K seeded launcher使用`grpo_gsm8k_METHOD_seedX_clean或mismatch0p2_TIMESTAMP`。因此用户记忆来自不同launcher的两套约定，实际都采用method→seed→数据模式→时间顺序。
- 新命名：PODS正式默认`logs/rebuttal_grpo_gsm8k_pods_seedX_mismatchY_YYYYMMDD_HHMMSS/`，结合原GRPO数据集前缀、alignment mismatch数值写法和用户要求的rebuttal前缀；suite为`rebuttal_grpo_gsm8k_pods_suite_mM_mismatchY_TIMESTAMP/`。m保留于metadata/suite，不改变method pods。结果文件内部`pods__grpo_TIMESTAMP__...`维持不变，兼容原exporter。
- smoke解释：`pods_smoke.aT3i0n`由mktemp生成独立临时测试根目录，后缀仅防重名；mismatch0/mismatch0.2/hbm是对应测试子目录。测试显式传入TUNIX_PODS_RUN_ROOT，因此默认正式命名变化不影响smoke路径，也不重命名或删除已产生文件。
- 验证：内联Python解析实际launcher dry-run，分别核对seed5/clean0、mismatch0.2正式格式、checkpoint/model/tensorboard/selection共同根目录、4 generations和单worker变量，以及显式测试根目录覆盖，共3组通过；两个shell语法及git diff --check通过。路径命名变更未重复运行模型或算法测试。

## 2026-11-07 — 修复PODS HBM测试输入列表导致的展开尺寸错误

- 改动范围：仅修复独立HBM测试和补回归测试；正式PODS算法、生产训练入口、冻结参数和微批尺寸校验不变。修改文件：`my_example/test_pods_hbm.py`、`tests/my_example/pods_test.py`、`tests/my_example/pods_jax_test.py`、`PODS_BASELINE_HANDOFF.md`及本日志。
- 根因：HBM测试batch的prompts/answer使用Python list；RLLearner以jax.tree.map对叶子np.repeat，列表作为pytree容器被逐字符串处理，形成外层4项、每项4值而非扁平16值。micro_batch_sizes按4*4记录16，merge后的prompts外层长度却为4，触发PODS严格尺寸校验。错误发生于第一次真实rollout之前，不是HBM溢出或GPU/TPU拓扑错误。正式Grain batch使用数组，前面的真实smoke不受此测试输入bug影响。
- 修复：新增轻量make_hbm_batch返回shape(4,)的NumPy数组，匹配正式批次；新增host数组/展开检查及使用真实JAX tree.map+生产merge的CPU回归（本机缺依赖时skip）。HBM通过条件另要求12条prompt记录和3个phase，避免空集合检查误报。
- 验证：本地PODS共13项测试，11项通过、2项真实JAX依赖测试skip；原alignment共37项，35通过、2项skip；相关Python语法编译和git diff --check通过。本机无TPU，满长度HBM仍待服务器重测。文档给出只重跑HBM的命令，不必重复已通过的clean/mismatch smoke。

## 2026-11-07 — 提供PODS smoke的nohup后台重启命令

- 改动范围：无代码改动；仅记录远端测试操作方案。修改文件：仅`develop.md`。
- 方案：SSH中断不代表旧测试退出，先在当前worker检查smoke/main/HBM进程；确认无残留测试或训练再用nohup包装完整test_pods_smoke.sh，保存独立launch日志/PID/exit_code，stdout与stdin均重定向。包装shell捕获实际退出码，不依赖当前SSH会话。
- 资源范围：沿用已固化的单worker四芯片拓扑，后台入口显式传四个TPU变量；不启动另一worker，不执行kill或删除历史目录。重跑会创建新的pods_smoke随机后缀目录，不自动恢复旧测试。
- 验证：基于已检查的test_pods_smoke.sh与单worker设置提供命令；未远程启动/停止任务，本次无需重复算法测试。

## 2026-11-07 — 确认服务器PODS HBM重测PASS并准备首个完整seed5

- 改动范围：无代码改动；核对用户回传的HBM重测stdout与测试通过条件，并提供首个正式训练的nohup命令，仅更新`develop.md`。
- 服务器证据：用户输出`3/691`及`PASS: .../logs/pods_hbm_retry.jYQAXQ/report/hbm_report.json`，说明进程通过3次optimizer更新、3个phase、12条prompt选择记录及合成阶段非零advantage断言；3/691是压力测试在冻结691步调度下主动只提供3批，不是要求继续跑691步。日志中的model cache/LoRA/reference共置警告未中止测试，不据此更改冻结配置。
- 证据边界：尚未直接读取远端JSON，不能给出具体HBM数值或声称headroom_verified必为true；给出只读小脚本供用户确认passed/topology/configuration/phases/headroom。若计数器可用，现有测试已检查5%余量；不可用时仍可能执行PASS而headroom_verified=false。
- 正式计划：按此前5/0/13/21/42顺序只启动首个seed5，沿用当前mismatch0.2，PODS n=4/m=2。脚本默认3072上限/90%训练切分，2764 training prompts、691更新、4prompt/update、256/768长度、LR1e-6、beta0.08、原LoRA/优化器及完整1319题pre/post eval；禁止使用smoke的数据或skip-eval缩减参数。
- 启动范围：单worker四颗本地芯片，不连接另一worker；清除旧测试RUN_ROOT/RESULT_DIR覆盖和CPU平台限制，使用nohup运行suite --seeds 5（不含其他seeds），保存launch日志/PID，检查当前worker无其他训练，不自动kill。正式结果目录沿用rebuttal_grpo_gsm8k_pods_seed5_mismatch0.2_TIMESTAMP。
- 验证：重新读取当前launcher/config/seeding和HBM判定代码，seed5 mismatch0.2单run/suite dry-run通过；`git diff --check`通过。未远程启动训练，本轮不需新增代码提交。

## 2026-11-07 — 核对PODS服务器HBM报告及五seed运行安排

- 改动范围：无代码改动；根据用户回传JSON解析输出确认结果并记录实验安排，仅更新`develop.md`。
- 服务器结果：process_count=1、process_index=0、device_count=local_device_count=4；配置n4/m2/prompts4、长度256/768、beta0.08正确。headroom_verified=true，三个phase各四设备headroom约0.97099–0.97105，均超过测试要求5%；这是设备所暴露统计下的余量，不推广成完整训练所有峰值保证。
- seeds：原五seed集合0、5、13、21、42；当前约定执行顺序5、0、13、21、42，先seed5是沿用此前先检验seed5资源风险的安排。
- 运行安排：可先完成mismatch0.2，再补clean（mismatch0）；二者独立从相同预训练模型初始化，不从mismatch训后checkpoint继续clean。每种条件均需五seed，合计PODS十个正式run；首个seed5结束应检查691更新与1319题pre/post结果完整，再跑余下0/13/21/42。保持相同代码版本、n/m、模型/LoRA、优化器/预算/评测协议，仅改变污染比例并按同seed配对。
- 验证：依据用户给出的报告字段与此前launcher/历史记录；`git diff --check`通过，未远程启动或停止训练。

## 2026-11-07 — 确认正式PODS启动不使用随机目录后缀

- 改动范围：无代码改动，仅记录命名确认；修改文件为`develop.md`。
- 结论：用户引用的nohup命令调用正式run_pods_baseline_suite.sh，当前默认正式run、suite和launch日志均采用YYYYMMDD_HHMMSS时间戳；不调用测试脚本的mktemp，不出现pods_smoke.aT3i0n或pods_hbm_retry随机后缀。命令已unset旧TUNIX_PODS_RUN_ROOT/RESULT_DIR等覆盖。launch、suite、run创建时刻可能相差数秒，属于正常时间戳差异。
- 验证依据：本轮此前已核对的正式launcher/suite及其dry-run；未重复训练或更改命名实现。

## 2026-11-07 — 澄清PODS保留数量与冻结cosine学习率

- 改动范围：无代码改动；核查并解释原优化器与PODS参数，修改文件仅`develop.md`。
- 学习率：build_optimizer使用optax warmup_cosine_decay_schedule，init_value=0、peak_value来自training.learning_rate、warmup_steps=int(warmup_fraction*max_steps)、decay_steps=max_steps、end_value=0。正式691步/0.1 warmup得到69步warmup，PODS launcher指定峰值1e-6，与原框架调度一致，不是constant LR。
- 参数语义：--pods-keep-count 2指定每prompt入选回答数m，生成数n独立固定为4。最大方差算法自动选择的只是给定m后高分配额k与低分配额m-k及具体回答，不自动决定m。n4/m2必取reward最高/最低各一条（ties按确定规则），每step生成16条而actor更新8条。
- 是否需要train/传参：m是固定方法超参数，不是可学习参数，无额外训练/selector阶段；当前launcher默认2，故可省略，但正式命令建议显式写2以便审计和避免环境变量覆盖。m2尚未证明为当前任务最优，不根据test准确率事后挑m。
- 验证：读取train.py优化器、config.py调度默认、PODS launcher参数解析和selector代码；未运行训练或修改配置。

## 2026-11-07 — 评估PODS keep-count敏感性实验用于rebuttal

- 改动范围：无代码改动；仅根据PODS原文§4.2与当前advantage实现给出实验设计建议，修改`develop.md`。
- 原文核对：arXiv:2504.13818v5 Fig.4固定n64考察m16/8/4/2，并讨论小m<=4的性能退化风险，建议一般down-sampling ratio n/m在2–4。当前n4/m2比值为2只是合理动机，不能由此声称小绝对m2已获论文最优验证。
- m1：PODS按入选子集重算advantage，单样本reward等于自身mean，丢失组内对比；当前ddof1 std未定义会NaN，即使用总体方差/防护令advantage0也只剩KL/weight decay等非policy信号，故不应作为有效PODS候选，代码拒绝正确。
- m2/m3/m4：分别保留50%/75%/100%，m2最大方差取两端，m3可能取2高1低或1高2低，m4退化普通GRPO。固定n4并要求2<=m<n时m2和m3即全部有效下采样数量，补m3可直接回应固定预算下的敏感性追问，不保证m3优于m2。
- 建议：保持当前m2主配置和首个seed5运行；提前规划m3配对敏感性，优先相同3seeds（5/0/13）并同时clean/mismatch，预算允许扩展同5seeds。单seed仅作初步趋势，不能称稳健。固定预算下同时报告m2/m3结果，不按test结果事后挑最佳；若必须选主配置应据独立validation。m4可引用严格匹配的Vanilla配置，但不假称已验证新m4路径的完整训练bitwise等价。
- 验证：联网核对原文§4.2/图4/Practical guidelines，静态确认当前validate_keep_count与sample std定义；未修改参数或启动额外训练。

## 2026-11-07 — 阅读三位ICLR评审并重排rebuttal证据与baseline优先级

- 改动范围：无代码改动；使用PDF阅读流程完整提取并渲染目视检查用户评审汇总4页，联网核对ICLR2027规则、公开评分快照和DAPO/PCGrad/CAGrad原文。新增`REBUTTAL_REVIEW_ANALYSIS_20261107.md`保存详细方案，同步本日志；未改训练或启动其他方法。
- 评审解析：LpRi(2/conf3)关注假设有效性、minority signal、PODS/DS/norm median、预算与规模；G6iL(2/conf3)认可现有收益但重点质疑组内reference效用、Fig2/Table3矛盾和RB2负迁移，并明确要求fixed-checkpoint独立clean utility验证；vmLX(2/conf2)核心为协议不清和general-RL结论过宽，需解释LoRA并非SFT、DPO并非在线policy-gradient RL、MiniGrid从头训练的定位。不能把所有意见当missing-baseline问题或承诺提分。
- 评分信息：四档1/2/3/4；社区OpenReview原始公开快照2026-11-06T13:54Z记录40458篇带评分、均值2.0607/中位2，2.6667约处于并列前4.7%-15.2%分带、3约前0.7%-4.1%。非官方录取曲线且不等于接受概率；官方AC指南明确不按均分排序、无公开固定rating curve，borderline也考虑分歧与AC判断。讨论窗口官方现为Nov5-18，不能等待全部昂贵训练后才回复。
- baseline重排：PODS继续；新增优先group norm top50%(2/4)与GRPO+DS，再考虑PCGrad per-unit适配，CAGrad优先引用解释。理由是R1明确问norm median和DS，而PCGrad/CAGrad仅一般性比较；groupwise mask、tie/零梯度、gradient定义及额外采样预算都需披露。PODS m3/7B全矩阵不应挤占核心证据。
- 核心有效性：组内所有梯度反号时DTV/LOO内积不变，说明DPO minority-noise论证不能不经验证地转移到整组污染GRPO；实际dense rank reversal并非总是整体反号。负advantage不等于无用回答，self/cross corr不能证明clean utility。当前没有投稿正文，不能据评审摘要给出Assumption1的最终形式化证明或认定图表错误成因。
- 建议诊断：固定已有checkpoint、同候选rollouts与噪声、独立clean heldout objective；克隆参数及AdamW moments，比较vanilla/DTV/LOO单步validation loss变化，辅以unit score与独立utility Spearman、kept/drop utility、prompt/seed层不确定性。heldout仅诊断不参与实际filter，不产生训练oracle优势；teacher-forced loss是proxy，不能冒充greedy accuracy。同步统计clean/noisy×advantage符号×correctness和粗难度，直接检验rare correct retention。
- 文献/官方来源：ICLR ReviewerGuidelines、AreaChairGuidelines；shiqiangw/iclr-2027-scores/docs/data/site.json（明确社区采样），paperlist.ai公开表交叉核对；arXiv 2503.14476v1 §3.2、2001.06782v4 §2.3、2110.14048v1 §3.1。PDF为用户整理意见，按内容分析，不把其中的表格数值当已独立审计的论文结果。
- 验证：PDF四页完整阅读和图片检查；静态检查现有group LOO、逐样本梯度/fixed filter接口；git diff --check通过。无新增模型训练或数值结果，主论文/Assumption1精确审计及相关诊断可行性仍待后续核对。

## 2026-11-07 — 确认PODS沿用GSM8K warmup cosine学习率

- 改动范围：无代码改动；仅核对并记录学习率调度，修改`develop.md`。
- 证据：`my_example/train.py:build_optimizer`使用optax.schedules.warmup_cosine_decay_schedule，init_value=0、peak_value=training.learning_rate、end_value=0、warmup_steps=int(warmup_fraction*max_steps)、decay_steps=max_steps。CLI默认warmup_fraction=0.1，PODS正式launcher显式learning-rate=1e-6。
- 正式691更新对应69步warmup，之后cosine衰减至0；1e-6是峰值，不是全程固定值。PODS复用原main/build_optimizer，没有另建或更改调度。smoke/HBM的步数/调度展示不用于推断正式完整run的逐步学习率。
- 验证：静态读取optimizer/config、main的max_steps与PODS launcher；未更改参数或启动训练。

## 2026-11-07 — 建立独立rebuttal逐项方案与图表/benchmark核查记录

- 改动范围：无代码改动；新增根目录`rebuttal.md`并同步本日志，保留已有未提交内容和运行中的PODS，未修改外部DPO仓库。
- 梯度与norm对照：澄清复用的是在线逐completion梯度计算能力，不要求历史完整梯度；区分新baseline、历史mask审计、固定checkpoint重算和真实AdamW诊断各自所需文件。norm top50%检验magnitude-only是否足够，组内2/4是对齐group-DTV的适配建议，不冒充评审已指定scope；ties、policy/full loss、KL、clipping和归一化必须匹配。
- 文献与代码：核对DAPO原文和迁移后的`verl-project/verl-recipe/dapo`核心std组过滤/补满/上限报错代码；规划observed dense reward variance适配，保留原GRPO其他组件，记录额外生成预算。rank reversal保留reward方差，只能说明固定rollout上DS规则不会识别这种污染，不能预言最终性能。阅读作者PCGrad TensorFlow wrapper和CAGrad multi-task RL求解实现，记录per-completion适配、随机顺序/零范数、KL及solver/rescaling风险，暂不实现。
- 固定checkpoint诊断：先1个中期checkpoint、8个固定候选batch与64–128个clean heldout；三方法从相同参数/AdamW moments/schedule临时一步后恢复，报告paired clean NLL utility。teacher-forced NLL和unit first-order alignment均明确是proxy；没有optimizer不能宣称历史AdamW等价；按块和单模型管理HBM，未开展测试。
- DPO证据：当前yaml周期val为train_prefs hash划分eval，offlineTest默认test_prefs且可环境覆盖；绘图按同seed相减并插值后求均值。重算本地rawCSV clean step110：Vanilla .6164801121、DTV .6195895553、LOO .6133706450，后两相对Vanilla约+/- .00310945；配置max115但曲线末110，实际投稿图表的run/split/checkpoint仍需manifest逐项核对，未认定最终错误原因。
- 三额外benchmark：当前主表代码列LiveBench-IF、RB2 Precise IF、IFBench prompt-strict。前者仅IF category，RB2该列是PreciseIF子集的给定回答隐式reward排序、非多类总分，IFBench是可验证新约束生成泛化；不能一律称“混合任务所以正常下降”。7个百分点代价若核实应承认并收窄generalization表述，任务局部性仅解释框架、不代替独立效用验证。
- 验证命令/结果：只读检索和标准库CSV汇总完成；`git diff --check`通过；本轮仅文档，无CPU/TPU训练或现有代码参数更改。待办：确认median范围、取得投稿图表实际manifest与optimizer归档、另轮批准实现DS/norm/utility probe。

## 2026-11-07 — 澄清三个额外benchmark的数据、checkpoint与指标含义

- 改动范围：无代码改动；补充`rebuttal.md`第7.0节并同步日志。
- 核实：当前三列来自DPO仓库Qwen2.5/UltraFeedback评测器，不是在GSM8K上计算三种分数。LiveBench-IF和IFBench各自加载独立prompt并用run exported_model_path生成新回答；RB2用独立数据集已有候选，actor相对SFT reference的DPO隐式reward排序，仅汇总PreciseIF列。
- checkpoint/归档边界：新评测不更新模型，但导出路径不能单独证明实际最后训练step；入口还可复用legacy/cache，需实际run manifest对上投稿附录，不能把脚本存在当每列重新运行的证据。
- 解释：多题材/多约束、多benchmark汇总、clean/noisy混合是不同概念；生成约束遵循、偏好对accuracy和候选回答ranking不是同一个评测目标。不同objective可以出现不同收益，但这不是已经查明下降原因。
- 验证：只读函数调用链和dataset加载/生成/评分代码，核对三个官方dataset cards；`git diff --check`通过。未启动训练、评测或修改DPO仓库；尚待同作者提供附录表的实际run/模型映射。

## 2026-11-07 — GRPO rebuttal材料/理论诊断设计与独立DS baseline第一版

- 改动范围：新增`GRPO_REBUTTAL_PREPARATION.md`、`my_example/dynamic_sampling.py`、`run_ds_baseline.sh`、`run_ds_baseline_suite.sh`、`test_ds_smoke.sh`、`test_ds_hbm.py`、`tests/my_example/dynamic_sampling_test.py`；`my_example/train.py`仅加9行opt-in factory分支；同步`rebuttal.md`与本日志。未改robust trainer、DTV/LOO/PODS、通用learner、RLTrainingConfig或原CLI；保留原有未提交文档，未启动/中断任何训练。
- 诊断准备：区分norm新baseline无需历史完整梯度、固定checkpoint真实AdamW检查需参数/moments/schedule/配置；规划32候选prompts与64–128独立clean heldout、同候选与同初态单步恢复、NLL utility及unit first-order proxy输出。需投稿理论原文核对精确Assumption，未假装完成正式定理审计；norm/fixed-ckpt/PCGrad/CAGrad本轮均未实现。
- 理论解释：L-smooth界要求相对于独立clean梯度的alignment和步长条件；引入reference误差项解释内部正内积为何不是无条件clean utility保证。PCGrad/CAGrad与DS分别是gradient manipulation与reward-group选择；组内completion作为task属于适配，不能直接套原多任务理论。
- DS实现：依据DAPO§3.2与维护者`verl-project/verl-recipe`commit`0a9360bb366d8bd71e26fb86da1acf077da9e6d9` std>0过滤/补满/cap机制，在原观察dense reward（含rank reversal）上筛完整组。固定4×4块顺序生成，够4个有效组才入队更新；保留其原answers/advantages/ref-old-logps，超额eligible组按源顺序舍弃，补采样不更新actor，不重新rollout入选组。只循环train分区、固定691update预算；不假称token预算与vanilla相同。
- 工程/输出：不同候选块token长度按prompt-left/completion-right padding且mask/logps补零；每组记录observed rewards/eligible/selected/reason/noise标志和唯一occurrence trajectory IDs；metadata、summary、TB、原pre/post eval JSON、规范`rebuttal_grpo_gsm8k_ds_seed..._mismatch..._timestamp`目录。cap默认20仅安全上限，仍不足即失败无partial update；明确prepared counts不是完成更新。自动resume暂不支持，拒绝旧selection/恢复step，防止候选cursor和rollout RNG不一致。
- TPU管理：新launcher/smoke/HBM均限制当前worker为logical process0/4local chips；HBM脚本一次真实更新+两次256/768满长度强制两轮refill，要求可测5%峰值余量。该测试只在空闲worker执行；尚未服务器验证，不宣称无OOM或正式ready。
- 本地验证：`JAX_PLATFORMS=cpu /tmp/dtv-rebuttal-venv/bin/python -m unittest discover -s tests/my_example -p 'dynamic_sampling*test.py'`20项通过；含真实CPU JAX/Flax gather/padding、factory不启用/clean/mismatch/互斥、生产污染函数混合池、完整refill/原advantage对齐/cap与partial queue保护。bash -n、Python py_compile、suite五seed dry-run、git diff --check通过。
- 回归边界：bundled轻量Python下PODS13项中11通过/2框架项skip、alignment37项中35通过/2autodiff项skip；本地不完整JAX环境尝试完整PODS/alignment时因metrax缺失等导入依赖失败，未将其当代码通过或修改环境/依赖来掩盖。完整训练框架回归与真实TPU/HBM等待用户服务器执行。
- 待办：取得checkpoint/optimizer目录清单及投稿理论页；用户确认norm median的group/batch范围；服务器CPU回归、clean/mismatch DS smoke和满长度HBM通过后再先跑seed5，不直接铺五seeds；PCGrad/CAGrad仍先设计/引用，不能用新增baseline代替Assumption的独立效用检验。

## 2026-11-07 — 规划ziao1 worker0到worker1的PODS代码同步与SHA256校验

- 改动范围：无代码改动；仅提供用户手动执行的同步/校验命令并记录本日志，未访问远端、同步实际文件或启动训练。
- 用户状态：报告PODS seed5已完成且post低于pre，尚未读取实际结果；不据单seed更改冻结参数或丢弃结果。剩余seed为0/13/21/42，待worker1代码与环境检查完成后再给启动命令。
- 同步方案：以服务器worker0当前工作树为准（包括未提交、非ignored源文件），打包源代码/配置与逐文件SHA256清单，使用gcloud指定node-v5p-16-ziao1、us-central1-a、worker1传输；不依赖worker1 git。排除.git、环境、data、logs/checkpoint/model等结果和.env，避免覆盖训练产物或泄露token。worker1先查空闲及sudo能力，覆盖同名代码时保留编号备份；只修正本次文件及logs目录所有权，不对整个项目递归chown。
- 校验与边界：worker1先sha256sum -c逐文件验收，再比较manifest摘要；该校验不代表venv/data/.env一致，另做不打印token的可读性检查和pip freeze摘要。未删除worker1额外文件、不承诺目录完全镜像，未运行JAX设备初始化，以免影响其他worker。
- 验证：只读核对PODS正式launcher/5seed suite及Google官方ssh/scp的--worker/--internal-ip语义，git diff --check通过。远端传输、权限、SHA和环境结果待用户执行反馈。

## 2026-11-07 — 确认ziao1 worker1可启动PODS剩余四seeds

- 改动范围：无代码改动；只读取用户回传日志并提供nohup命令，记录本日志，未代用户在远端启动任务。
- 回传证据：worker1为sa_109738781960981123169，pip check无冲突；PODS13项CPU测试全部OK、无skip；根盘可用51GB。代码SHA同步成功由用户报告，本附件未重复展示SHA输出，未把pip check当完整包版本等价证明。
- 命令范围：仅ziao1 worker1顺序执行seeds0/13/21/42、mismatch0.2、n4/m2，与已完成seed5同配置，不重跑seed5、不同时并行四个seed，不启动clean或DS。显式当前worker logical process0/4local chips；清理CPU测试与run-root覆盖、DS opt-in残留，保留原评测/优化器配置。
- 安全与结果：先检测worker1无相关训练、.env可读及train/test目录存在，再nohup并保存PID/总日志；目录沿原rebuttal_grpo_gsm8k_pods_seed..._mismatch..._timestamp规范。51GB为当前可用量，不保证任意累计checkpoint策略均足够；建议训练期间观察空间。FutureWarning非当前依赖错误，勿临时升级Python改变冻结环境。
- 验证：静态核查当前suite/单run脚本的seeds、mismatch、keep-count、退出失败停止与输出命名；git diff --check通过。本轮未运行CPU/TPU训练或改动超参数。

## 2026-11-07 — 修复DS HBM夹具首阶段reward常数导致的refill失败

- 改动文件：`my_example/test_ds_hbm.py`、`tests/my_example/dynamic_sampling_test.py`、`GRPO_REBUTTAL_PREPARATION.md`、`rebuttal.md`、本日志。只改测试与说明；生产`dynamic_sampling.py`、reward_rank_noise、train factory/launcher、cap20、RLTrainingConfig与冻结超参数均未修改。
- 回传证据：用户`ds_smoke.Foym56/mismatch0.2`真实训练、模型导出、eval JSON结构PASS，后续HBM在第一次actor update前报`0/4 eligible groups after 20 batches`。不是OOM、不是export失败；skipped_samples缺tag正常，因为DS是组准备层过滤。原HBM四道raw简单题循环，组内reward一直无差异；受控reward仅在第一update后安装，无法解除第一batch准备阶段的夹具启动失败。不能未经reward记录认定全错或reward全0。
- 修复：新`make_hbm_batch`用正式prompt模板；`controlled_hbm_rewards`在整个测试的三个阶段从开始安装（仅mock上下文、不会进入生产）。每候选batch两组std>0/两组常数，首阶段真实生成、后两阶段合成256/768满长度，均经过生产rank reversal/selector/advantage/refill/actor更新。report准确标注real-generation-controlled-reward，不将HBM通过误当生产correctness reward验证。
- 加强验收：`validate_hbm_selection`要求三阶段名字/累计rounds2,4,6、24生成组/12入选组、每update八生成/四入选/四常数拒绝以及selected正std，防止只查最终更新数漏掉refill覆盖。保留cap失败安全行为，不通过增大上限或放行无信号组掩盖问题。
- 验证命令与结果：`JAX_PLATFORMS=cpu /tmp/dtv-rebuttal-venv/bin/python -m unittest discover -s tests/my_example -p 'dynamic_sampling*test.py'`23项全部通过；新增相同答案、真实prompt模板、污染后方差规则、HBM精确两轮fill和报告负例测试。py_compile、git diff --check通过。
- 风险/待办：本机无TPU，修复后HBM内存余量未验证；已通过的完整smoke无需为此测试改动重跑，可在空闲worker单独重试HBM并使用新report目录。正式DS仍可能在真实候选长期无有效组时触发cap，未更改该科学/安全边界；不影响PODS既有seed结果或运行中的任务。

## 2026-11-07 — 确认服务器DS HBM通过与当前实现范围

- 改动范围：无代码改动；只读核对HBM通过逻辑，更新`GRPO_REBUTTAL_PREPARATION.md`与本日志；未启动训练。
- 用户回传：23项测试OK；`ds_hbm_retry.Du03qd/report/hbm_report.json`打印PASS。按当前脚本严格条件，完成单process/四localTPU设备、三次actor update、各两轮refill和默认每设备至少5%实测峰值余量；具体报告数据未贴出，不编造内存数值或保证未来所有峰值。3/691来自测试stop3、LR schedule保持691，不是正式训练被截断。
- 方法范围：本轮仅新增GRPO+DS（非完整DAPO）；PCGrad/CAGrad未实现，norm trainer与fixed-checkpoint诊断仍为设计。PODS与LearnAlign/GradAlign是先前已有baseline，不能称仓库只有DS。
- 下一步：无需重跑已通过smoke，建议补看report简版配置/拓扑/各阶段min headroom及磁盘后先正式DS单seed；真实reward长期常数组仍会按原cap20停止，受控HBM通过不等于验证所有正式采样轨迹。
- 验证：静态核对test_ds_hbm.py的PASS gating与实现清单；git diff --check通过。无新增CPU/TPU执行或参数更改。

## 2026-11-07 — 记录DS实际HBM余量并准备正式seed5单run

- 改动范围：无代码改动；更新准备文档及本日志，提供当前空闲worker0的nohup命令，未远程代启动训练。
- 用户回传：单process0、global/local均4个TPU设备；prompts4、generations4、selected_groups4、beta.08、256/768压力长度；三阶段报告minimum headroom均97.04%，passed/headroom_verified均True。仅作为该压力测试的内存计数结果，不保证整轮所有allocator/编译峰值。根盘剩19GB。
- 启动范围：仅DS mismatch0.2 seed5、cap20、原4×4/691步及pre/post1319评测，不修改LR/KL或使用test fixture受控reward；清除CPU测试、PODS与临时目录覆盖残留，并先检查当前worker无其他相关任务。不影响worker1的PODS四seed作业。
- 解释边界：HBM配置candidate_batches_per_update2、受控reward与测试保留率不是正式DS固定设定；正式按真实observed dense reward过滤并动态补满4组，日志selection记录实际额外生成预算。19GB只先安排一seed并监测空间，不承诺多seed磁盘够用、不自动清理结果。
- 验证：静态核查DS suite/单run launcher的参数、命名、独立worker拓扑与正式reward路径；git diff --check通过。本轮未重跑测试或改动训练代码。

## 2026-11-08 — 仅分析norm top50与固定checkpoint utility实现，待用户批准

- 改动范围：无代码改动；用户明确要求先分析、批准后实现，本轮只记录本日志。保留已有未提交文档，不修改trainer/launcher或启动任何任务。
- 接口核查：FixedFilterTrainer已有逐样本full-loss vmap、group/batch mask与masked-mean更新；GRPOLearner通过with_policy_score_loss_fn自动提供beta0的打分loss。norm建议新增独立NormTopKTrainer实现该接口，policy-only打分、full-loss更新，对齐当前group DTV/LOO；不改原fixed filter/DTV/robust逻辑，cluster仅未来opt-in分支。group4取2默认，batch16取8可支持但正式scope需预先固定；随机ties加index最终键，NaN失败、全零组仍按top50规则并单独记录。不用哈希投影、不重算入选advantages或refill。
- 重要纠正：实际读取tunix/sft/checkpoint_manager.py，save签名只接收model并保存model_params/custom metadata；peft_trainer也未传optimizer。因此当前默认历史checkpoint不含AdamW moments/count，不应继续把“有完整actor目录就能恢复真实AdamW”当既定事实。需核查原run版本及是否另有快照；无额外保存时，采用明确标注的fixed-parameter first-order/SGD或标准化方向probe，不伪称历史AdamW一步重放。
- utility建议：1个非零LR中期checkpoint，8批4prompts×4completions共32prompt；独立64–128clean heldout，按prompt哈希去重且不借test。共同候选只生成一次，冻结tokens/masks/rewards/advantages/old-ref logps，统一policy打分及full-loss update方向。主表unit clean-gradient alignment与保留/删除效用，补固定规则的临时单步NLL变化；plain SGD/等范数方向probe和真实AdamW严格区分，有限步长先做数值分辨率预检，不能根据有利结果事后挑步长。
- clean objective细节：现有data.py只保留最终numeric answer，若要合理的teacher-forced推理NLL，诊断应额外读原TFDS参考推导+####final answer套模板，不改训练loader；明确NLL proxy不是greedy accuracy，截断和输出mask计数需记录。
- 验证/待办：只读核查接口、checkpoint保存恢复、policy/full-mask与policy-only-mask差异；git diff --check通过。下一步需用户批准scope/诊断口径，提供实际DTV/LOO run配置、中期ckpt路径/目录清单及对应代码版本、数据路径与投稿Assumption原文；本轮未实现两项代码、未给出实验性能预测。

## 2026-11-08 — 记录norm设计获同意但暂停开发，细化R1数字化回应

- 改动范围：无代码改动；用户明确同意norm设计但暂不实施，更新`GRPO_REBUTTAL_PREPARATION.md`与本日志，保留其他已有工作树修改，无训练/诊断启动。
- norm状态：group top2/4、相同policy-score/full-update、原4条advantage不重算、确定ties/零组记录、梯度树norm无哈希；记录为设计同意而非立即编码授权。
- R1验证设计：以共同固定checkpoint与独立clean heldout为基础，输出方法级score–utility rho/kept useful fraction/rare-correct drop/U表，以及actual conflict的正utility比例和有用negative-A/rare-correct额外删除计数，不要求新图。标明NLL/一阶效用proxy、cap前后mask、分母/零值/相关采样与有限步数值分辨率，未伪造实测数字。
- 条件解释：仅在用户补充正式Assumption原文后才能精确核对；先给reference误差margin的条件性说明，强调多数clean计数不等于gradient mean可信、GRPO共享advantage使LOO并不独立。纠正准备文档残留的默认AdamW恢复表述：当前checkpoint仅模型，无额外快照不能重放历史moments。
- 事前选择：独立warmup validation配对probe可作为另行验证的选择协议，但它增加validation成本；不能声称该整个选择流程validation-free。若不开发选择器，应诚实给条件/机制/限制，不按test或self/cross大小事后宣称确定赢家。
- 完成范围：用户报告PODS和DS各至少一seed完成，区分方法实现/单seed结果与尚未确认补齐的五seed clean/mismatch矩阵；DS不等于完整DAPO。
- 验证：只读核对既有准备文档及当前工作树，git diff --check通过。待用户提供Assumption1/定理原文、实际checkpoint/run配置与selection字段样例，尚未新增audit或norm代码。

## 2026-11-08 — 完整阅读投稿并逐条规划R1回复

- 改动范围：无代码改动；新增`REBUTTAL_R1_RESPONSE_PLAN.md`，同步`rebuttal.md`、`GRPO_REBUTTAL_PREPARATION.md`与本日志。保留已有其他任务的未提交记录；norm/audit继续暂停，未运行或中断训练。
- PDF证据：完整提取用户`/Users/jason/Downloads/DTV_ICLR2027.pdf`22页文本，分段核对完整相关页面，用pdftoppm渲染并目视p3/p5；明确Assumption1是定性局部条件，未见正式定理/证明，先前原稿缺失待办已补齐。核对表1/2/3/8和附录E/F，识别Fig2 test/validation命名需按实际run对账。
- 数值核查：Decimal重算表1 DTV−Vanilla clean6.55pp/mismatch6.82pp，DTV−Learn4.69/5.50pp、−Grad6.07/6.38pp、−LOO.67/1.79pp；未从mean/std伪造paired p-value。Vanilla较pretrained仅1.05/.08pp，Random/Reward多条件高方差、AIME单seed及Table8负迁移均需边界说明，不把明显gain认定无效，也不因gain大回避baseline充分性。
- 理论与样本解释：用3clean梯度+1、1坏梯度-4的25%反例及80/20混合期望反例说明数量多数不保证方向多数/长期clean收敛；GRPO组相关/整组污染使全局80%clean不能替代组内reference可靠。少量误删可以是取舍，但须量化rare-correct及有用negative-A代价；负reward/advantage/alignment不混淆。
- 文献核对：DAPO四组件+移除KL，当前DS仅隔离sampling而非JAX做不了整算法；核对Zhu等NeurIPS2025《The Surprising Effectiveness of Negative Reinforcement in LLM Reasoning》官方摘要，未从其结果推断DTV必然误删。
- 回复产物：R1 W1–W5/Q1–Q5逐项状态、英文骨架和数字验收；PODS/DS实现/单seed完成与完整矩阵区分，PC/CAG仅设计，norm同意但暂停。独立utility两表、事前选择若用validation要披露额外成本；不将内部corr或test赢家当证明。记录投稿abstract/Assumption/表1caption/图2/LOO默认风险语句及AI-use声明应按实际情况由作者核查。
- 验证命令/结果：PDF提取/渲染、Decimal表格计算、一手web来源核查完成；git diff --check通过。无代码测试或新增实验数值；下一步等待用户确认诊断/修稿优先项，不擅自开发。


## 2026-11-08 — 新服务器仓库备份与个人 checkout 准备

- 改动范围：无代码改动；仅更新 `develop.md`，提供远端手动备份与个人目录 clone 方案，未连接或修改服务器。
- 修改文件列表：`develop.md`。
- 核查：本地 `git remote -v` 为 `git@github.com:JoSaitama/tunix.git`；`git status --short` 显示已有准备文档/日志改动及未跟踪分析文档，均保留。`rg` 检索当前 my_example/tunix/rl 的 flip 入口，未据此确认负 DTV flip 训练实现。
- 验证命令与结果：本地只读 git/rg 与 `git diff --check -- develop.md`；远端 tar、校验、clone 尚未执行，待用户回传。
- 风险/待办：远端目录属于另一用户；safe.directory 只解决 Git 信任，不赋予写权限。建议停止对源目录的写入后完整 tar（含 .git/ignored/venv）并比对，再在用户自己的 home clone；原目录不覆盖、不递归 chown。归档不包含符号链接指向的外部数据，恢复原 owner 可能需要管理员权限；venv 可能含绝对路径，应独立准备环境。后续确认远端分支/commit、硬件环境与 DTV<0 flip 的精确定义再启动 GSM8K。


## 2026-11-08 — 新服务器备份因磁盘不足失败后的处理

- 改动范围：无代码改动；仅更新 `develop.md`，提供服务器上清理指定失败归档与只读空间诊断命令，未远程执行删除或替换。
- 修改文件列表：`develop.md`。
- 用户回传：当前已切换 lhf 账号；原仓库 origin 为 yangziao56/tunix，my-changes 分支有 tracked 修改与 untracked 源码/数据/结果；根盘输出仅剩 2.2G，用户另称剩余 8.8GB，以重新 df 为准。tar 写入失败，未完成比对或 checksum，不能作为有效备份。
- 方案：仅清理日志中明确失败的 repo_backups/tunix_20261108_003620/repo.tar，保留其状态与 patch；检查 df、du、挂载点，之后确定原目录代码备份/替换方案。不得将仅保存 tracked diff 视为完整备份，不直接 reset/clean，不改原 remote 或训练配置。
- 验证命令与结果：`git diff --check -- develop.md` 通过；远端清理、空间诊断与替换均待用户执行。
- 风险/待办：完整可恢复备份需有足够容量或外部存储；原目录保留环境/数据可避免重复占用，但仍需保护未跟踪代码/结果及核对 flip 实现。


## 2026-11-08 — TPU runtime 日志 truncate 范围说明

- 改动范围：无代码改动；仅更新 `develop.md`，解释用户所列普通日志、软链接和系统临时目录的清理边界。
- 修改文件列表：`develop.md`。
- 结论：两个 25010176 字节的 INFO/WARNING 文件合计约 47.7MiB，可在不需要历史诊断内容时精确 truncate；不操作 main.INFO/main.WARNING 软链接、当前小日志或系统/SSH 临时目录，不将这次清理视为解决 GB 级空间问题。
- 验证命令与结果：按用户提供的文件类型与大小核算；`git diff --check -- develop.md` 通过。未连接服务器或执行 truncate。
- 风险/待办：truncate 不可恢复地删除日志内容，服务仍可能持有文件并继续写入；文件属于 tpu-runtime，可能需 sudo。清理后用 df/du 核对实际空间。


## 2026-11-08 — 核查 GSM8K 负 DTV / DTV-LOO flip 支持情况

- 改动范围：无代码改动；只读检查现有 trainer 与脚本，更新 `develop.md`。
- 修改文件列表：`develop.md`。
- 结论：当前本地 SelfInfTrainer 通过 scores>=dot_threshold 的布尔 mask 聚合；SelfInfLooTrainer 通过零阈值加最低保留比例生成 mask（可能保留负分），均未实现负分 sample 梯度取反。policy-score 与 policy-only 子类同样是过滤而非 flip。搜索到的 DPO preference flip 与 GSM8K DTV 无关。不能据本地代码断言远端未提交版本完全相同。
- 验证命令与结果：`rg -n -i flip tunix my_example tests --glob '*.py' --glob '*.sh'` 与 trainer 源码静态核查完成；`git diff --check -- develop.md` 通过；未执行训练。
- 风险/待办：新增 flip 前需明确评分目标、batch/group 范围及翻转 policy 梯度还是完整梯度（后者也翻转 KL）；严格 score<0 取 -1，否则 +1，按原样本数归一化，不能沿用 mask.sum 分母。advantage 取反经 PPO clipping 不应直接视为已算梯度取反的等价操作；尚未实现或远端验证。


## 2026-11-08 — 明确 DTV flip 沿用对应 mask 的梯度作用范围

- 改动范围：无代码改动；仅更新 `develop.md`，回应用户实验定义澄清。
- 修改文件列表：`develop.md`。
- 用户明确：按原 DTV / DTV-LOO gradient alignment 打分，原方法 mask 什么梯度分量，新方法就 flip 同一分量，不另行改成 policy-only。普通与 policy-score/full-update 变体原本 mask 完整梯度，故对应 flip 也作用完整梯度；只有显式 policy-only 变体才保持 KL 不变。
- 数学约定：对原始 score<0 的 sample 使用 -1，否则 +1；评分范围和目标保持对应原方法，取反后按原样本数平均。按用户先前严格负分定义，不让 LOO minimum-retention cap 豁免负分 flip；区别于复用 post-cap 最终 mask 选择样本。
- 验证命令与结果：只读核对 self_inf_loo_policy_trainer.py 与 rl_cluster.py factory，以及前轮已读聚合实现；`git diff --check -- develop.md` 通过。未改 trainer 或启动实验。
- 风险/待办：flip 分支仍未实现；非有限 score 处理与对应运行入口需在实施时明确验证。


## 2026-11-08 — 新增 dtv-flip 完整梯度实验分支（实施中）

- 改动范围：新增独立 DTVFlipTrainer、rl_cluster opt-in 分支和 run_dtv_flip.sh；普通 DTV / 严格 DTV-LOO，batch/group 范围均支持。原始 score<0 时完整 sample 梯度乘 -1，否则 +1，按 N 平均，KL 与 policy 同时翻转，不使用 LOO retention cap。
- 修改文件列表：`tunix/rl/dtv_flip_trainer.py`、`tunix/rl/rl_cluster.py`、`my_example/run_dtv_flip.sh`、`develop.md`；测试/说明随后补齐。原 baseline 脚本、RobustTrainer、RLTrainingConfig、原 CLI 及原过滤 trainer 均未改。
- 验证命令与结果：初始普通 trainer import 在本机因缺 metrax 失败；计划真实 CPU JAX/Flax 的隔离测试及 shell/静态检查，结果后补。
- 风险/待办：未在 TPU 或新服务器运行；非有限分数主动报错，group 不完整主动报错；launcher 留存逐 sample 分数/权重供核对。尚未推送。

- 测试补充：新增 `tests/rl/dtv_flip_trainer_test.py`，覆盖评分与旧 trainer 一致性、full loss/含 KL 更新、JIT、无 aux、全负 LOO、零分、归一化、group 隔离、非有限分数拒绝、环境互斥、生产 factory 路由、LoRA、decision JSONL 和 launcher 转发/失败退出。初轮 13 项中 12 通过，factory 测试 sentinel 用字符串导致缺 __name__，已修正测试夹具；生产算法未因此改动。

- 中间验证：16 项隔离 CPU JAX/Flax 测试全部通过。追加多设备 sharded JIT 测试，并将非有限检查 callback 设为 unordered 以兼容多设备 SPMD（不改变 flip 数学定义）。额外 ruff 全规则检查提示新文件导入风格、测试 exec/subprocess、dict 风格，后续只按项目现有两空格/Google 风格整理并检查语法与 F 级错误，不据此宣称全规则 lint 通过。

- 文档补充：新增 `docs/dtv_flip.md`，列出四种评分/scope 组合、完整梯度定义、日志核验、独立 checkpoint 路径、环境互斥及隔离测试边界。同步收紧非有限测试为检查明确异常消息。

- 最终验证：`XLA_FLAGS=--xla_force_host_platform_device_count=4 TUNIX_FLIP_TEST_ISOLATED=1 JAX_PLATFORMS=cpu /tmp/dtv-rebuttal-venv/bin/python -m unittest discover -s tests/rl -p dtv_flip_trainer_test.py` 17 项全部通过，无 skip，含真实四 CPU 设备 sharded JIT/Optax 更新。预期的 NaN/Inf 负例触发 callback 错误日志但测试按明确异常消息通过。
- 静态验证：`bash -n my_example/run_dtv_flip.sh`、新 trainer/factory/test 的 `python3 -m py_compile`、新增 Python 的 `ruff check --select E9,F`、`git diff --check` 全部通过。protected 文件（RobustTrainer、原 DTV/LOO trainers、config.py、run_grpo_gemma.sh）git diff 为空；rl_cluster.py 仅新增 opt-in 分支，未改 RLTrainingConfig。
- 最终文件列表：`tunix/rl/dtv_flip_trainer.py`、`tunix/rl/rl_cluster.py`、`my_example/run_dtv_flip.sh`、`tests/rl/dtv_flip_trainer_test.py`、`docs/dtv_flip.md`、`develop.md`。保留已有用户准备文档与未跟踪分析文档，不纳入本次功能改动。
- 未验证范围：本机普通完整框架 import 缺 metrax，隔离测试只替换基类 import（以及 factory 测试中的依赖 sentinel），不是全框架/TPU 通过。未执行服务器训练、checkpoint restore 或远程同步/push；服务器安装依赖后须执行非隔离测试并跑实际 GSM8K。


## 2026-11-08 — 推送前本地仓库检查与命令准备

- 改动范围：无代码改动；仅更新 `develop.md`，检查工作树并提供用户手动提交/推送命令，未代执行 git add/commit/push。
- 修改文件列表：`develop.md`。
- 检查结果：当前分支 `for_GRPO_8kBaseline`，HEAD `7285578`，origin 为 `git@github.com:JoSaitama/tunix.git`；与本地缓存的 origin 同名分支一致，未 fetch 验证实时远端。当前无已暂存文件。dtv-flip 由 4 个新增文件、rl_cluster.py 的 15 行新增分支和 develop.md 构成；launcher 具有执行权限。
- 提交范围：显式 add dtv_flip_trainer.py、rl_cluster.py、run_dtv_flip.sh、dtv_flip_trainer_test.py、docs/dtv_flip.md、develop.md。保留但不提交已有 GRPO_REBUTTAL_PREPARATION.md 与 REBUTTAL_REVIEW_ANALYSIS_20261107.md 改动；develop.md 包含先前日志，会随整个日志文件一起提交。
- 验证命令与结果：git status/remote/branch/log/diff、`git diff --check` 通过；本轮无算法改动，不重复上一轮已通过的 17 项 CPU 隔离测试。
- 风险/待办：远端若前进，普通 push 将拒绝；不使用 force，需先检查并协调提交。尚未服务器同步或完整 TPU 验证。


## 2026-11-08 — 准备 Project_8k 整目录服务器间同步命令

- 改动范围：无代码改动；仅更新 `develop.md`，提供用户手动 rsync 命令，未连接服务器或执行同步。
- 修改文件列表：`develop.md`。
- 用户指定源：t1v-n-a9c72b46-w-0 上 /home/jason_chia925_gmail_com/Project_8k；目标：t1v-n-d0f559df-w-0 上 /home/lhf_hongfu_gmail_com/Project_8k。源代码为用户报告已拉取最新，未远程核实 commit。
- 方案：源机先 du、SSH 检查目标 df 与 rsync；再 rsync -a --no-owner --no-group --partial --info=progress2 --stats，包含隐藏文件/.git/目录内环境及数据，不使用 --delete、不打包、不覆盖目标 ~/tunix。末尾以 checksum dry-run 核对，允许单独目录时间元数据差异；源数据写入期间不承诺一致快照。
- 验证命令与结果：仅静态核对 rsync 源路径末尾无斜杠与目标父目录路径语义，`git diff --check -- develop.md` 通过；实际 SSH/DNS/认证、空间和同步结果待用户执行。
- 风险/待办：目标先前空间紧张，完整复制仍需对应可用空间；主机名可能需换内网 IP，源用户需能 SSH 为目标 lhf。符号链接保留但不复制外部指向内容；复制的 venv 可能含源机绝对路径，启动训练前需核查。


## 2026-11-08 — 排查服务器间 rsync 的 SSH 公钥认证失败

- 改动范围：无代码改动；仅更新 `develop.md`，提供专用传输密钥与目标账号追加公钥的手动命令，未远程改 SSH 配置。
- 修改文件列表：`develop.md`。
- 用户证据：目标 hostname 成功解析到 10.128.0.20，SSH host key 已接受；失败为 lhf 账号 `Permission denied (publickey)`，不是 DNS/hosts 配置问题。
- 方案：源账号生成或复用独立 dtv_transfer Ed25519 key，仅复制 .pub 到目标 lhf 的 authorized_keys（追加，不覆盖）；修正 .ssh/authorized_keys 权限后，显式 IdentityFile 与 IdentitiesOnly 测试登录，再用同一 key rsync。
- 验证命令与结果：参考 Google Cloud 官方 SSH troubleshooting / OS Login 文档，确认 Google 账号密钥、OS Login/IAM 与本地 SSH 配置均可能影响认证；`git diff --check -- develop.md` 通过。未实际验证密钥安装、SSH 或复制。
- 风险/待办：若仍失败需查有效 sshd 配置/OS Login，不能以关闭认证或禁用 OS Login 解决；目标磁盘空间仍需检查。


## 2026-11-08 — 同步后准备 GSM8K seed5 DTV-flip / LOO-flip 顺序启动命令

- 改动范围：无代码改动；仅更新 `develop.md`，提供用户手动 nohup 队列命令，未连接服务器或启动训练。
- 修改文件列表：`develop.md`。
- 配置依据：核对 run_seeded_full.sh、run_grpo_gemma.sh、config.py 与 seeding.py：accuracy reward、Gemma-3-1B-IT、4 prompts×4 generations、3072 max examples / 0.9 train fraction、1 epoch、LR1e-6、beta.08、prompt256/generation512、完整1319 pre/post评测；seed5 对应 data shuffle47/rollout5。本轮明确假定 clean（noise0）与 batch 范围，不擅自启用 mismatch0.2。
- 命令范围：目标 /home/lhf_hongfu_gmail_com/Project_8k/tunix；优先直接选 .venv_jax081/bin Python，其次 .venv，避免复制 activate 脚本旧绝对路径。单process/四localTPU设定，清除CPU测试及policy/PODS/DS变量；完整依赖的非隔离CPU测试通过并检查TPU后，顺序 dtv batch、dtv-loo batch，各自独立 checkpoints/model/tensorboard/results/exit_code，失败即停，队列日志和PID可查看。
- 验证命令与结果：`bash -n /tmp/run_flip_seed5_review.sh` 通过；静态核对参数、失败退出/路径与现有入口一致；`git diff --check -- develop.md` 通过。服务器代码已同步由用户报告，未实测环境或设备。
- 风险/待办：同步虚拟环境能否运行、完整导入/TPU测试与根盘容量待目标实际执行；本命令不承诺两轮训练checkpoint的磁盘充足，不清理旧数据。my_example/.env 应只放凭据，不能重新覆盖本次方法/seed/noise等变量（原launcher会重载）。
- 2026-11-08（fixed-checkpoint utility实施前澄清）：无代码改动；新增 `docs/fixed_checkpoint_utility_protocol.md`，区分教授的长期期望方向直觉、有限checkpoint局部实证和无条件保证。只读核对 `AGENTS.md`、checkpoint_manager.py、audit_alignment_projection.py、policy DTV/LOO trainers和数据加载；确认当前模型checkpoint不含AdamW moments，独立梯度/SGD-direction probe不需要历史optimizer，不能称真实AdamW重放。协议给出独立clean GRPO surrogate（优先）与gold-answer NLL proxy（可选）的不同口径，32候选/64heldout的初版计划、零梯度与prompt-cluster统计、cap/full-vs-policy分支、参数恢复、单worker/HBM边界及所需run目录清单。训练代码/参数不变，诊断脚本尚未实现，需实际checkpoint结构与run配置接恢复接口；norm开发继续暂停。验证：`git diff --check`（结果在本轮最终核对）；未执行TPU/模型恢复或生成诊断数字。
- 2026-11-08（checkpoint诊断材料二次核查）：无代码改动；更新 `docs/fixed_checkpoint_utility_protocol.md`。检查checkpoint_manager.py、peft_trainer.py、main.py、train.py、config.py、run_seeded_full.sh、run_baseline.sh及alignment launcher，确认原Vanilla/DTV参数在runs而非仅logs；当前默认500步周期/max_to_keep4与close强制末步，LoRA-only参数、metadata可为空，无optimizer/RNG快照。原main有最终参数恢复与merged导出代码，但未实际云端恢复；不保证历史500/691目录仍存在。提供gcloud登录及runs/logs限定只读目录检查，不初始化JAX、不改/删/停训练。诊断脚本需新增，普通一阶/SGD probe不需改原保存；真实历史AdamW重放所需状态无法回填。验证：`git diff --check`通过（本轮）；未执行TPU、云端登录或checkpoint恢复。
- 2026-11-08（GCS历史checkpoint访问澄清）：无代码改动；仅更新 `develop.md`。第一阶段同checkpoint比较Vanilla/DTV/LOO masks与utility，仅需一个共同Vanilla模型，不要求LearnAlign/GradAlign各自checkpoint；额外方法/多训练状态为后续扩展。用户归档前缀为 `gs://node-v5-jason/GRPO_GSM8K/`，说明可在已安装gcloud且有bucket读取权限的Mac/服务器直接用storage ls查看，不需先SSH TPU；ll/普通ls不能直接列gs URL（除非已挂载）。cp必须给源和目的地，当前无需整份下载。核对Google Cloud官方storage ls/cp文档；提供只读顶层及recursive baseline checkpoint元数据定位命令，不代执行认证、下载、云端修改。验证：`git diff --check`通过；实际bucket结构、权限与checkpoint完整性仍未核实。
- 2026-11-08（Mac GCS小范围目录检查命令兼容）：无代码改动；仅更新 `develop.md`。用户已成功列bucket前缀，Mac交互zsh将粘贴的#行视为命令且无rg。后续提供无注释命令，优先只列 `GRPO_GSM8K/clean/` 顶层；若目录多，用系统grep筛baseline，候选run确定后再列该run的actor steps。不安装依赖、不递归整个归档、不下载模型；明确小部分指单个完整checkpoint而非随意部分权重文件。验证：`git diff --check`通过；未直接访问用户GCS或声称找到checkpoint。
- 2026-11-08（选择utility audit的clean/noisy模型状态）：无代码改动；仅更新 `develop.md`。用户列出GCS clean前缀下Vanilla seeds0/5/13/21/42，确认有run目录不等于已确认checkpoint。建议先seed0 clean验证恢复/诊断，再以相同seed且相近step的mismatch20 Vanilla checkpoint扩展；区分模型训练污染条件、audit候选observed reward污染条件、始终clean的独立heldout目标。clean模型上施加候选污染只属固定状态的局部敏感性，不代替受污染训练轨迹证据；不按已知accuracy挑seed/step。提供用户已确认seed0路径的顶层与actor层只读storage ls，不先下载或假设step存在。验证：`git diff --check`通过；未访问GCS、恢复模型或启动训练。
- 2026-11-08（服务器端Vanilla step500诊断输入准备）：无代码改动；仅更新 `develop.md`。用户已在ziao1 worker0确认GCS clean Vanilla seed0 run根含git revision/branch、Python/JAX/pip环境记录、checkpoints/model，actor保留500和691；根盘可用17GB。后续真实模型恢复/计算/HBM测试只在服务器空闲worker执行，不在Mac运行或把目录存在当恢复成功。先storage du汇总step500大小，再选择性复制完整500目录及五个小环境/版本文件到独立utility_audit_inputs，不下载691/merged model/整run，不自动恢复进正式trainer。CLI Python3.10 FutureWarning属于gcloud自身环境，当前ls已成功，不为此改训练venv。验证：核对Google官方storage du/cp命令，`git diff --check`通过；未实际下载、连接TPU或执行诊断，脚本仍未实现。
- 2026-11-08（Vanilla seed0历史commit与68.93MiB checkpoint核对）：无代码改动；更新协议和本日志。用户确认step500结构及占用68.93MiB、旧commit6fba11c8/for_GRPO；本地git cat-file/git show可读，不切branch。确认model.py与当前无diff、LoRA默认64/64；历史parser generation768而当前512、data固定shuffle42且无seeding.py，reward存在环境分支，实际run覆盖仍需历史记录。提供服务器仅下载完整step500与五个已存在版本/环境txt至独立utility_audit_inputs的命令，并用系统Python读JSON元数据/列文件，不import JAX、不触TPU、不把旧目录设正式trainer的checkpoint-root。模型完整性及真实restore尚未验收，不按压缩大小推断rank。验证：只读git核查成功，`git diff --check`通过；无训练/诊断脚本新增或执行。
- 2026-11-08（独立checkpoint恢复自检实现）：新增 `my_example/audit_grpo_checkpoint_restore.py`、`my_example/audit_grpo_checkpoint_restore.sh`、`tests/my_example/fixed_checkpoint_restore_test.py`，同步更新 `docs/fixed_checkpoint_utility_protocol.md` 和本日志。不改原trainer/config/CLI/保存逻辑。metadata模式标准库检查JSON/payload/旧commit/环境差异及完整step源hash；restore模式隔离当前worker，仅加载base+LoRA，用带sharding的target恢复并验tree/shape/dtype/finite、参数digest和源未变，记录恢复阶段内存，没有optimizer/训练/梯度/utility。新增12项服务器标准库测试；本机遵用户要求不执行模型/CPU诊断测试，只做语法与shell静态检查。已知边界：源revision元数据非脏工作树证明、HF backbone历史revision未认证、反传和utility脚本尚未实现、恢复成功不等于其余诊断/HBM通过；真实TPU验收需服务器空闲worker。测试命令及结果在本轮最终核对补充。
- 恢复自检静态验证补充：`bash -n my_example/audit_grpo_checkpoint_restore.sh`、新增两个Python文件的AST语法解析、`git diff --check`均通过；AST确认12项标准库单元测试已定义，但本机未执行（服务器运行待用户反馈）。当前branch为`for_GRPO_8kBaseline`；config/train/main/model、checkpoint_manager、RobustTrainer的本轮git diff为空。未代执行git add/commit/push、服务器pull或任何模型恢复；PASS尚未获得。
- 2026-11-08（R2独立utility澄清与restore dummy-sharding修复）：按PDF技能完整读取同级`ICLR2027.pdf`四页并渲染/视觉核对p2；读取用户附件错误。定位独立restore脚本将LoRA dummy batch2包入fsdp4活跃mesh，失败在Gemma激活分片、尚未读Orbax权重。仅调整 `my_example/audit_grpo_checkpoint_restore.py` 的初始化上下文以匹配正式main（apply_lora调用在外层mesh之外，内部参数重分片不变），不改原model.py、config、训练batch或checkpoint。更新 `tests/my_example/fixed_checkpoint_restore_test.py` 新增静态AST回归，现13项须服务器运行；本机仅AST语法、bash -n、git diff --check。更新协议第8节与rebuttal.md：区分内部r、候选Vanilla实际更新d、外部heldout h；主要证据score/utility与独立finite-step U，cos辅助，增加matched-retention random control、policy/full-KL口径、整组污染结构限制。utility driver仍未实现，恢复/TPU/HBM通过尚未获得。修改文件：以上两个Python、docs/fixed_checkpoint_utility_protocol.md、rebuttal.md、develop.md；保留其他用户已有文档改动。
- 2026-11-08（服务器历史checkpoint恢复PASS确认）：无代码改动；更新协议和本日志。用户回传修复后restore_seed0_step500_20261108_040038报告摘要passed=true/mode=restore/utility_audit_completed=false，确认历史clean Vanilla seed0 step500恢复前置检查通过；未直接读取完整报告或编造headroom/参数维度。无需重训/重下载；后续utility与反传HBM仍未实现/测试，13项单测未见本轮输出不推断通过。保留checkpoint与成功报告，不改训练环境/参数。验证：`git diff --check`通过；本轮无本机模型执行、服务器连接或代码修改。
- 2026-11-08（独立rebuttal utility诊断实现，待服务器验收）：按用户要求新增 `my_example/rebuttal/`，含 `__init__.py`、`audit_grpo_utility.py`、`utility_runtime.py`、`utility_math.py`、`run_utility_audit.sh`、`test_utility_cpu.sh`、`tests/utility_math_test.py`、`tests/utility_jax_test.py`、`README.md`，同步更新协议和本日志。不改现有训练/CLI/config/model/RobustTrainer/checkpoint保存/恢复代码。原GRPO loss/advantage与reward/mismatch链路、固定4x4逐样本AD、原LoRA空间精确FP32内积、group/batch评分/LOO cap、full/policy-only更新区分；独立clean固定rollout surrogate与h保持per-unit/vmap前向形状一致；共享候选、匹配每组保留数random对照、source/数据分区/参数恢复校验、SGD-direction临时probe（不称历史AdamW）、分层/cluster统计及多阶段HBM；不输出全梯度池或模型。代码要求显式reward分支，并记录历史source config/split/HF revision未独立认证；候选污染条件不冒充checkpoint训练条件。测试覆盖数学/反号反例/原loss的CPU toy梯度与KL/原污染advantage链路/独立surrogate小步变化等，本机只做静态检查，全部实际测试依用户要求留服务器。风险：未执行CPU/JAX/TPU，新vmap反传或采样仍可能报兼容性/OOM，恢复PASS不代替utility/HBM；此为局部surrogate实证，不是长期return或定理。最终静态结果见后补。
- Utility最终静态核查补充：新增目录内6个Python文件AST解析、两个shell的`bash -n`、`git diff --check`通过；定义24项服务器测试（20项NumPy/CLI/安全统计，4项原GRPO loss/JAX toy/污染链路），本机未执行任何单元测试、JAX/model或TPU计算。保护文件main/train/config/model、GRPO learner、rl_cluster、RobustTrainer本轮diff为空。补充mean-reference跨候选聚合、日志portable dtype、实际import checkout路径检查，以及无git的同步worker兼容；未代add/commit/push或远程执行。预期输出与所有限制见新目录README，服务器需先CPU/preflight，再空闲worker smoke/HBM；未验证即不启动完整probe。
- 2026-11-08（utility单worker nohup测试队列）：无代码改动；仅更新 `develop.md`。读取用户附件，smoke已完成两个heldout backward，后在statistics的JAX compile_and_load被Ctrl+C中断（KeyboardInterrupt），不是日志已证明的OOM/多worker初始化失败，也不保证后续编译会成功。核对launcher/runtime已有单process四localTPU设置，CPU测试强制JAX_PLATFORMS=cpu。提供当前服务器nohup顺序CPU→preflight→smoke命令，&&失败短路、记录实际exit_code、PID及unbuffered日志，不自动启动HBM/probe，不使用worker-all或触发其他主机；独立物理worker1也用逻辑TASK_ID0。验证：nohup片段仅bash -n静态语法检查，`git diff --check`通过；未执行服务器测试或启动任务、无算法/参数改动。
- 2026-11-08（utility快照别名导致最终参数SHA不一致修复）：用户nohup smoke退出1，最终audit_end校验失败。核对Flax0.12.6官方graphlib与当前代码，确认将nnx.state映射当独立快照存在Variable引用别名缺陷，原逐步numeric equality可能自比较；不能将旧finite-step结果视为有效。新增 `my_example/rebuttal/parameter_snapshot.py`，仅保留复制的不可变array tuple及treedef，每次恢复创建新包装；新增逐probe前后及rollout/AD/end边界的严格path/shape/dtype/bitwise校验、失败差异报告，保留原最终初始SHA校验不放宽阈值。新增roundtrip模式可在实际checkpoint上两次临时扰动/恢复，无数据生成或反传；新增6项服务器CPU回归。修改 `utility_runtime.py`、`audit_grpo_utility.py`、`run_utility_audit.sh`、新snapshot/test、README及协议/本日志。正式trainer/config/model/loss/参数均不改，源权重只读、无旧结果清理，额外HBM一份LoRA数组并记录实际bytes。验证：本机只AST/bash -n/git diff --check，测试留服务器；未声称TPU或新回归已通过。后续先CPU→roundtrip→smoke的单worker nohup队列，成功后再HBM，不重训seed或重下载checkpoint。
- 2026-11-08（失败退出与修复交付复核）：用户回传 exit_code=1 且 ps 无该PID行，确认任务已结束；数值1是退出码，不是仍运行的进程。复核工作区已有未提交snapshot修复及6项新增回归，不覆盖其他准备文档；当前日志没有叶子差异，不能声称已量化漂移或完成服务器根因复现。8个rebuttal Python文件AST、两个shell bash -n、git diff --check通过，未在本机执行JAX/模型/单测。交付显式文件git提交范围及当前worker隔离的nohup CPU→roundtrip→smoke队列，失败短路记录exit_code；不自动启动HBM或正式probe，等待服务器报告。
- 2026-11-08（服务器roundtrip与utility smoke PASS确认）：无代码改动，仅更新本日志。用户回传roundtrip_20261108_061540 execution_passed=true、utility/finite=false（符合恢复专用模式）；smoke_20261108_061613完成heldout8/candidate4 prompts，execution/utility/finite均true，说明该小规模路径已通过逐probe恢复与最终参数校验。未直接读取完整summary/HBM/manifest，不据此声称reference有益、指标支持论文、参数delta可辨识或满长度HBM通过。下一步先获取该run的精简summary及内存报告，再做当前worker隔离的hbm压力测试，之后才扩展正式统计；不升级训练环境或改算法/参数。验证：只读核对默认规模和hbm代码分支，git diff --check通过；无本机/远端新测试执行。
- 2026-11-08（smoke完整摘要复核）：无代码改动，仅更新本日志。用户报告theta0 bitwise恢复、源未变、1process/4localTPU通过，h范数0.3719906且32heldout units中12零advantage；smoke最小可观测峰值余量91.53%，不外推满长度/更大规模保证。五个方法有限步U均为-0.0005533006、仅1batch，CI为null正常但无方法区分证据；须读取既存direction_utility.csv/batch_utility.csv确认kept masks、方向、实际delta与一阶预测。默认eta1e-4/clip0.1给出理想FP32扰动范数至多1e-5、一阶绝对效用至多约3.72e-6（未计参数dtype舍入），实际负值约149倍，提示核查精度/非线性/测量路径，不认定bug或用来证明方法有害。baseline重复差0只覆盖同参数复算，不是扰动后精度保证；现有noise-floor标志不是完整误差界。暂不扩大正式probe，不改环境/算法；先无TPU只读CSV。验证：只读核对mask、probe/clip/预测公式，git diff --check通过；未执行模型或新测试。
- 2026-11-08（smoke五方法相同与负utility解释）：无代码改动，仅更新本日志。用户CSV确认DTV/LOO均保留16/16，与Vanilla和matched随机完全同mask，五方法相同方向/效用属正确对照退化而非筛选bug；不通过挑batch或改阈值制造差异。当前候选full方向对独立h的cos=-0.13557、dot=-0.00875468，为该局部估计的负对齐，不能推出全训练总体结论或普遍assumption成立。实际delta范数9.99996e-6与clip一致，预测U=-5.043e-7、实测U=-5.533e-4约1097倍；未验证有限差分/混合精度一致性前不把实测幅值当方法效用证据，亦不直接归因BF16。建议后续独立诊断复用同tokens、检查heldout自身负梯度/正反向与多步长的Taylor一致性、参数恢复后loss返回基线；若测量有效则诚实保留负结果，以预定更大样本估计局部条件而非追求正数。未实施新诊断或改训练参数；git diff --check通过。
- 2026-11-08（暂停utility，准备ziao1 worker0到worker1的DS代码同步）：无代码改动，仅更新本日志。按上下文假定node-v5p-16-ziao1/us-central1-a，同级Project_8k/tunix；提供worker0打包当前tracked及非ignored未跟踪源码（my_example/tunix/tests/scripts/requirements/pyproject.toml），排除logs/data/环境/凭据/训练产物，SHA256逐文件清单随包。gcloud指定worker1，不依赖目标git；目标暂存目录验包，空闲检查后sudo rsync仅覆盖包中文件，编号备份至暂存目录，不使用--delete，不同步/清理既有logs，不递归chown环境。目标当前代码逐文件SHA检查后对比清单SHA；验证仅覆盖清单文件，不代表环境/数据一致或删除额外旧文件。未实际连接服务器/传输/启动训练，保留utility待查事项。验证：命令片段shell语法静态检查与git diff --check，实际gcloud/sudo/rsync验收待用户执行。
- 2026-11-08（DS同步heredoc被SSH读取的命令修正）：无代码改动，仅更新本日志。用户输出停在第一条mkdir用gcloud ssh后回到提示符、无scp/SHA/PASS，不能判同步成功。上一版bash heredoc中的ssh继承stdin，可能消耗尚未执行的脚本；修正所有gcloud ssh/scp显式stdin=/dev/null，ssh另加-n，并在每步打印进度。恢复命令选择最近已生成的完整code.tar.gz暂存包，核对SHA清单，保留原worker1空闲检测/非交互sudo/源包与安装后逐文件校验/旧代码备份，不重打包、不触logs/环境/训练。先用bash内置read模拟子进程消费heredoc与stdin重定向阻断的微型回归（无SSH/TPU），并检查恢复片段bash -n/git diff --check；实际gcloud认证/传输/目标验证仍待服务器执行，缺完整包时明确停止。
- 2026-11-08（解释tar打包与限定tmp定位范围）：无代码改动，仅更新本日志。说明前一轮git ls-files只列选定代码，tar建source.tar并解包至临时payload生成逐文件SHA256，最终gzip tar为code.tar.gz；source.tar/payload等只属临时传输内容，非logs训练结果。恢复命令的find /tmp maxdepth2仍会进入其他用户systemd/snap私有目录，权限错误配合pipefail使流程在定位包时退出，尚未传输。改用只展开/tmp/grpo_ds_code_sync.*通配的只读ls/test来定位本任务目录，不sudo遍历/tmp、不隐藏无关错误或更改权限。先提供限定目录及code.tar.gz/SHA清单存在性检查，待用户给确切路径再恢复传输，避免再次长脚本。静态shell语法与git diff --check核对；未远程执行、删除或重新打包。
- 2026-11-08（确切暂存路径恢复DS代码传输）：无代码改动，仅更新本日志。用户确认M6Kqfc及bkudBI两个暂存目录均含604K code.tar.gz和33K SHA清单；存在/大小相同不当作内容一致证明。固定选择/tmp/grpo_ds_code_sync.M6Kqfc，分步骤worker0输出清单SHA、gcloud ssh -n创建指定目标临时目录、scp stdin=/dev/null传包，再登录worker1只在该目录解包。目标先查空闲/包内sha，sudo rsync仅覆盖包中文件且备份，不delete、不碰logs/env/data；最后逐文件校验并输出清单SHA供与worker0比对，不自动训练。无新打包/清理/远程执行；本机bash -n及git diff --check通过，实际完成仍需PASS和SHA回传。
- 2026-11-08（worker1代码SHA通过，准备DS剩余四seed）：无代码改动，仅更新本日志。用户回传目标逐文件PASS及清单SHA4b38b030b0181af423133d87e9f945684c8fb02283619a9d5c65777d1ae900d8，确认安装文件匹配传输清单；worker0原SHA未贴，不声称已独立比较两端摘要。只读复核DS suite/launcher，提供worker1 CPU动态采样回归、环境/磁盘/进程检查及nohup顺序0/13/21/42 mismatch.2 cap20；真实4x4/预算/pre-post评测/现有reward分支不改，不混PODS/utility测试目录。队列失败停止并记录退出码，单process四localTPU且物理worker1仍用逻辑TASK_ID0，不触worker0。logs写入权限需检查，仅在失败时提示修复logs目录本身，不递归改历史结果；空间不足不自动删。验证：shell静态bash -n及git diff --check；未运行远端CPU/TPU/训练。
- 2026-11-08（固定checkpoint更换候选数据的统计协议讨论）：无代码改动，仅更新本日志。用户DS四seed已启动，utility恢复讨论：不应因smoke4prompts全保留而挑到有利/分歧batch；建议预先固定同一Vanilla checkpoint、128随机候选prompts/128独立clean heldout、抽样/rollout/noise seeds及分析口径，保留所有batch包括全keep/全零/负效用，并分开报告总体与self-protected conflict条件统计及数量。连续score-vs-independent-gradient utility可在选择一致时仍分析（常数时NA），有限步U先做此前未通过的数值一致性验证再作科学解释；不借新数据规避约1097倍幅值差。只读发现当前select_examples共用rng顺序取candidate与heldout，改变candidate数量会改变heldout抽样流，不保证相同sample_seed冻结heldout；跨规模或clean/noise对照应保存/复用明确IDs与tokens，现有脚本尚无完整回放接口，不假装已支持。clean模型上候选noise.2只称固定状态污染敏感性，不等于噪声训练checkpoint；不自动启动计算或修改代码。验证：核对抽样/build_unit_rows实现及git diff --check，未执行服务器诊断。
- 2026-11-08（utility诊断逐层解释与理想证据口径）：无代码改动，仅更新本日志。用户要求详细说明为何/如何回答reviewer；只读核对协议、README、原GRPO与LOO分母实现。解释同一Vanilla theta0、共同候选PG分数/observed reward、独立clean固定rollout surrogate F与h、逐单元u=dot(h,g)、实际full-loss聚合方向d与临时SGD finite-step U、严格恢复及matched-retention random；内部自洽不当外部有效性。用明确虚构2D例子说明同一self-protected unit在不同外部目标下有益/有害，不能仅由self占优决定DTV/LOO。理想输出为预定样本的score-utility关联、kept/drop与minority风险、相对Vanilla/随机的paired U及不确定性，不编造真实数字、不要求每batch正向或保证GSM8K结论；有限步当前约1097倍差仍待一致性验证，单checkpoint只局部surrogate证据，不是Assumption定理/AdamW重放/accuracy提升或可事前普适选法规则。未改代码/执行测试；git diff --check通过。
- 2026-11-08（reference可靠性与梯度放大机制重新区分）：无代码改动，仅更新本日志。回应用户两个annotations：h确为独立heldout policy loss梯度均值，不是候选group r或筛后d；组内G4与独立多batch平均区分。认可纯SGD、同一r、删负dot并按保留数重均值时DTV范数会放大（S=nr、删除和v，<S,v><0使||S-v||²>||S||²），但内部batch下降/更大范数不等于外部方向更好，KL/AdamW/clipping也不等价放大步长。虚构4梯度两组重复(10,-5)/(-8,6)，r=(1,.5)，内部score7.5/-5；clean h=(0,1)时原r正对齐.5但DTV保留方向外部utility=-5，表明仅reference正对齐也不足以验证单元ranking。建议主证据分reference-h cosine与unit score-vs-dot(h,gi)及保留/删除错误率，更新前完成、无LR；有限步为独立局部counterfactual而非重复最终accuracy，可降为补充但未解决数值差前不作效用结论。逐条携带annotation directive，未改代码或执行模型/远端测试；git diff --check通过。
- 2026-11-08（完整重读三评审并审计utility证据覆盖）：无代码改动；按PDF技能完整读取../ICLR2027.pdf四页、渲染视觉核对p2，记录在docs/fixed_checkpoint_utility_protocol.md第10节及本日志。确认R2肯定GSM8K增益但质疑reference独立性/排名，明确要求fixed-checkpoint separate objective improvement；仅cos/rho是部分回应，不能替代实际数值门槛。审计现有代码h仅以非零判informative、无heldout split稳定性，bootstrap条件于h；source配置未完全确认、候选/heldout共用随机流、无NPZ replay；联合noise×advantage表及norm-only非零子集/reference和paired一阶CI待补，CSV大部分已有。指出old logps full16 forward与per-unit/vmap loss形状不同是有限差分异常需测风险，未认定根因或执行修复。整组同步反号的score不变/u反号是结构局限，实际dense污染不保证严格反号；不能用全池<50%解释组内reference或承诺无val选法。最小路线：固定协议、小样本数值/heldout稳定性门槛，预定128/128主梯度诊断与联合分层，有限步只在门槛通过后；若失败止步并收窄结论，不重复追逐正结果。baseline/scaling/cost/R2 Figure/Table/R3 scope需单独回应。验证：读代码/旧commit，无本机模型/CPU/TPU/远程测试；文档git diff --check通过。
- 2026-11-08（确认后续utility小范围改动与图表checkpoint口径线索）：无代码改动，仅更新本日志。用户确认PODS/DS正在训练、Gradient-norm top50尚未开发；本轮只澄清拟改utility的数据固定/回放、heldout两半稳定性、联合统计及数值一致性前置检查，未获明确实施指令，不改代码或启动任务。生产训练/冻结超参/现有method结果不动，继续保留16回答per-unit AD图，不以batch重分块掩盖数值问题；h分半可在原backward中累计但增加梯度存储须实测HBM，不承诺只需几行或必然消除千倍差。用户提出Figure2可能step110而Table3最终115：记录为待原绘图输入与评测日志确认的线索，未检查DPO代码/结果，不能断言足以解释0.0292差异；需同时核对eval集、metric、baseline/seed平均并统一或标注checkpoint。git diff --check通过，未执行远端或本机模型测试。

## 2026-11-08 — 按批准补齐独立utility v2与局部Assumption1证据

- 改动范围：仅my_example/rebuttal/诊断代码/启动/回归、README、docs/fixed_checkpoint_utility_protocol.md和develop.md；正式main/train/config/model/RLTrainingConfig、原trainer/保存/PODS/DS均不改。保留已有GRPO_REBUTTAL_PREPARATION.md、rebuttal.md及未跟踪评审文档，不纳入此次代码提交。
- 新增utility_data.py：独立permutation抽样流（候选数量不再推进heldout RNG、规模增长保持ID前缀）、固定partition IDs/prompt hash、同theta0/协议/production-source/HF snapshot校验的只读NPZ回放；源/输出禁止重叠、allow_pickle=false、回放源hash前后核对。新档保存prompt strings可按原rank-noise哈希重施候选污染；旧档不含prompt text，仅同污染条件回放。实际旧source配置/历史split未独立认证的警告继续保留，不把cache路径当历史完整认证。
- runtime：保留原4prompts×4responses的vmap AD，不改生产loss/precision/old logps。原heldout backward交替累计h_A/h_B，报告两半cos、对两半的单元/reference效用；新增聚合树不需额外backward但需实测新峰值。新增numerics模式：复用smoke tokens，测full16 old logps-vs-per-unit forward差、零步/恢复后F、预声明正反SELF梯度步长，用实际delta检验预测。默认rtol.1/atol1e-7和10×分辨率门槛，未过不宣称局部finite-step收益，不松绑/搜索有利值；尚未声称约1097倍差已修复。
- 统计：全量主rho和仅gradient norm非零子集、原score+utility非零子集明确敏感性、reference含零mean dot与条件CI、noise-selected/effective×advantage联合率/分母/正确数、一阶paired CI随机重复先batch内平均。assumption_report.json给正/负/跨零/undefined读数与h分半敏感性，不输出普适理论PASS/无val选法规则；有限步自检和method个别一致性分开，raw负结果/空集/零梯度不隐藏。
- 文件列表：修改audit_grpo_utility.py、utility_runtime.py、utility_math.py、run_utility_audit.sh、tests/utility_math_test.py（移除旧unused import）、README；新增utility_data.py、test_utility_v2.sh、tests/utility_data_test.py、utility_evidence_test.py、utility_pipeline_test.py、utility_runtime_v2_test.py；另更新协议和本日志。新增测试覆盖前缀/泄漏/源不变/回放配置/污染与clean隔离、h不等长两半加权、千倍差/不可分辨负例、raw报告与数值gate不混淆、完整score编排与positive-reference坏过滤反例。假runtime输出明确非TPU证据且测试不泄漏env，不用它冒充实际模型验收。
- 验证：本机仅13个Python AST解析、ruff check --select E9,F my_example/rebuttal、三个shell bash -n、git diff --check（最终结果补充）；54项测试已定义，遵用户要求全部实际单元/JAX/model/TPU测试仅服务器跑，本机未执行。未访问云端/代提交推送/中断运行作业。先CPU→只读preflight→旧smoke numerical回放的单worker nohup，exit2含义需读report，不直接排大probe；HBM和预定128/128主score扫描等待服务器小测结果。
- 风险/待办：服务器NNX/JAX/TPU API、真实新峰值及数值门槛尚未验收；heldout非零/两半正cos不等于真方向已知，条件bootstrap不覆盖训练seed与h估计不确定性。Group整组同步反号不变性限制保留，dense反rank不保证严格反号；本诊断不替代norm baseline/PODS/DS、scaling/cost或Figure/Table/R3范围澄清。
- 最终静态结果：13个Python AST、ruff E9/F、三个shell bash -n及nohup队列片段bash -n、git diff --check均通过；54项测试已定义但未运行，未声称CPU/TPU验收。git确认for_GRPO_8kBaseline；tunix/与正式main/train/config/model、run_grpo_gemma、PODS/DS launcher diff为空。新增test_v2启动前检查当前worker现有模型任务，拒绝而不kill；只给空闲worker0的CPU/preflight/numerics回放nohup，固定HF已有snapshot路径避免解析新revision，分清exit0/2与工程异常。未执行git add/commit/push/服务器pull，最终提供用户显式命令；主128/128 score与新HBM等待小测结果，不自动队列启动。
- 2026-11-08（服务器utility v2 numerical gate正常拒绝）：无代码改动，仅更新本日志。用户回传20261108_094332 preflight execution=true、数值模式成功回放heldout2/candidate1批、完成8heldout prompts反传及1e-6/1e-4正反SELF控制，execution=true但numerical_check=false、exit2，无异常traceback/OOM。由于test_v2以set-e顺序到达阶段2，按脚本CPU阶段退出0，但用户未贴完整54项单测输出，不逐项冒称已核查。该结果证明门槛生效且两预声明步长未获认证，不证明Assumption1失败/方法有害或根因是BF16；完整numerical_report尚未提供。下一步只读该run的numerical_report.json、audit_summary的independent_gradient/恢复/源未变及HBM计数，无TPU/重试/升环境/松阈值或大probe；读原始控制数据后再决定有限步诊断能否修复，纯梯度证据与真实loss改善保持区分。git diff --check通过，未执行模型或远程测试。
- 2026-11-08（完整数值报告定位两个独立问题）：无代码改动，仅更新本日志。读取附件047c0e76报告：零步U/delta为0、恢复F差0且theta0逐位恢复/源与replay未变，排除本次快照漂移；eta1e-6真实delta约1e-7而正反U均0，预测3.72e-8小于当前分辨率，不能用来判效用；eta1e-4实际delta约1e-5，沿-h预测+3.72e-6但实测-7.1469e-4，沿+h实测-3.1585e-4，说明该数值路径/步长没有通过一阶解释，不认定唯一原因。相同theta0的full16-vs-per-unit BF16 logps均差.019388、最大1.933105，23.04% token不等且2.618% token在theta0已超importance clip；这是已测的计算路径不一致，不等于证明BF16唯一根因/生产实验无效。h_A/h_B各4prompts、norm.6494/.3724、cos=-.01435近乎正交，8prompts不足以证明外部方向稳定，不能保证扩大样本一定转正。
- 后续建议（尚未实施/需确认）：停止重复当前BF16 finite probe，不靠调阈值/换候选；仅增加一次固定旧tokens的诊断专用FP32且匹配前向/old-policy定义的对照，保留原BF16记录与生产选择，不改冻结训练/重训seed；dtype与dot精度分开处理（查JAX官方precision文档），不能只把最终loss/梯度cast32当全FP32或覆盖旧logps伪称原协议。先8heldout检查新峰值和数值响应，再按预定128 heldout验证稳定性；若预算/验收不允许则明确仅提交梯度对齐代理、不能完整声称R2 finite improvement已完成。只读检查common.compute_per_token_logps、selective_log_softmax与Gemma3默认dtype/attention，未发现足以确诊全部偏差的静态证据；git diff --check通过，未执行模型/服务器或新代码修改。


## 2026-11-08 — 解释 GRPO 四 completion 下过滤/翻转比例的离散性

- 改动范围：无代码改动；只读核查评分、mask、flip、固定比例过滤与样本拼接路径，更新 `develop.md`。
- 修改文件列表：`develop.md`。
- 当前能力：普通 DTV 按阈值过滤无比例上限；LOO filter 的 MIN_KEEP_FRACTION=.9 对其 scope 人口实现最多 floor(.1*N) 过滤；dtv-flip/LOO-flip 目前对全部严格负分取反，无比例 cap。Random/Reward fixed_filter 已有随机取整，提供期望比例，不是每group严格上限。
- 规模核查：默认4prompts×4generations产生16completion，rl_learner按原prompt microbatch边界拆回16样本TrainExample，非每次只有4；group score仍各4独立。额外环境/服务分块需按实际训练日志核验，不混同rollout batch与评分population。
- 数学边界：group4 的硬操作比例仅0/25/50/75/100%，严格最多10%只能0；batch16 最多1（6.25%），40样本可4（10%）。可保留group score但另设batch/累计quota，并从负分候选选择最低分；负分不足不操作正分凑比例。随机取整4*.1=.4会让40%group操作1个，其余0，期望10%，不是每group10%硬上限或有限样本精确10%。
- 验证命令与结果：静态读取 self_inf_loo/fixed_filter/dtv_flip trainers、my_example/train.py、grpo_learner.py、rl_learner.py 与 actor迭代路径；`git diff --check -- develop.md` 通过，未新增比例实现、未调整生成数/训练参数。
- 风险/待办：若需要新增统一cap，须分清score_scope与quota_scope、严格上限与长期期望/累计比例；不要通过把每prompt generation数改10混入GRPO算法与预算变化。


## 2026-11-08 — 建议负分候选下的约10%翻转预算

- 改动范围：无代码改动；仅更新 `develop.md`，解释教授要求的实现方案，未新增cap。
- 修改文件列表：`develop.md`。
- 建议：保留4completion/group与原DTV/LOO评分，用completion累计取整配额。第t批预算 q_t=floor(r*S_t)-floor(r*S_(t-1))，S为已处理completion数；从当前严格负分候选按score升序选 min(q_t,negative_count)，未用名额作废，仅累计取整的小数余量保留。完整梯度按原N平均；不拿正分补额，不重算取反后score。
- 例子：每批16、r=.1的前五批配额1/2/1/2/2；负分充足时80样本翻8个，累计实际翻转<=floor(.1*S)。单批可2/16=12.5%，所以这是累计10%上限，不是每批10%硬上限。负分不足时实际率更低且后续不追补欠额。
- 验证命令与结果：用整数有理数算术核对五批配额与任意前缀累计预算，`git diff --check -- develop.md` 通过；未执行训练或代码修改。
- 风险/待办：实施需稳定tie-break、记录原始负分率/配额/实际翻转率与累计计数；计数随checkpoint恢复，不能用optimizer update step替代实际completion数。若要求每批严格不超过10%，16样本只能翻1个（6.25%），必须与累计上限明确区分。


## 2026-11-08 — 实施 dtv-flip 累计比例配额（默认10%）

- 修改文件：`tunix/rl/dtv_flip_trainer.py`、`my_example/run_dtv_flip.sh`、`develop.md`；测试与文档随后同步。仅改新增flip路径。
- 实现：累计小数余量精确有理数配额、负分升序稳定选取、未用名额作废、完整梯度按N平均；optimizer附加NNX动态计数，避免JIT捕获Python计数常量。默认.1，可用 TUNIX_DTV_FLIP_MAX_FRACTION 配置0到1；1兼容全部负分flip。
- 恢复：custom metadata记录已处理/翻转数与余量、比例及评分配置；新trainer局部覆盖最终checkpoint保存以包含metadata。拒绝从无配额状态的已有checkpoint继续及混用比例/评分配置。
- 验证：待新增测试及既有17项回归；尚未服务器/TPU验证。

- 测试同步：旧17项明确使用ratio1验证旧数学行为；新增累计1/2/1/2/2配额、稳定低分排序、不追补/不翻正分、可变batch每前缀cap、cached JIT计数、多group配额、metadata JSON恢复等价/配置拒绝、final-save metadata与比例校验测试。修改文件加入 `tests/rl/dtv_flip_trainer_test.py`。

- 中间验证：四CPU隔离模式24项全部通过，含cached JIT计数与JSON恢复等价；追加真实生产CheckpointManager/Orbax保存恢复测试（新trainer局部final-save路径），恢复配置额外核对num_generations。

- 文档与核验：更新 `docs/dtv_flip.md` 说明默认10%、累计而非逐batch硬cap、精确比例/不追补规则、配额metadata恢复与旧checkpoint拒绝；新增负分率/本批quota/实际和累计翻转日志。25项四CPU隔离测试已通过，其中实际调用生产CheckpointManager/Orbax完成模型+quota保存恢复；追加launcher自定义0/.2/1与非法比例验证、受cap后的模型数值断言，最终结果待后补。
- 恢复边界：原框架checkpoint只保存模型不保存Optax动量；本次保证配额状态恢复，SGD测试可比对模型轨迹，不宣称Adam动量完整恢复。

- 最终多设备检查补强：将已有sharded JIT测试改为真实四CPU分片输入下连续五批10%配额，核验1/2/1/2/2、80completion计数及模型数值；先前25项全部通过，此项改动后重跑最终套件。

- 最终结果：`XLA_FLAGS=--xla_force_host_platform_device_count=4 TUNIX_FLIP_TEST_ISOLATED=1 JAX_PLATFORMS=cpu /tmp/dtv-rebuttal-venv/bin/python -m unittest discover -s tests/rl -p dtv_flip_trainer_test.py` 25项全部通过，无skip；含真实四设备分片连续配额、cached JIT、LoRA、完整梯度数值、真实Orbax最终保存/恢复及launcher比例转发。NaN/Inf负例的callback错误日志属预期。
- 静态结果：Python py_compile、bash -n、ruff --select E9,F、git diff --check全部通过。保护文件与rl_cluster/config/原launcher无本轮diff。最终功能文件为 `tunix/rl/dtv_flip_trainer.py`、`my_example/run_dtv_flip.sh`、`tests/rl/dtv_flip_trainer_test.py`、`docs/dtv_flip.md`、`develop.md`。
- 已知边界：本机Trainer基类import仍显式隔离以绕过缺metrax，实际JAX/Flax/Optax及生产checkpoint manager/Orbax未替换；完整框架/TPU训练未执行。未提交/push或同步服务器；用户既有rebuttal准备/回复文档和未跟踪计划文件保持原状。启动新10%实验须使用新checkpoint目录。


## 2026-11-08 — 准备10% flip配额提交与a9→d0增量同步命令

- 改动范围：无代码改动；仅更新 `develop.md`，检查本地工作树并提供手动commit/push与服务器同步命令，未代执行。
- 修改文件列表：`develop.md`。
- 本地检查：当前for_GRPO_8kBaseline，HEAD88a0faf，origin git@github.com:JoSaitama/tunix.git；新增配额功能待提交5文件为trainer、launcher、tests、docs和本日志。既有GRPO_REBUTTAL_PREPARATION.md/rebuttal.md与两个未跟踪rebuttal计划文件不纳入。未fetch核实实时远端。
- 用户澄清：ziao1→ziao0指前面已打通SSH的t1v-n-a9c72b46-w-0 jason账号→t1v-n-d0f559df-w-0 lhf账号，两端Project_8k/tunix。
- 同步方案：源机先切指定分支并git pull --ff-only，再显式SSH key dtv_transfer，确认目标无my_example训练，rsync --relative精确同步5个功能/日志文件及rl_cluster.py（确保flip路由），--backup留同名文件时间戳备份，不用--delete。checksum dry-run验收六文件；不更新目标.git/环境/数据/运行产物，故目标git log不代表本次源码版本。
- 验证命令与结果：`git diff --check`通过；上轮25项CPU/真实Orbax测试结果不变，本轮只写日志，不重复算法测试。远端拉取/同步均待用户执行。
- 风险/待办：源分支有冲突或目标任务运行时停止，不reset、不force；目标需以新checkpoint目录运行10%配额实验。


## 2026-11-08 — 一次有预算上限的独立 FP32 utility 数值对照

- 改动范围：仅新增rebuttal数值对照和测试/启动脚本，更新README、utility协议和本日志；原utility v2/生产trainer/config/训练CLI、PODS/DS/flip全部不改。既有rebuttal准备/回复与未跟踪计划文档不纳入。
- 修改文件列表：新增 `my_example/rebuttal/utility_fp32_control.py`、`run_utility_fp32_control.sh`、`tests/utility_fp32_control_test.py`；更新 `my_example/rebuttal/README.md`、`docs/fixed_checkpoint_utility_protocol.md`、`develop.md`。
- 实现：只读核对源checkpoint/replay/hash/协议与固定8heldout prompts，重用32回答/mask/dense rewards/advantages，不生成、不计算候选梯度；诊断进程actor浮点state转FP32、matmul highest、实际logps/loss和嵌套JAXPR浮点中间类型验收。NEW FP32 theta0 unit-forward old logps独立保存，原BF16只读；h直接微分同一mean-vmap标量，避免数值自检保留16份逐样本梯度。新目标/执行与生产不同，明确不是恢复原BF16效用或筛选排名等价，也不归因唯一根因。
- 止损：沿用原1e-6/1e-4、clip.1、rtol.1/atol1e-7和10倍分辨率门槛；无步长搜索/换候选/容差放宽。独立server launcher先CPU回归，再单worker四TPU小测，TPU子进程45分钟上限/TERM后60秒grace；峰值headroom至少5%且完整计数才exit0。失败/超时不排128大扫描，暂停finite-step优先norm-top50训练baseline。不是最坏全valid长度HBM测试，不预先保证FP32能通过/放得下。
- 测试定义：新增8项server CPU测试，覆盖有界参数/拒绝松绑、清洁reward/A校验、原logps不改、dtype提升保持值与整数state、实际mean loss AD解析/有限差分、嵌套JAXPR中隐蔽BF16识别、失败报告不伪装生产/方法证据。当前仅静态检查，遵用户要求Mac未执行单元/JAX/模型或TPU测试；需服务器实际验收。
- 验证命令与结果：待最终补充 AST、ruff E9/F、bash -n、git diff --check；未提交推送、未远程启动/中断任务。
- 已知边界：NNX/TPU trace及新峰值尚待服务器；H的8prompt分半不稳定不会因数值对照通过自动解决。即便通过也不证明batch agreement有用或R2 finite utility已完成，只确认新FP32测量能工作。下一步是否开展科学对齐统计须另外判定。
- 最终静态验收：所有rebuttal Python AST解析、新8项test定义计数、ruff E9/F、launcher与nohup片段bash -n、git diff --check通过；对tunix/、正式main/train/config及原utility_runtime/audit_grpo_utility的diff为空。本轮没有在Mac或服务器执行单元/JAX/模型/TPU测试；用户需手动提交推送后，在空闲worker0执行新launcher（先服务器CPU回归，再有45分钟预算的FP32数值/HBM对照）。


## 2026-11-08 — 修复 FP32 数值对照报告的 NumPy 标量序列化

- 证据：附件b9c4ce08显示服务器CPU回归62项在3.564秒完成、1项ERROR；报错位于FP32GateTest失败报告写JSON，`TypeError: Object of type float32 is not JSON serializable`。launcher阶段1已停，尚未启动TPU对照；弃用警告不是此次原因，不需要更换环境/升级依赖。
- 改动范围/文件：仅 `my_example/rebuttal/utility_fp32_control.py`、`my_example/rebuttal/tests/utility_fp32_control_test.py` 和本 `develop.md`。
- 修复：run_pairs计算的分辨率floor先转Python float，再传入numerical_pair_check，避免其嵌套resolution_floor保留NumPy float32；数值门槛/步长/精度/梯度/训练参数均不变。原失败报告测试新增顶层与嵌套type断言和strict JSON序列化断言，保留失败验收标准，不跳过测试或放宽阈值。
- 验证命令与结果：本机两文件AST、ruff E9/F、launcher bash -n和git diff --check均通过；遵约不在Mac跑单元/JAX/模型测试。服务器CPU62项需修复后重新通过，之后再单worker有界FP32对照；没有已通过TPU/HBM的新证据。
- 风险/待办：本次修复只解决报告类型错误，不声称原BF16数值问题或新FP32测量已解决；45分钟TPU预算及失败后转norm-top50的止损安排保持不变。未代提交推送或启动远端作业，其他dirty rebuttal文档保持原状。


## 2026-11-08 — FP32 小规模对照完成但数值验收未通过，按预算止损

- 改动范围：无代码改动；只读核对run_pairs/numerical_pair_check与用户服务器输出，更新本 `develop.md`。
- 服务器证据：CPU阶段OK；FP32control run20261108_122043执行170.302秒，无traceback/OOM/超时，execution_passed=true、前向嵌套JAXPR浮点dtype仅float32、LoRA逐位恢复、源checkpoint/replay未改、HBM计数验收true。但fp32_numerical_control_passed=false、validated_step_sizes空，预定两步长没有通过完整数值门槛。不是前次JSON类型错误，也不能将执行完成误称科学验收通过。
- h观测：32回答/8prompts、norm .4945633，两半各4prompts、norm .8617055/.3513538、cos .1856004；只是小样本方向描述，不是稳定性认证。utility_audit_completed/production_path_validated/method_benefit_inferred/assumption_proven均false在此独立控制中本就不作肯定，不表示已证明理论不成立。
- 决定/待办：停止继续TPU重试、换候选/步长/阈值或扩大128扫描；按已约定下一优先级转gradient-norm top50训练baseline，但本轮不擅自开发。仅请求现有numerical_report.json只读数据以区分分辨率/符号/Taylor/恢复门槛，未拿到明细前不认定根因或BF16唯一原因。有限步utility不能写成已完成的rebuttal证据，已完成历史训练不因此被宣告无效。
- 验证命令与结果：核对本地两函数与用户已完成报告字段；`git diff --check -- develop.md` 通过。未运行新单测/模型/服务器任务，未中断其他worker训练、未改环境或生产算法。


## 2026-11-08 — 记录 FP32 对照明细并开发 gradient-norm top50% baseline

- FP32现有报告记录（不重跑）：run20261108_122043 zero/restore差0；1e-6正反符号正确，预测±4.9456e-8、实测+6.5193e-8/-8.1025e-8，Taylor在绝对容差内但resolvable=false；1e-4预测±4.9456e-6，实测+7.7672e-6/-7.6396e-6，resolvable=true但Taylor=false（约55–57%幅值偏差）。不是两个方向都错误，也不是理论被否定；保留未通过，不松阈值、不扩大utility扫描。
- 修改范围：新增独立rebuttal norm trainer/单次与suite启动/CPU与smoke/HBM测试/说明；共享代码仅rl_cluster.py新增显式variant条件分支。RobustTrainer、RLTrainingConfig、原config/训练CLI/main/train/GRPOlearner、DTV/LOO/flip/PODS/DS/utility代码均保持不变。
- 文件列表：新增 `my_example/rebuttal/gradient_norm_trainer.py`、`run_gradient_norm_baseline.sh`、`run_gradient_norm_suite.sh`、`test_gradient_norm.sh`、`test_gradient_norm_hbm.py`、`gradient_norm_top50.md`、`tests/my_example/gradient_norm_test.py`；修改 `tunix/rl/rl_cluster.py`、本 `develop.md`。用户既有rebuttal文档改动不纳入提交。
- 算法：复用DTV policy-score同一KL-free逐completion AD与LoRA空间；按梯度树全部leaf的FP32平方范数，每组4稳定选2，0/tie按原索引补足，准确名top50不是严格大于median。更新对入选完整grad（含配置beta）按保留数求均值；原4答案A/生成预算/16回答反传形状不变，不压缩、不额外rollout/heldout、不缩batch或重算A，原污染learner仍先反rank再计算A。非有限loss/grad拒绝，不伪装被过滤。
- 记录：选择JSONL包含L2/平方范数、原A、局部mask及token prompt hash；session summary、原TensorBoard/skipped/eval pre/post/export/模型checkpoint全部保留；runtime_config.json捕获当前parser实际默认与CLI覆写，launch_command记录命令，避免把historical未知覆写冒认为确认。正式长度跟现有PODS/DS/current parser保持一致（当前512），HBM强测256/768，不能擅自将压力长度改成正式长度。
- 验证设计：server CPU测试定义包括真实NNX/Optax/JAX、完整GRPO loss解析数值、policy-vs-full排序、LoRA空间、4CPU分片JIT、ties/zero、非有限拒绝、路由legacy不变、JSON/launcher干跑；clean/mismatch各2步真实smoke验证32生成/16保留及pre/post1的原指标schema。HBM顺序调用生产actor.train避免prefetch阶段标记竞态，1次真实生成+2次全valid满256/768，全部受控测试reward、固定691步LR schedule，仅3实际update；核对范数排名/全部4设备峰值至少5%余量，测试不冒充科学结果。
- 当前验证状态：仅静态AST、ruff E9/F、shell bash-n、diff检查，最终结果后补；遵用户要求不在Mac执行任何单元/JAX/模型/TPU测试。服务器门槛通过后才建议seed5正式训练，不自动启动五seed；当前worker逻辑0/4设备隔离并拒绝同worker另一模型任务，不触碰worker1 DS训练。
- 风险/边界：新norm路径双份逐样本梯度与DTV policy-score类似，但HBM须实测，不能用PODS97%余量背书；50%固定保留与DTV自适应不同，不声称是同drop rate的纯方向消融。该baseline既不是正确性筛选器，也不能替代Assumption/独立utility证据；whole-group反号范数不变。完整历史参数仍需根据实际launch确认，代码保存本次实际配置。
- 最终本机静态结果：4个Python文件AST、新CPU套件21项test定义、ruff E9/F（含rl_cluster.py）、三个shell bash -n及git diff --check均通过；保护文件与原main/train/config/launcher/RobustTrainer无本轮diff，共享变更仅rl_cluster.py七行opt-in分支。本机未执行任何CPU/JAX/模型/TPU测试，不声称21项或新HBM已通过；只提供服务器拉取和单worker nohup测试命令，等待实际结果后再排正式seed。
- 追加第22项测试定义：实际复用原20%/seed5 rank-noise及GRPO advantage函数，128个微型prompt组同时包含clean与被污染组；验证norm输入来自observed A而非clean/oracle，未污染A不变，逐组50% mask与独立稳定排序一致。只定义/静态核对，不在Mac执行。


## 2026-11-08 — 修正 norm baseline 路由单元测试替身

- 证据：附件d9809091的服务器CPU套件22项/6.055秒，唯一ERROR在test_cluster_opt_in_preserves_baseline_and_existing_dtv_routes：路由日志访问actor_trainer_cls.__name__，测试却以字符串充当类，触发AttributeError。其余21项未报告失败；NaN/Inf callback报错属于assertRaises负例，未进入真实smoke或HBM，不是训练梯度爆炸。
- 改动范围/文件：仅 `tests/my_example/gradient_norm_test.py` 和本 `develop.md`；norm算法、生产路由、参数、loss/梯度、mask、正式启动脚本均不改。
- 修复：路由测试替身全部改为具备真实__name__的空类，保留原条件分支执行与逐类身份断言，不跳过用例；只在预期NaN/Inf拒绝测试上下文临时关闭jax._src.debugging logger，正常生产运行日志/异常不受影响，assertRaises仍然有效。
- 验证命令与结果：本机AST、ruff E9/F和git diff --check静态检查均通过，并复核修改只作用于测试文件和日志；不在Mac运行单元/JAX/模型。服务器需重新CPU通过后继续clean/mismatch smoke与HBM；没有新的TPU或HBM通过证据。
- 风险/待办：该修复只修测试支架，不证明真实训练/HBM已成功。旧进程应已因CPU测试失败退出，launcher仍会拒绝同worker并行模型任务。未代提交推送、未运行服务器命令；其他dirty rebuttal文档保持原状。


## 2026-11-08 — Norm 两个真实 smoke 通过，补齐独立 HBM 准备初始化

- 证据：附件6d0a36e1显示run20261108_131637的clean与mismatch0.2分别完成2实际更新、模型导出、原pre/post eval/schema与选择统计断言，均打印PASS。按test脚本set-e流程CPU阶段也已退出0。随后独立HBM在首次生成前报 `_rollout_micro_batch_size=None` 乘4 TypeError，尚未开始满长度反传，非OOM；不能将两个smoke通过误称HBM通过。
- 原因：测试为避免异步prefetch干扰阶段标记，直接调用GRPO._generate_and_compute_advantage，漏掉RLLearner.train()初始化rollout/compute-logps微批默认值的两条赋值。正式训练走learner.train，因此两smoke没有这个错误。
- 修改范围/文件：仅 `my_example/rebuttal/test_gradient_norm_hbm.py`、`tests/my_example/gradient_norm_test.py` 和本 `develop.md`。norm筛选/训练/原生产框架/超参均不变。
- 修复：测试helper按原train相同mini→train→rollout/logps fallback规则设默认4prompts、G4，显式不兼容的大小拒绝而不偷偷覆盖；记录实际service16completion。新增None/已有4初始化和拒绝显式2且不部分修改的两项回归，CPU现24项定义。
- 验证命令与结果：本机两文件AST、ruff E9/F、git diff --check静态检查均通过，CPU现24项定义；不运行Mac单元/JAX/模型/TPU测试。服务器只需重跑CPU及HBM阶段，无需重跑已通过的clean/mismatch smoke或重存两份约1.9GB导出模型。
- 风险/待办：该初始化修复不构成新HBM通过证据；保持691步LR schedule、原16回答反传、256/768压力尺寸和至少5%余量验收。小规模1319以外的eval_total=1的0%仅用于接口测试，不作方法效果判断；缓存Fetching10files的0秒进度不等于重新下载2GB模型。未代提交/推送/服务器启动。


## 2026-11-08 — 准备单独 DTV flip10% seed5 正式启动命令

- 改动范围：无代码改动；仅更新 `develop.md`，提供目标lhf账号手动nohup命令；未连接服务器或启动训练。
- 修改文件列表：`develop.md`。
- 用户回传：推送/同步/校验已通过；本次仅DTV评分、batch范围、clean GSM8K、seed5，累计flip上限显式.1，不排队LOO，不缩减pre/post1319评测。沿用原Gemma1B、4×4、LR1e-6、beta.08与训练预算。
- 输出：新根目录 logs/grpo_gsm8k_dtv_batch_flip10%_seed5_clean_<timestamp>，checkpoint/model/tensorboard/results及nohup.log/pid/exit_code均在该目录；config.txt明确seed、score、scope、ratio、quota_policy、noise，百分号作为普通文件名字符。
- 验证：只读核对新launcher的环境变量及路径覆盖，`git diff --check -- develop.md`通过；不重复已通过测试。命令清除policy/PODS/DS/CPU残留，设置独立四芯片拓扑，使用项目解释器PATH而非复制的activate。
- 风险/待办：使用全新checkpoint目录；累计10%不是逐batch10%硬上限，负分不足实际率更低。服务器容量、实际训练/评测/退出码待用户执行观察。


## 2026-11-08 — Norm top50 HBM 服务器预检通过

- 改动范围：无代码改动；只读核对测试PASS条件与用户日志，更新本 `develop.md`。
- 证据：run20261108_135412/hbm/hbm_report.json打印PASS，随后NORM TEST STAGE PASSED；源脚本仅在3个实际actor updates、每次四组各保留2/4且norm排名正确、合成压力非零梯度、全valid256+768形状、全部4设备峰值计数可用且余量>=默认5%时打印PASS。用户尚未贴原始余量数值，不编造更精确余量。旧run20261108_131637的clean/mismatch两个真实smoke和原eval导出已通过，现可进入首个正式seed。
- 进度条说明：日志显示2/691属于显示刷新，结束前代码明确断言train_steps==3；691是保留原LR schedule预算，不表示此次压力测试实际训练691步。前三步含编译，不能拿该ETA推完整seed耗时。
- 验证命令与结果：静态读取test_gradient_norm_hbm.py/test_gradient_norm.sh的验收分支；`git diff --check -- develop.md`通过。本机无新测试、无服务器操作、无算法/参数改动。
- 边界/下一步：通过的是小规模执行/保存/接口与实测HBM预检，不是性能收益或任意未来输入永不OOM的保证。建议先正式mismatch20/seed5，再检查完整pre/post与选择记录后决定剩余seeds；不自动启动训练，不重跑已经通过的smoke/utility。


## 2026-11-08 — 提供 norm top50 mismatch20/seed5 正式 nohup 命令

- 改动范围：无代码改动；只读核对norm单次/suite启动脚本与PODS/DS命名规则，更新本 `develop.md`，未实际启动或操作服务器。
- 修改文件列表：`develop.md`。
- 启动范围：仅当前worker的四本地TPU、单逻辑process0；suite --seeds5 --mismatch0.2，不排队其他seed。清除CPU/PODS/DS和norm smoke目录/结果目录覆盖，保留原.env奖励模式；不传入缩短训练/跳过评测参数，仍按当前冻结launcher默认完整训练与pre/post1319保存，不对正式训练设置utility45分钟timeout。
- 命名：正式结果为 `logs/rebuttal_grpo_gsm8k_gradient_norm_top50_seed5_mismatch0.2_<YYYYMMDD_HHMMSS>/`；launch日志/退出码/PID在logs/launch，suite状态记录单独目录；只有时间戳，无随机后缀。内含原checkpoint/model/results/tensorboard及norm selection和实际runtime_config。
- 验证命令与结果：nohup片段bash -n与git diff --check通过；前述服务器smoke/HBM通过记录沿用，没有重跑。正式生成长度继续与当前PODS/DS launcher一致，不把768压力长度作为新正式覆写。
- 风险/待办：同worker现有模型任务时launcher拒绝而不kill；首seed结束后核对退出码、pre/post metrics与50%选择记录，再决定后续四seed，当前未启动五seed。


## 2026-11-09 — 准备 DTV flip10% 剩余四个 seed 的启动命令

- 改动范围：无代码改动。仅更新 `develop.md`，提供在 seed5 同一服务器、仓库和环境执行的 nohup 队列命令。
- 修改文件列表：`develop.md`。
- 用户回传：seed5 效果不错。未取得具体指标，未据单 seed 改动实验参数。补跑 0、13、21、42，沿用 clean GSM8K、batch DTV、accuracy reward、累计翻转上限 .1、原训练预算和完整 1319 条 pre/post 评测。
- 输出和运行：四个 seed 顺序执行，每个使用含 flip10% 和 seed 的独立新目录。模型、checkpoint、TensorBoard、结果、config.txt、nohup.log 和 exit_code 各自保存。队列记录当前目录、PID、退出码和每个 seed 的开始/结束状态，训练失败时停止。
- 验证命令与结果：静态核对原 flip 和 GRPO launcher、既有五 seed 设置及路径参数。`bash -n` 检查外层命令和后台 heredoc 内容均通过，`git diff --check -- develop.md` 通过。
- 风险/待办：尚未运行服务器命令或核验结果。保留四轮模型与 checkpoint 需要按 seed5 实际占用检查可用空间。


## 2026-11-09 — 提供 Norm top50 mismatch20 剩余四个 seed 的启动命令

- 改动范围：无代码改动；仅更新 `develop.md`。沿用 seed5 的正式配置，在同一空闲 worker 上顺序补跑 0、13、21、42，mismatch0.2，不重跑 seed5。
- 输出：各 seed 独立保存至原 `logs/rebuttal_grpo_gsm8k_gradient_norm_top50_seedN_mismatch0.2_<YYYYMMDD_HHMMSS>/` 格式；保留完整训练、pre/post 评测和原产物。后台队列记录日志、PID 和退出码，单轮训练失败后停止。
- 验证：`run_gradient_norm_suite.sh --seeds 0 13 21 42 --mismatch 0.2 --dry-run` 核对四条命令的 seed、噪声比例、四芯片拓扑和输出路径；后台命令 `bash -n`、`git diff --check -- develop.md` 通过。
- 风险/待办：未连接服务器或启动训练；启动前确认当前 worker 空闲，并以 seed5 的实际产物占用检查四轮所需磁盘空间。


## 2026-11-09 — ziao2 worker 1 同步 PODS 代码并准备 clean 五 seed

- 改动范围：无代码改动；仅更新 `develop.md`。PODS 在 `for_GRPO_8kBaseline`；worker 0 只 fetch 并打包该提交的指定源码路径，不切换工作树或合并当前分支；worker 1 不需要 Git。
- 同步：`gcloud ... scp --worker=1` 只传源码归档及其 SHA256，不传训练结果、数据、`.env`、虚拟环境或 `.git`。worker 1 校验压缩包、备份被覆盖文件后覆盖式安装，不删除其他文件；安装后校验归档内逐文件 SHA256。
- 启动：ziao2 worker 1 空闲且空间充足时，顺序跑 PODS clean `5 0 13 21 42`，mismatch=0，每题生成4/保留2，保留原训练与评测预算；现有 suite 强制使用当前 worker 的四颗本地 TPU，命名沿用 `rebuttal_grpo_gsm8k_pods_seedN_mismatch0_<timestamp>`。
- 验证：检查归档内容及分支路径；PODS suite 五 seed dry-run、launcher shell 语法和 `git diff --check -- develop.md` 通过。未访问服务器、同步或启动，worker 1 的环境、容量和完成状态待用户确认。
- 命令细节：归档只选 `my_example`、`tunix`、`pyproject.toml`；已核对本地远端跟踪分支的归档含 PODS launcher，无 `.env`、`logs` 或 venv。worker 0 的工作树保持原状，worker 1 的已有数据、环境和日志不随代码覆盖。

## 2026-11-09 — 提供 PODS mismatch20 四 seed 评测结果提取命令

- 改动范围：无代码改动；仅更新 `develop.md`。按 ziao1 worker 1 已列出的 seed 0、13、21、42 目录和时间戳读取评测 JSON，每 seed 一行，完整保留 pre/post 的 accuracy、partial accuracy、format accuracy、num_correct 和 total，不计算汇总。
- 验证：只读核对 `my_example/save_results_to_my_result.py` 的 `__eval_accuracy__meta.json` 文件名和用户提供的 JSON 结构；`git diff --check -- develop.md` 通过。未访问远端文件，实际数值待服务器运行命令输出。
- 复用方式：命令接受 method、mismatch 和可选 seed 列表（不指定则扫描现有匹配目录），可切换 `pods`/`ds` 或单取 seed 5；按 JSON 数字原文生成 TSV，缺失、非零退出和重复完整记录显式提示，不擅自合并或选择重跑结果。

## 2026-11-09 — 核对 PODS 五 seed mismatch20 结果与原文比较口径

- 改动范围：无代码改动；仅更新 `develop.md`。根据用户贴出的五 seed 评测和本地 rebuttal 计划中的投稿表 1 数值拟定回复；未访问服务器、未启动训练。
- 验证：从用户的 1319 题正确数复算 PODS post accuracy 均值 47.081122%、样本 SD 1.049155 pp，pre 47.232752%；投稿同条件 vanilla 47.31%、DTV 54.13%。核对 PODS TMLR §4.1、Fig. 3、Appendix A.2/Table 2（https://openreview.net/pdf?id=MfHOmgqVXM），以及本地 PODS launcher、选择/advantage 路径、组内 reward rank reversal。`git diff --check -- develop.md` 通过。
- 范围与待办：固定生成预算 Gemma 3 1B 的 n=4/m=2 对比不是原文单卡 3B 的 n=64/m=16 时间曲线复现。rank reversal 保留分数多重集与可达最大方差，唯一极值时保留同一对但对其 advantage 反号；这是机制性质，不是已证实的最终分数原因。补 clean 后优先按各条件同 seed 比较 PODS−Vanilla；不依据汇总均值断言显著性或纯模型/TPU效应。

## 2026-11-09 — Clean GSM8K Vanilla/DTV/DTV-Loo 墙钟与 HBM 实测设计审计

- 改动范围：无代码改动；仅更新 `develop.md`。用户要求先审计与提案、同意后再实现；未初始化 JAX/TPU、连接服务器、访问 Cloud Storage、提交或推送。
- 只读核对：`run_seeded_full.sh` 三路 wrapper、`run_grpo_gemma.sh`、`main.py`/`train.py`/`config.py`、`RLLearner.train`、`GRPOLearner._generate_and_compute_advantage`、actor 路由与三种 `_train_step`、`PeftTrainer` 计时/metric/存盘、sampler token 长度、旧结果导出和 HBM 诊断。当前 CLI 路径为 4 prompts×4 completions、μ=1、默认不累积、691 更新；须在实际运行断言配置并核对历史 override，CLI 生成上限是 768，dataclass 独立默认 512。Vanilla 不走 valuation/逐样本梯度；DTV/LOO 额外 old-policy logps 与融合 valuation+update 保留。
- 发现：actor step_time 在已准备好的 batch 之后计时，计时点在 throttle 最终等待、aux 日志及 checkpoint 前；tqdm 不是严格完整迭代窗口。DTV 无原逐样本 JSONL；LOO 路径在 decisions_path 开启时逐步搬运/序列化/写出，关 path 跳过 host 端但不裁剪 JIT 返回的诊断数组。TensorBoard 标量转 host 与缓冲、CSV/图训练后导出、Orbax 周期和 close 强制存盘须分别处理。
- 待批准：只在 opt-in benchmark 接完整 RL iteration 边界；保持 691 原调度，独立 15+50（可配）停止；统一关正式 I/O 和 eval，按现有 host rollout 输出计 token，边界同步与记录编译，内存缓冲后导出。另用单独进程/同配置采 XProf 与可用的运行时内存计数，验证常驻与设备覆盖，窗口峰值与累计计数/快照分列；可选原诊断开关对照、旧五 seed 全作业时长另列。未提供或填入任何实测时间/内存数值。
- 验证：本轮仅代码阅读与对照 JAX/XProf 公开文档，`git diff --check -- develop.md` 通过；运行时计数支持、编译事件、初始 LoRA 一致性及历史时间边界均须实测/核验。

## 2026-11-09 — 实现 clean GSM8K 三路 wall-clock / HBM benchmark（默认关闭）

- 新增 `my_example/rebuttal/grpo_benchmark.py`、`run_grpo_benchmark.sh`、`grpo_benchmark.md` 与 `tests/my_example/grpo_benchmark_test.py`。修改 `my_example/main.py`、`tunix/rl/rl_learner.py`、`tunix/rl/grpo/grpo_learner.py`、`tunix/sft/peft_trainer.py`、`tunix/rl/self_inf_trainer.py`、`tunix/rl/self_inf_loo_trainer.py`、本日志。原 shell launcher、配置/CLI、trainer 路由、模型初始化、RobustTrainer 及训练公式不改。
- 测量：新 runner 调用原 `run_grpo_gemma.sh`，复用正式 `baseline/group_policy/group_loo_policy` 的 actor；clean seed13、shuffle55、Gemma3-1B 4×4/256–768、原 691 步调度保持。完整外层 iteration 独立停止，检查每轮 4×4 与边界 Optax MultiSteps/NNX/actor 三个计数一致；窗口首尾 drain、内部无新同步；按 sampler 已在 host 的非 padding completion tokens 计吞吐。初始 LoRA SHA256、模型 revision、环境/拓扑、prompt 顺序、分段 annotation、窗口内 JAX 编译日志与含/不含标记步摘要均保留。
- 关输出：训练模式不加载测试集、无周期 eval、无 Orbax manager/最终保存、无 merged export、无旧 CSV/图。quiet 不创建 TensorBoard backend、不计算/搬运纯日志 aux、不写 selection JSONL；真实 rollout/reward/gradient/update 不变。可选 timing/on 恢复各自原诊断（仅 LOO 有 JSONL），关闭 checkpoint/eval 不变，结束 flush 单独计时。
- HBM：memory 模式独立新进程，窗口内采 XPlane/阶段标记，记录每设备初始化、首尾 runtime allocator counters；累计高水位不当窗口总 HBM。只有人工核对 XProf Memory Profile 的窗口、四设备和常驻分配后，`xprof-peaks` 才汇总经核对的 per-device/max；未验证项为 null。无实测时间/显存数字。
- 验证：本机 JAX_PLATFORMS=cpu 的 benchmark 单测 9 项通过（含真实小型 NNX/Optax counter 和 barrier），Ruff E9/F、launcher/文档 shell 语法、三方法×timing/memory + LOO diagnostics-on dry-run、`git diff --check` 通过。旧 `self_inf*trainer_test.py` 本机 import 被未安装的 `metrax` 阻断，需在已有 TPU 虚拟环境以 CPU-only 复核；TPU 1+2 smoke、XProf 覆盖和所有正式实测未运行。
- 待用户执行：精准暂存 benchmark 文件及本条 develop 日志，提交推送，TPU 同一空闲 worker pull 后核对 SHA、CPU 检查、六个 1+2 smoke 和 report cross-check。确认烟测与 HBM 能力后才跑 15+50 主实验；旧五 seed 的完整 691 步作业时间另列。未初始化 TPU、未连接服务器或 Cloud Storage、未提交/推送/拉取。

## 2026-11-09 — 准备 ziao1 worker 1 的 GRPO+DS clean 五 seed 队列

- 改动范围：无代码改动；仅更新 `develop.md`。复用此前在该 worker 跑 mismatch20% 的 DS checkout 和环境，不要求同步 wall-clock benchmark 改动，不改变已有奖励模式。
- 启动参数：`--seeds 5 0 13 21 42 --mismatch 0 --ds-max-generation-batches 20`，保持原训练与 pre/post 评测预算；只在物理 worker 1 的四颗本地 TPU 上运行，逻辑 TASK_ID 仍为 0。产物按原 `rebuttal_grpo_gsm8k_ds_seedN_mismatch0_<timestamp>` 命名。
- 验证：现有 suite 五 seed dry-run、nohup 片段 `bash -n`、`git diff --check -- develop.md` 通过。启动前检查同 worker 无训练、磁盘空间足够；任一 seed 训练非零退出则队列停止。未连接 TPU、未启动或同步训练。


## 2026-11-09 — 核对 A1 的 GSM8K Group Policy-DTV / DTV-Loo 计算逻辑

- 改动范围：无代码改动。仅更新 `develop.md`。核对 A1 英文草稿中的评分、mask、KL、优化器与 reward rank reversal。
- 修改文件列表：`develop.md`。
- 计算核对：投稿配置记录对应 group_policy/group_loo_policy。每组4个，GRPO advantage 用全部4个 observed rewards 计算一次。LoRA policy gradient 用 beta=0 评分。DTV 分数 (self+cross)/4，LOO 分数 cross/3，LOO 不重算 advantage。默认 DTV 非负保留，LOO 非负保留且每组25% minimum retention，低于保留数时按最高有限分数补足。最终在该更新保留的完整 policy+beta*KL 梯度上按保留数平均，再做全局梯度裁剪和 AdamW。独立 flip10% 运行的 batch/full-gradient 定义与投稿 group/policy-score 分开记录。
- 一阶表述：固定 rollout、原组 advantages、old-policy log-probabilities（缺省 stop_gradient 路径取 checkpoint 值）与参数位置。在可微点对评分用 policy 梯度走微小负梯度步，参考集合平均 policy loss 的一阶变化为 -eta*score。DTV 参考含自己，LOO 参考只含另外3个。该导数不能替代对真正 mask 后 policy+KL/AdamW 更新及独立 clean objective 的测量。
- 验证命令与结果：静态核对 seeded launcher、GRPO learner、self-inf trainers、reward_rank_noise.py 与 optimizer。用 Python 逐行解析本地五份 group_loo_policy JSONL 的 3455 条记录（13820 个 group），断言分数分母、self/cross 关系和 cap 后 mask 均匹配，807 组触发最低保留。读取本地 ICLR2027.pdf 确认文件为评审汇总，不能作为投稿 Table 1/Figure 1 原件；未独立复核正式结果表或重跑训练。`git diff --check -- develop.md` 通过。
- 风险/待办：最终发表数字与 Appendix E.2 原文需对照投稿稿件。上面日志统计不用于推断全部论文 run 或任一 Clean/Mismatch 子条件的触发率。

## 2026-11-10 — Norm top-50% mismatch20 五 seed 结果扫描

- 改动范围：无代码改动；仅更新 `develop.md`。沿用已有 `grpo_eval_table` 函数，方法名从 `norm` 改为 launcher 的实际目录字段 `gradient_norm_top50`，输出到独立 TSV，保留原 pre/post 表结构和精度。
- 验证：只读核对 `run_gradient_norm_baseline.sh` 的 run 目录和结果标签、`save_results_to_my_result.py` 的 JSON 后缀；`git diff --check -- develop.md` 通过。未读取服务器产物或复算指标。
- 风险/待办：函数只扫描当前 worker 的本地 logs；检查表头加五行，缺 seed 时核对该 worker 是否保存完整 eval JSON。原命令使用 `>` 指向 PODS TSV，若已有同名文件，可能已被覆盖。


## 2026-11-10 — 修正 Jason 新 v5p-8 节点的 flip10% 重跑命令

- 改动范围：无代码改动。仅更新 `develop.md`，提供 seed0/13 的手动启动命令，未连接新节点。
- 修改文件列表：`develop.md`。
- 定位：用户粘贴的外层 cd 已换 Jason，后台仍 cd 到 lhf，可能在创建 seed 日志之前以 1 退出。原 `test -d data/train` / `test -d data/test` 也是静默失败点。`my_example/data.py` 会创建目录并使用 TFDS download=True。
- 修正：通过参数传入外层仓库路径，保留可直接核查的 queue/launch.sh，首行记录节点/路径，ERR trap 记录失败行，EXIT trap 记录退出码。移除数据缓存存在性硬检查，使用 JAX_PLATFORMS=tpu 并在实际启动前打印导入路径及设备。保持 clean GSM8K、batch DTV、累计 flip10%、原训练和完整评测参数，顺序重跑 0/13。
- 验证命令与结果：官方 Cloud TPU v5p 规格核对 2x2x1/4 chips/1 host。外层与后台脚本 bash -n 均通过。模拟仓库目录缺失，验证 stderr 有错误和失败行且 exit_code=1。`git diff --check -- develop.md` 通过。
- 风险/待办：服务器 Python/libtpu、数据下载、模型凭据和实际四设备枚举仍待远端启动验证。启动前错误看 queue.log，训练内错误看该 seed 的 nohup.log。

## 2026-11-10 — 准备 ziao2 worker 1 的 Norm top50 clean 五 seed 队列

- 改动范围：无代码改动；仅更新 `develop.md`。在空闲 worker0 拉取 `for_GRPO_8kBaseline`，按拉取后的提交只归档 `my_example`、`tunix`、`pyproject.toml`；复制归档、源 SHA 及校验清单到 worker1，备份覆盖文件并校验安装文件，不同步 .env、环境、数据、日志或模型。
- 启动：复用 Norm 正式 launcher，clean `--mismatch 0`，顺序 seed 5、0、13、21、42，保持原训练和完整评测。只用物理 worker1 的四颗本地 TPU（逻辑 TASK_ID=0）；命名 `rebuttal_grpo_gsm8k_gradient_norm_top50_seedN_mismatch0_<timestamp>`。
- 验证：静态核对本地远端跟踪分支的归档、两个 launcher 的 Shell 语法和五 seed clean dry-run，确认实际 variant 和噪声参数；`git diff --check -- develop.md` 通过。未连接、拉取、同步或启动远端任务。
- 风险/待办：worker0 更新与 worker1 安装/训练前分别确认空闲；检查 worker1 的现有 .env 权限、日志可写和磁盘容量。需保留同 mismatch 实验的奖励模式；本机未提交 benchmark 文件不属于拉取后的提交。


## 2026-11-10 — 核对 PODS / GRPO+DS 实现和四篇方法的干预位置

- 改动范围：无代码改动。仅更新 `develop.md`，检查实现与正式 opt-in 入口，对照四篇原文。
- 修改文件列表：`develop.md`。
- PODS：`train.py` 读取 TUNIX_PODS_KEEP_COUNT，连接 PODSMixin，默认同题 n=4/m=2，按 observed reward 在每组选择最大方差子集并重算子集 advantage。reference/old logps 在全 n 生成后随字段 gather，actor update 使用 m。等 reward 组仍保留 m，不补采样。
- GRPO+DS：TUNIX_DYNAMIC_SAMPLING=1 接入 DynamicSamplingMixin，以 observed dense reward std>0 筛完整组，从训练分区继续生成凑足 4 组，保留原组 advantage，最多 20 个候选生成批次，失败不提交部分更新。代码独立于 dapo_learner.py 的 TODO flag，仅适配 DAPO dynamic sampling。
- 文献核对：arXiv:2001.06782v4 PCGrad §2.3/§5、2110.14048v1 CAGrad §3/§5、2504.13818v5 PODS §3、2503.14476v1 DAPO §3.2。PCGrad 与 CAGrad 是梯度处理，原文已有 multi-task RL。当前生产源码和 launcher 未发现两者实现。可以把同题 completion loss 当局部目标做适配，需定义 KL、聚合尺度、PCGrad 顺序以及 CAGrad c/solver；固定多任务目标的收敛条件不能直接套到 on-policy GRPO。
- 验证命令与结果：两个 baseline launcher `bash -n`/`--dry-run` 通过，显示 PODS keep2 与 DS cap20。`JAX_PLATFORMS=cpu /tmp/dtv-rebuttal-venv/bin/python -m unittest discover -s tests/my_example -p dynamic_sampling_test.py` 23 项通过。PODS 在该 venv 发现缺 metrax 导致导入失败，改用 bundled Python `unittest discover -s tests/my_example -p 'pods*test.py'` 11 通过/2 个 JAX/Flax 集成项跳过。`git diff --check -- develop.md` 通过。
- 风险/待办：本轮未重跑 TPU，也未独立验收完整多 seed 实验结果。DS 额外 rollout/token 预算应与 update 数分别报告，PODS 少 actor 样本不等于生成与 reference 推理同比减少。


## 2026-11-10 — 核对 PCGrad / CAGrad 原文目标与 DTV 平均参考的区别

- 改动范围：无代码改动。仅更新 `develop.md`。
- PCGrad 原文：arXiv:2001.06782v4 §2.1/§2.3 Algorithm 1，总目标是任务分布下 loss 期望，有限任务写作 loss 和。每次投影判据为已经逐步修正的 g_i^PC 与另一任务未修正的 g_j 的内积。参考随 j 更换，原算法按随机顺序遍历其他任务，最后对修正向量求和。
- CAGrad 原文：arXiv:2110.14048v1 Eq.(1)-(3)，总体目标为任务平均 loss。每步在平均梯度 g0 周围半径 c||g0|| 的球中选 d 最大化 min_i g_i·d。g0 是约束中心，判定局部改善的向量是待求解的 d；最差内积仍可能为负。
- DTV 对照：若使用完全相同的一组 policy 梯度，DTV 逐项 score=g_i·g0 对应 CAGrad 在候选 d=g0 时的局部改善量。DTV 固定参考以决定 mask，CAGrad 用全部局部目标寻找新方向；LOO 改为逐候选排除自身，PCGrad 则逐个配对。当前 batch/full-gradient flip 仍以固定平均方向评分，再按配额翻转。
- 验证命令与结果：查阅两篇原文的公式及 PCGrad Algorithm 1，沿用上一轮已经核对的本地 DTV group score/mask 路径。`git diff --check -- develop.md` 通过。
- 风险/待办：这里是单步几何对照，尚未进行 PCGrad/CAGrad 的 GSM8K 适配或性能测量。


## 2026-11-10 — 定义 GSM8K per-completion PCGrad / CAGrad baseline 的决策项

- 改动范围：无代码改动。仅更新 `develop.md`，解释原算法与适配口径。
- 修改文件列表：`develop.md`。
- PCGrad：原文 Algorithm 1 对每个 i 均匀打乱其余任务后遍历，逐步修正的 g_i 与固定原始 g_j 配对。GSM8K group 适配中其余3条都作为潜在参考。建议为可复现顺序固定 seed/迭代/组/样本键，保留所有样本，并用原组大小归一化以匹配 Vanilla 的平均梯度尺度。
- CAGrad：论文 Eq.(3) 定义 d 为 g0 周围球内最大化最小内积的解。用4维 simplex dual 与 Gram 矩阵求解，非退化时按 g0+c||g0||g_w/||g_w|| 恢复 d。实现前冻结 c、solver、容差、输出缩放与零/退化分支，不能假设零 g_w 可无条件用 g0 代替。
- 适配决策：可以操作 policy 或 policy+KL。对齐投稿 group policy 评分口径时，建议每题4条、固定原 advantage，在 LoRA policy 梯度上做组内变换，再加全样本平均 KL 一次，按原 clipping/AdamW 更新。现有 DTV 使用 full mask，故 KL 保留范围需透明报告，或增加一致 KL 口径的消融。若比较 batch/full-gradient flip，单独定义 batch/full-gradient 版本并匹配 scope。
- 验证命令与结果：复读 PCGrad §2.3 Algorithm 1 及 CAGrad §3.1 Eq.(3) 和 dual，`rg` 核对本地 beta=0 score 和完整梯度 mask、GRPO loss reduction、AdamW/clip 入口，`git diff --check -- develop.md` 通过。
- 风险/待办：此处是 baseline 定义建议，未实施或运行。固定 c 应基于事前设定或验证集，不在 GSM8K test 上选参。


## 2026-11-10 — 核对 PCGrad / CAGrad 原文数据与模型及 GSM8K 贴合度

- 改动范围：无代码改动。仅更新 `develop.md`，按原论文和作者代码核对实验设定。将用户所说 GS 按上下文理解为 GRPO+DS。
- 修改文件列表：`develop.md`。
- PCGrad：arXiv:2001.06782v4 §5、附录 C/E/F/J。监督任务为 CIFAR-100 coarse groups、CelebA 40 属性、NYUv2/CityScapes dense prediction、MultiMNIST。对应 CNN/routing、共享 ResNet 属性头、SegNet+MTAN 和 MultiLeNet（后两份继承模型按 Sener/Koltun model_selector.py 核对）。Meta-World MT10/MT50 和 pushing goal-conditioned RL 使用 off-policy SAC，actor/critic 为六层全连接，宽度分别160/300/200。按 task replay buffer 分层抽样并处理每 task 的 actor/critic 梯度。
- CAGrad：arXiv:2110.14048v1 §5、附录B。Multi-Fashion+MNIST 用缩小 LeNet，NYUv2/CityScapes 用 SegNet+MTAN，CIFAR-10 半监督用 ARML 和 WRN-28-2；Meta-World MT10/MT50 用 CARE/MTRL 的 state-SAC。作者脚本/YAML 核实 state-SAC 及 identity encoder，附录未逐层给出网络宽度，不套用 PCGrad 数字。
- 贴合度：PODS 原文含 GSM8K GRPO（Qwen2.5/Llama3.2 3B 等）；DAPO 为 Qwen2.5-32B、DAPO-Math-17K、AIME24，但 DS 直接处理 GRPO prompt group。PCGrad/CAGrad 原文梯度以持久任务的多样本 loss 定义，GSM8K 同题 completion 是短期、组归一化耦合的 rollout，需额外定义局部目标、scope、KL 和梯度聚合。因此适合梯度改写对照，直接 rollout 选择可比性低于 PODS/DS。
- 验证命令与结果：查阅上述论文及作者配置，`git diff --check -- develop.md` 通过。无训练执行或新实验结论。


## 2026-11-10 — 澄清 PCGrad / CAGrad 原文的 RL 设定

- 改动范围：无代码改动。仅更新 `develop.md`。
- 修改文件列表：`develop.md`。
- 核对结论：原文监督实验同时覆盖图像分类与分割/深度等密集预测。原文 Meta-World RL 实验采用 off-policy SAC 和 replay buffer，PPO 是另一种 on-policy 算法。与当前 GRPO GSM8K 的主要区别是任务梯度来自持久机器人技能的多条交互数据，而非同 prompt 的单条 completion。
- 验证命令与结果：沿用已查阅的 PCGrad §5.2/附录 C、CAGrad §5.3/附录 B.3 及原文引用。`git diff --check -- develop.md` 通过。
- 风险/待办：无新增实验；per-completion 适配仍属待定义对照。

## 2026-11-10 — 核对 wall-clock smoke 找不到 launcher 的提交状态

- 改动范围：无代码改动；仅更新 `develop.md`。本机暂存区已有 10 个 benchmark 实现、说明和测试文件，`develop.md` 及其他 rebuttal 文档未暂存；本机 HEAD 与本地记录的远端跟踪分支均为 `ed99b8b`，不包含 benchmark launcher。
- 定位：`git add -p -- develop.md` 是逐块暂存交互，不是提交或推送；Ctrl+C 退出时仍保留已暂存的 benchmark 文件。远端 smoke 在调用首个 launcher 前因文件不存在退出，未开始训练。
- 验证：`git status --short --branch`、`git diff --cached --name-status`、`git ls-tree` 与 `git diff --check`；未执行 commit、push、pull 或服务器操作。
- 待办：用户确认暂存清单后仅提交这些 benchmark 文件并推送；待 worker0 快进拉取、核对完整 SHA 和 launcher 存在后再做 CPU 检查及原 1+2 smoke，不纳入无关文档。

## 2026-11-10 — 提供 wall-clock smoke 只读检查与 nohup 队列

- 改动范围：无代码改动；仅更新 `develop.md`。本机 HEAD 与远端跟踪引用已是 benchmark 提交 `530a1d0`；未查询 TPU 或读取远端 smoke 产物。
- 用法：先查看六组 `exit_code`，全为零才用既有 offline checker 核对 1 warmup + 2 measured、实际更新、prompt/LoRA 一致性和 trace 文件。如果未启动，在空闲 worker 用 `nohup bash -s` 顺序运行六个短 smoke，保存队列 PID、日志和退出码，避免重启已运行的队列。
- 验证：只读核对 launcher 和 checker；检查/启动片段 `bash -n`、`git diff --check -- develop.md` 通过。smoke 只做执行和采集验收；正式 15+50 墙钟与独立 HBM 仍待实测，不能把短 smoke 或 trace 文件存在解释成主表结果。

## 2026-11-10 — wall-clock / HBM 六组 TPU smoke 通过

- 改动范围：无代码改动；仅更新 `develop.md`。依据用户贴出的 `20261110_053348` 检查输出，timing/memory 各三方法均 exit=0 且 PASS，按原 691 调度，各完成 1 warmup + 2 measured 的实际 optimizer 更新，报告结构与跨组可比性检查通过。
- 观测：六组均在第 2 迭代（测量首步）记录 XLA 编译；仅第 3 步未标编译，timing 中 Vanilla/DTV/DTV-Loo 为 1.551/2.653/2.522 秒，不能外推或写 reviewer 主表。各方法的 timing 和 memory 两步生成 token 分别均为 5111/5149/5122。memory 窗口外 teardown 约 171–195 秒，不计入主墙钟。
- 验证与待办：只读核对用户附件和 checker/HBM 字段，`git diff --check -- develop.md` 通过；建议先后台运行正式 timing/off 三组，独立检查现有 smoke 的 XProf 四设备和常驻分配覆盖后再开长 memory profile。未读取远端 trace 或 memory.json，不能报告窗口峰值；未启动训练。

## 2026-11-10 — 提供 wall-clock 正式 timing-only nohup 命令

- 改动范围：无代码改动；仅更新 `develop.md`。在 ziao1 worker0 空闲时，由用户顺序运行 Vanilla、DTV、DTV-Loo，clean seed13、`timing/off`、各 15 warmup + 50 measured，保持原 691 步 LR 调度，不排队 memory。
- 输出与验收：独立带时间戳的 benchmark 目录；队列 PID、日志、退出码与每组原始报告保留。训练失败则停止，三组完成后自动运行现有报告可比性检查。
- 验证：核对 launcher 的 seed/噪声/单 worker 拓扑与退出码，nohup 片段 `bash -n` 和 `git diff --check -- develop.md` 通过。未连接远端或启动；HBM 仍待单独核实。


## 2026-11-10 — 选择 PCGrad/CAGrad 对照的 GRPO 或 PPO 落点

- 改动范围：无代码改动。仅更新 `develop.md`，给出 baseline 设计建议。用户明确冻结现有 DTV 口径，不增加 policy-only mask 消融作为实施前提。
- 修改文件列表：`develop.md`。
- 建议：为当前 GSM8K rebuttal 优先在同一 GRPO 路径做 groupwise per-completion PCGrad/CAGrad。固定同题4条、原 rollout/advantage 与 LoRA，变换 policy 梯度后补全样本 KL，再走原 AdamW/clip。两种新方法保留 all-sample KL，而已发表 DTV score-policy/full-mask 保持历史定义，按方法级对比披露区别。
- 对照理由：当前 PPO 路径用 critic/GAE，普通 on-policy PPO 本身不提供持久多任务划分。若已有真实多任务 PPO，可作为独立 task-gradient 实验，但不能替代同 GRPO 目标的直接对照。
- 实现顺序建议：先 PCGrad，复用逐 completion 梯度，随机投影次序可复现、按原4条求平均。CAGrad 复用同样输入，通过4×4 Gram 求组方向，冻结 c/solver/缩放和退化处理；c=0/no-op 校验退化 Vanilla。
- 验证命令与结果：读取本地 PPO critic/GAE 路径及现有 policy-only LOO 的 KL 分解，复核 DeepSeekMath 与两篇梯度论文，`git diff --check -- develop.md` 通过。尚未实施或运行新 baseline。


## 2026-11-10 — 澄清 PCGrad/CAGrad 对 GRPO KL 的可选处理

- 改动范围：无代码改动。仅更新 `develop.md`。
- 修改文件列表：`develop.md`。
- 结论：两种算法均可直接接收逐 completion 的 policy+beta*KL 完整梯度。此时 KL 参与冲突判断和更新方向变换，聚合后不能再次加 KL。policy-only 变换再加全样本 KL 是另一种适配，便于对齐投稿 DTV 的评分信号。两篇原文均未规定 GRPO reference-policy KL 的拆分口径。
- 对照边界：用户冻结 DTV。full-gradient PCGrad/CAGrad 是合理的独立 baseline，需披露其冲突依据含 KL，与 DTV policy-score/full-mask 的判据不同。PCGrad 修改各局部梯度的冲突分量，CAGrad 联合寻找靠近平均的一个更新方向。
- 验证命令与结果：按此前已核对的 PCGrad Algorithm 1、CAGrad Eq.(3) 与本仓库 GRPO loss 分解复述，`git diff --check -- develop.md` 通过。未实施新 baseline。


## 2026-11-10 — 核对 PCGrad 当前/参考梯度及 GRPO KL 影响的可测性

- 改动范围：无代码改动。仅更新 `develop.md`。
- 修改文件列表：`develop.md`。
- 算法口径：PCGrad 对每条完成的当前投影副本，按随机排列逐次对照另外三条的原始梯度。CAGrad 以组平均为中心，优化一个共同方向，最差目标可随候选方向变化。DTV 对负分 completion 做本次更新的完整梯度 mask，LOO 有最低保留规则。
- 本地实证边界：Python 解析五份现有 policy-only LOO selection JSONL，记录的 policy self norm² 为零的 completion 21727/55280（39.30%），四条均零的组 5416/13820（39.19%）。日志未记录同 rollout 的 total/KL 梯度，不能推断实际冲突翻号率。解析示例验证 3% 相对 KL 梯度即可在近正交 pair 把 -0.02 内积变为 +0.01，仅为说明。
- 配对诊断设计：同 checkpoint/rollout/advantage 固定，复用 `utility_runtime.gradients(host, full=...)` 取 p 与 t，k=t-p 已含 beta。分别比较组内六 pair 符号、KL/Policy 范数和两种最终方向 `F(p)+mean(k)` 对 `F(t)`，固定 PCGrad permutation 或 CAGrad c/solver。可用独立 clean 固定 rollout loss 做局部同起点更新评估。
- 验证命令与结果：读现有 utility runtime 及日志字段、运行 Python 只读计数与合成例；`git diff --check -- develop.md` 通过。未执行模型/TPU 或实施新 trainer。
- 风险/待办：真实 KL 影响仍需服务器同 checkpoint 配对测量，且局部方向变化不能单独代表最终 accuracy。


## 2026-11-10 — 确认 PCGrad 随机性与 rebuttal KL 口径

- 改动范围：无代码改动。仅更新 `develop.md`。用户本轮仅需理论解释和一套可说明的 baseline 定义，不做 KL 额外实验。
- 修改文件列表：`develop.md`。
- 理论核对：PCGrad Algorithm 1 随机遍历其他原始梯度，最终方向由依序投影和聚合计算；顺序可影响结果。GRPO 的 KL 是训练策略相对 reference policy 的分布偏离惩罚，beta 加权其梯度，既可能改变方向也可能改变大小，不等价于学习率或参数步长约束。
- 推荐口径：对组内 policy-only 梯度做 PCGrad/CAGrad，聚合后加一次原 batch 平均 beta*KL 梯度，再执行原 clipping/AdamW。原因是冲突信号与当前 DTV 的 policy-score 一致，KL 作为原 GRPO 正则保留。按方法级对比披露 DTV 现有 full-mask 与新 baseline 的 all-sample KL 范围。若选择 full-gradient 版本，KL 会参与冲突判据和向量变换。
- 验证命令与结果：核对 PCGrad 原文 Algorithm 1 及 DeepSeekMath §4.1 的 reference KL loss，`git diff --check -- develop.md` 通过。
- 风险/待办：本条是理论口径建议，无实证优劣结论。

## 2026-11-10 — 澄清四条 completion 的 PCGrad 比较次数

- 改动范围：无代码改动，仅更新 `develop.md`。四条 completion 各自作为当前项，按随机顺序与其余三条原始梯度比较，共 12 次有向检查。负内积才触发投影。
- 验证：按此前查阅的 PCGrad Algorithm 1 核对双层循环，`git diff --check -- develop.md` 通过。无新增实验。


## 2026-11-10 — 新增 GSM8K PCGrad / CAGrad opt-in baselines

- 改动范围：同 prompt 四条 completion，新增独立 PCGrad 投影与 CAGrad 求解模块、共享 actor trainer 和 opt-in 路由。默认只处理 policy 梯度，保留完整 batch KL；include-KL 可选。
- 当前修改文件：`tunix/rl/pcgrad.py`、`tunix/rl/cagrad.py`、`tunix/rl/gradient_conflict_trainer.py`、`tunix/rl/rl_cluster.py`、`my_example/config.py`、`develop.md`。
- 验证与待办：启动器、数值/集成验证待补。默认路径使用普通全 batch 梯度加 policy 修正量，避免两份 per-completion gradient tree。CAGrad 在四条候选的低维 Gram 空间枚举原问题活动约束，待与独立参考求解器对照。

- 完成文件：`tunix/rl/pcgrad.py`、`tunix/rl/cagrad.py`、`tunix/rl/gradient_conflict_trainer.py`、`tunix/rl/rl_cluster.py`、`my_example/config.py`、`my_example/rebuttal/run_gradient_conflict_baseline.sh`、`tests/rl/gradient_conflict_test.py`、`develop.md`。原 DTV、flip、RobustTrainer、RLTrainingConfig 和原 CLI/launcher 未变。
- 算法与入口：每题四条保持原 rollout/advantage。PCGrad 以每个原始梯度为参考、按可复现随机顺序在 Gram 系数中投影，再按四条平均。CAGrad 在归一化 FP32 4×4 Gram 中枚举 15 个 active sets 求 Eq.(3) 原问题，默认 c=.5、无额外缩放。使用最小范数活动梯度作为等值面的计算基准，缓解弱梯度被相消。独立 launcher 参数 `pcgrad|cagrad`、`--include-kl`、`--cagrad-c`、`--dry-run`。include-KL 完整梯度直接变换；默认普通 batch full 梯度加 policy 修正，保留全 KL。
- 验证命令与结果：`XLA_FLAGS=--xla_force_host_platform_device_count=4 JAX_PLATFORMS=cpu TUNIX_CONFLICT_TEST_ISOLATED=1 /tmp/dtv-rebuttal-venv/bin/python -m unittest discover -s tests/rl -p gradient_conflict_test.py` 9 项通过。含 PCGrad 直接向量对照、CAGrad 独立 SciPy primal oracle、弱梯度回归、四设备 NNX LoRA 两种 KL 更新、c=0、实际 opt-in/Vanilla/Robust 路由、launcher 参数。额外 100 组归一化随机/近重复/弱/零梯度压力复核，最大目标差 4.59e-8、半径超出 2.03e-8。初次压力中独立 SLSQP 过紧容差导致 line search 失败，放宽到 1e-9 后全量比较，并修复 CAGrad 大梯度基准的 FP32 相消。既有 DTV-flip 四CPU隔离回归 25 项通过。`bash -n`、两方法 `--dry-run`、py_compile、ruff E9/F、`git diff --check` 通过。
- 风险/待办：本地测试使用 JAX 0.12/Flax 0.12 和显式隔离 trainer 基类导入。真实服务器 JAX 0.8.1/TPU 编译、显存及端到端训练尚未运行。CAGrad 活动集求解受 FP32 和 rank 容差影响。未提交/推送，未动用户既有 rebuttal 改动。

## 2026-11-10 — 准备 GSM8K PCGrad / CAGrad 单 worker smoke

- 改动范围与文件：新增 `my_example/rebuttal/test_gradient_conflict_smoke.sh`，同步 `develop.md`。复用正式 baseline launcher，在空闲 worker 核对单 JAX process、4 个本地 TPU 设备后顺序运行 PCGrad、CAGrad。两者均为 clean seed5、默认 policy-only 处理并保留全量 KL，CAGrad c=0.5；保留 4×4 rollout 和 256/768 长度，各做 2 次 actor 更新，训练前后各评测 4 题。
- 验收：两步 TensorBoard actor loss 和冲突诊断均有限，未跳过样本，PCGrad 有投影次数指标。校验 step-2 LoRA checkpoint、训练后 restore 路径、合并模型产物和 pre/post 评测 JSON；任一失败退出，`--check-only` 复查已通过队列。投影次数和 accuracy 可为零，测试只验证执行链。
- 验证命令与结果：新旧 launcher 分别 `bash -n`，两种方法按 smoke 参数 `--dry-run`，`git diff --check` 通过。使用模拟 TensorBoard 读入的合成产物验证 `--check-only` 通过完整目录并拒绝未结束队列、非有限指标。四设备 CPU 隔离 `gradient_conflict_test.py` 9 项复跑通过。
- 风险与待办：本机未运行真实 TPU smoke，需检查服务器磁盘能保留两份合并模型、两套 checkpoint 及模型缓存。服务器真实 TensorBoard 写出、JAX/TPU 编译及 HBM 由 smoke 验收。未提交或推送，待用户运行并回传两个 PASS，再准备正式实验。

## 2026-11-10 — 正式 clean GSM8K wall-clock 三路结果通过

- 改动范围：无代码改动；仅更新 `develop.md`。用户回传 `20261110_062839` 的三条 checker PASS；同一 worker、clean seed13、diagnostics off，15 warmup 后各完成 50 个计时迭代和 50 次实际 optimizer 更新。所有测量窗口内均无记录到的 XLA 编译事件，三条报告的 reviewer_timing_eligible=true。
- 测量结果：Vanilla/DTV/DTV-Loo 总计 353.553770/415.212241/387.899545 s，均值 7.071075/8.304245/7.757991 s，生成 token 数 186383/192416/179292，端到端 token/s 为 527.170167/463.416009/462.212452。相对 Vanilla 的额外墙钟为 17.4396% 和 9.7144%。
- 范围：单 seed/单早期窗口，不是 691 步全作业或跨 seed 均值；生成长度不同，不把总耗时差解释为纯 valuation 差。HBM 仍待独立 runtime/XProf 覆盖核验。
- 验证：据用户原始 JSON 复算相对墙钟、token 数和吞吐差，`git diff --check -- develop.md` 通过；未访问远端或重新运行。

## 2026-11-10 — 提供正式 HBM memory-only nohup 命令

- 改动范围：无代码改动；仅更新 `develop.md`。复用 ziao1 worker0 的正式 timing 目录 `20261110_062839`，在独立进程顺序采 Vanilla/DTV/DTV-Loo 的 clean seed13、`memory/off`、各 15 warmup + 50 measured，不重跑或覆盖 timing。
- 验证与待办：核对现有 launcher 和跨模式 checker；队列片段 `bash -n`、`git diff --check -- develop.md` 通过。用户先查看 smoke trace 覆盖与磁盘，再手动启动；结束后核对六组可比性，独立核验 XProf 窗口、四设备与常驻分配。未连接远端或启动；累计高水位不冒充正式峰值。

## 2026-11-10 — 解释 HBM smoke PASS 与峰值核验的区别

- 改动范围：无代码改动；仅更新 `develop.md`。只读核对 checker：memory smoke 的 PASS 检查四设备报告条目与 XPlane 文件存在，不核实 trace 是否记录每颗芯片的运行时总 HBM 或已驻留的分配。说明 `df -h` 只用于检查保存 trace 的磁盘容量，与 TPU HBM 无关。
- 验证与待办：核对 `check_run` 与 `memory_report`，`git diff --check -- develop.md` 通过；先看既有 smoke 的 `memory.json` 可辨别 runtime counter 情况，但不能代替 XProf trace 覆盖核验。未访问远端或启动正式采集。

## 2026-11-10 — 解读 DTV-Loo smoke 的 TPU allocator 计数

- 改动范围：无代码改动；仅更新 `develop.md`。用户回传 DTV-Loo smoke 四设备计数可用；allocator 最大累计 in-use 为 3,158,639,616 B（2.94 GiB），每设备 reserved 高水位为 44,734,349,312 B（41.66 GiB），两者口径不同，不能相加或等同窗口总 HBM。仅设备 0 的 in-use 高水位在窗口内增加 52,224 B，其余未刷新；verified window peak 仍为 null。
- 验证与待办：核对用户报告及 OpenXLA XProf Memory Profile 文档，`git diff --check -- develop.md` 通过。优先打开已有 smoke XPlane 检查 per-device 窗口峰值和常驻覆盖，再跑 15+50 正式 memory 采集；未访问远端、未启动或填入 reviewer HBM。

## 2026-11-10 — XProf 查看器缺失时使用隔离环境

- 改动范围：无代码改动；仅更新 `develop.md`。用户 worker0 报 `xprof: command not found`，提供在独立临时 venv 安装官方 PyPI xprof、读取已有 DTV-Loo smoke trace、通过 SSH 端口转发访问的命令。训练 venv 不安装或升级任何依赖，不重跑 smoke。
- 验证与待办：核对 OpenXLA XProf 安装和查看命令，`bash -n`、`git diff --check -- develop.md` 通过；未执行远端安装或打开 trace。待用户看到 Memory Profile 后核验窗口和四设备覆盖。

## 2026-11-10 — XProf smoke 显示 HBM 窗口峰值

- 改动范围：无代码改动；仅更新 `develop.md`。用户截图的 XProf v2.24.2、DTV-Loo smoke、Memory ID 0 显示 Profile-window Peak 44.60 GiB（stack reservation 41.66 GiB + heap allocation 2.94 GiB），区别于单独的 lifetime peak heap。截图仅展示设备 0，非四设备或正式 50 步峰值。
- 验证与待办：核对截图和 `grpo_benchmark.py` 的窗口内自动 trace 采集、窗口外峰值核验路径；`git diff --check -- develop.md` 通过。可直接运行此前正式 memory-only 队列，完成后逐设备读取窗口峰值并取最大；不需要边跑边开网页，未执行远端任务。

## 2026-11-10 — 澄清 HBM 运行时采集和事后读取

- 改动范围：无代码改动；仅更新 `develop.md`。现有 memory-only 命令在预热后、正式第 16–65 步运行期间采集 trace，末步完成后停止并落盘；XProf 网页事后读取文件，不参与记录，无需边跑边打开或点击 Capture Profile。
- 验证：只读核对 `grpo_benchmark.py` 的 trace 起止与报告路径，`git diff --check -- develop.md` 通过。未运行远端采集；正式峰值待逐设备读取。

## 2026-11-10 — 给出无需网页的 HBM 读取方法

- 改动范围：无代码改动；仅更新 `develop.md`。训练 `stdout.log` 不写 XProf 窗口峰值，`memory.json` 的 allocator 高水位不是窗口总 HBM。给出用既有独立 XProf 环境将已完成 XPlane 转成 Memory Profile、逐设备读取同一时间点 stack+heap 峰值的终端命令。
- 验证与待办：核对本地 `memory_report`、XProf 转换入口及 Memory Profile schema；`git diff --check -- develop.md` 通过。未执行远端命令或读取实测 trace。先用 DTV-Loo smoke 设备 0 对照网页的 44.60 GiB；正式值仍需核对四个 HBM 设备及窗口覆盖后再报告。

## 2026-11-10 — 确认 PCGrad / CAGrad 单 worker smoke 并准备正式 seed5

- 改动范围：无代码改动。仅更新 `develop.md`，给出在同一空闲 worker 顺序运行 PCGrad、CAGrad 的 seed5 正式队列。
- Smoke 验收：用户回传 `gradient_conflict_smoke.woChXW` 的队列退出码 0，两个方法均通过 step 1/2 指标、零样本丢弃、checkpoint、合并模型及训练前后评测检查。PCGrad 两步平均投影次数为 5、5.75，CAGrad 两步方向改变量范数为 2.23036、4.87023。末尾手动 `--check-only` 打印用法，对应目录参数未传入有效值，队列的自动检查已通过。4 题准确率仅用来检查评测流程。
- 正式配置：clean seed5、policy 梯度冲突处理加全量 KL、CAGrad c=0.5；复用已提交 launcher 的 4×4、691 更新、1319 题评测，独立输出目录，任一训练失败停止队列。
- 验证与待办：启动片段及内层队列分别 `bash -n`，两种正式命令 `--dry-run` 和 `git diff --check -- develop.md` 通过。未连接服务器或启动正式训练，待用户确认磁盘空间后手动运行。

## 2026-11-10 — 准备 PCGrad / CAGrad Mismatch-20% seed5 正式队列

- 改动范围与文件：无代码改动，仅更新 `develop.md`。沿用 `gradient_conflict_smoke.woChXW` 两组自动验收通过的结果。手动复查可直接传实际 smoke 目录。
- 启动配置：在 `t1v-n-b69a87ca-w-0` 的同一 worker 顺序执行 PCGrad、CAGrad；实验和奖励扰动 seed 均为 5，训练 prompt group 按 0.2 阈值选中后反转组内奖励排序，pre/post 仍评测原 GSM8K test。正式预算为 4×4、691 更新、1319 题 pre/post；默认 policy 梯度冲突处理并保留全量 KL，CAGrad c=0.5。新队列下每方法独立输出，记录 PID、日志及退出码，失败即停止。
- 验证与待办：核对现有训练态 reward-rank reversal 入口；外层与后台队列分别 `bash -n`，两个 launcher `--dry-run` 核对种子、噪声、训练预算、KL 和单 worker 变量，`git diff --check -- develop.md` 通过。未执行服务器命令；实际 Mismatch-20% 长训练和结果待确认。

## 2026-11-10 — 排查正式 HBM trace 的空设备峰值

- 改动范围：无代码改动，仅更新 `develop.md`。用户在同一 XProf 环境成功复现 smoke 设备 0 的 44.60 GiB；正式 Vanilla 的旧提取命令过滤后得到空字典，尚无法区分 XProf 原始 allocator map 为空与实际 ID 非 0–3。
- 验证与待办：复核 launcher、trace 起止与现有 checker；checker 不验证 trace 的内存事件覆盖。提供离线复查三组原始 allocator ID、窗口峰值及设备库存的命令，不重跑，不把空数据当作零 HBM。`git diff --check -- develop.md` 通过；正式 trace 根因与覆盖待用户回传。

## 2026-11-10 — 区分 TPU HBM 容量与测量窗口峰值

- 改动范围：无代码改动，仅更新 `develop.md`。用户回传正式三组的 XProf `memoryIds` 和 allocator map 均为空，排除仅为 ID 过滤问题。正式峰值不可得；Smoke 的设备 0 峰值 44.60 GiB 不代替正式三组。
- 验证与待办：核对 Google Cloud 的 v5p 芯片与主机规格、XProf 的窗口指标定义及用户输出；`git diff --check -- develop.md` 通过。单 worker 的规格容量约 380 GiB（四芯片合计）不是实际峰值，正式 HBM 如需报告则待查采集；无需重跑 wall-clock。

## 2026-11-10 — 核查 DTV-Loo 正式 HBM JSON 与补采方案

- 改动范围：无代码改动，仅更新 `develop.md`。正式 DTV-Loo 四设备窗口首尾 allocator 快照完全相同，设备 0 的 2.16 GiB in-use、2.94 GiB lifetime in-use peak、41.66 GiB reserved 均不是窗口总峰值；`verified_*` 为空符合报告设计。
- 验证与待办：复算附件单位并核对 `before_iteration`、`memory_report` 和 `check_run`；profiler 在第 16 步前才开启，是否因 TPU 预热期间完成关键分配仍待对照。优先离线检查已有三组短 smoke 的四设备峰值；若采用短窗口补充报告，和 50 步计时窗口分开标注。若需同一 50 步 HBM 窗口，先验证提前开始的 trace 能涵盖驻留分配及正式窗口。`git diff --check -- develop.md` 通过。未运行远端命令。

## 2026-11-10 — 核对三方法短窗口 XProf HBM 峰值

- 改动范围：无代码改动，仅更新 `develop.md`。用户回传的 clean GSM8K seed13 smoke（1 步预热、2 步采样）三组均有四个 TPU 的 XProf allocator 峰值。各组最高单设备峰值都在设备 0，Vanilla/DTV/DTV-Loo 分别为 13.550/44.592/44.604 GiB；后两者约为 Vanilla 的 3.29 倍。
- 验证与限制：根据用户输出复算倍数并核对 XProf 窗口定义；`git diff --check -- develop.md` 通过。数值仅作为短窗口观察到的 XProf 峰值，不能推断第 16–65 步、完整训练或开销具体归因；正式 50 步 wall-clock 仍单独有效。未运行远端命令。

## 2026-11-10 — 汇总 GSM8K 墙钟、输出长度与 HBM 实测

- 改动范围：无代码改动，仅更新 `develop.md`。汇总正式 `timing/off`（15+50）与独立 HBM smoke（1+2），未混用 smoke timing、正式 HBM 空 trace 或 allocator lifetime 计数。相同方法顺序均为 Vanilla/DTV/DTV-Loo。
- 正式时间与工作量：warmup 272.229550/378.264110/378.138401 s，50 步平均 7.071075/8.304245/7.757991 s，边界中位 9.109997/10.240740/9.221225 s。50 步各有 200 次 prompt 访问、800 条 completion；分别 186383/192416/179292 个非 padding、去 stop EOS token，平均每条 232.97875/240.52000/224.11500 token，端到端吞吐相对 Vanilla 为 0%/-12.0937%/-12.3220%。正式测量窗口内没有记录到可归属的 XLA 完成事件。
- HBM smoke：设备 ID 0/1/2/3 的峰值（GiB）分别为 [13.550,13.545,13.545,13.545]、[44.592,44.587,44.587,44.587]、[44.604,44.599,44.599,44.599]。短采集生成 5111/5149/5122 token，三组均在第 2 步记录到 XLA 编译；不作为稳态 HBM 或正式时钟。较 Vanilla 峰值多 31.042/31.054 GiB，所有组 XProf 显示容量 95.743 GiB/芯片。
- 验证与待办：对照用户正式 JSON、smoke 附件、XProf 峰值输出、launcher/config 和 benchmark 字段并复算。`git diff --check -- develop.md` 通过。逐步 token 总量和时间、加载细分及版本留在服务器原始文件；当前报告不保存每条 completion 或 prompt 的长度分布。未访问远端。

## 2026-11-10 — 准备 ziao1 双 worker 补齐 PCGrad/CAGrad Mismatch-20% 四 seed

- 改动范围：无代码改动，仅更新 `develop.md`；提供 worker0 从 `origin/for_GRPO_8kBaseline` 快进、按同一提交打包已跟踪源码并通过 TPU VM SCP 同步 worker1 的命令。目标不依赖 Git，先验包 SHA256，保留同名旧源码备份，rsync 不删除、不覆盖环境、数据、凭据或 logs；确认同步源码内容相同。
- 启动配置：按物理 hostname 让 worker0 跑 CAGrad、worker1 跑 PCGrad，每个 worker 顺序跑 0/13/21/42，实验和噪声 seed 同值、mismatch=0.2。沿用 seed5 launcher 的 policy 冲突处理、全量 KL、CAGrad c=0.5、单 worker 4 TPU、原训练评估预算。固定后台队列路径；run 目录保留原标签与日期时间，无随机或 PID 后缀。
- 验证与待办：核对历史主机与官方 gcloud SCP/SSH 参数，检查命令片段和 launcher `bash -n`，8 组 `--dry-run` 验证 method、seed、mismatch、KL 模式、c 和 checkpoint 路径；`git diff --check -- develop.md` 通过。未登录、拉取、同步、初始化 TPU 或启动训练；远端 SSH、目录权限和空间仍需用户执行确认。

## 2026-11-10 — 核对提交状态及两条独立四 seed 启动命令

- 改动范围：无代码改动，仅更新 `develop.md`。本地 `HEAD` 和 `origin/for_GRPO_8kBaseline` 跟踪引用均为 `2ab43e2`，未提交的是文档，不需重新提交训练源码。提供只提交日志的可选命令及分别限定 worker0 CAGrad、worker1 PCGrad 的后台队列。
- 验证与待办：核对旧 seeded launcher、新 launcher 和共享 `RewardRankNoiseGRPOLearner`；0.2 是固定 prompt hash 阈值，只在训练内反转入选组奖励排名，并非强制每批恰好 20%，评估不受污染。两段外层及后台 shell 均通过 `bash -n`，`git diff --check -- develop.md` 通过。实际远端分支、同步和训练仍由用户操作；未提交或推送。

## 2026-11-11 — 核对 DTV flip10% 启动并设计按更新步控制频率

- 改动范围与文件：无代码改动，仅更新 `develop.md`。核对 `my_example/run_dtv_flip.sh`、下游 GRPO launcher、DTV flip trainer 和 actor 更新计数。现行 `TUNIX_DTV_FLIP_MAX_FRACTION=0.1` 为累计 completion 翻转上限，默认每步运行 DTV 评分，4×4 时前五步配额为 1/2/1/2/2。提供现行 clean seed5、batch DTV、单 worker 启动命令。
- 设计：拟加正整数 frequency，默认 1，按 1-based actor optimizer update `1, 1+f, 1+2f, …` 启用 flip。其他步复用普通 batch 完整梯度和同一个 clipping/AdamW 状态，跳过逐样本评分。建议比例预算只累计启用步的 completion，未用整数名额不追补；同时记录启用步和全部步的实际翻转率。固定 4×4 时，f=2 或 3 的长期全训练比例上限分别约为 5% 和 3.33%。恢复时需要保存步数相位并检查 frequency 与预算口径。
- 验证与待办：两个现有 launcher 和建议启动片段 `bash -n` 通过。用模拟下游核对 `dtv batch` 默认 0.1、`dtv-loo group` 显式 0.2、方法标记和输出路径透传。`git diff --check -- develop.md` 通过。频率与配额分母待定稿，未实现或运行 TPU。

## 2026-11-11 — 明确启用步使用逐 batch flip 上限

- 改动范围与文件：无代码改动，仅更新 `develop.md`。根据用户澄清，启用步对当前 batch 单独计算 `floor(k × completion_count)`，只翻最低负分，批间不累计配额或小数余量。跳过步不参与配额，使用普通完整梯度更新。当前 16 条 completion、k=0.1 时，每个启用步最多翻 1 条。
- 验证与待办：核对现有 `select_flips` 的累计余量和 launcher 的 4×4 配置，`git diff --check -- develop.md` 通过。逐 batch 配额和频率仍是设计；现有运行采用累计预算。

## 2026-11-11 — 分析 flip 跳过步与累计配额

- 改动范围与文件：无代码改动，仅更新 `develop.md`。现有 k=0.1 在每批 16 条时分配 1/2/1/2/2，只结转取整余量，负分不足时未用整数配额失效。
- 分析与验证：对照 `select_flips` 及文档，按 frequency=2 手算前五步。仅启用步计数并暂停小数余量时配额为 1/0/2/0/1；若跳过步也计入且把其配额转给下一启用步，则为 1/0/3/0/4；逐 batch 硬上限为 1/0/1/0/1。`git diff --check -- develop.md` 通过。是否允许单个启用 batch 超过 10% 仍影响选择，未实现频率。

## 2026-11-11 — 设计 DTV flip 每批最近偶数配额

- 改动范围与文件：无代码改动，仅更新 `develop.md`。旧累计配额保留用于复现实验。拟议每批配额用当前实际 completion 数乘目标比例 k，取最近偶数，等距时向上，配额不跨步结转。启用步优先翻最低负分，实际翻转数受候选数限制，可为奇数；跳过步使用普通更新且配额为零。
- 验证与待办：对照当前选择与日志字段，用 Python 精确有理数复算 k=0.1 时 B=16/32/64/512 的配额为 2/4/6/52，实际配额比例为 12.5%/12.5%/9.375%/10.15625%。若统一向上取偶数，B=64 会给 8。拟记录 k、frequency、逐批配额与实际数，并用实际翻转数除以实际处理数报告整体比例；另可核对启用步比例。`git diff --check -- develop.md` 通过，设计尚未实施。

## 2026-11-11 — 明确固定 batch flip 配额的对比口径

- 改动范围与文件：无代码改动，仅更新 `develop.md`。固定 batch 大小与 k 时，各启用步获得相同配额，消除累计余量造成的 1/2 个名额交替。负分候选数会使实际翻转数低于配额。
- 验证与待办：用当前 B=16、k=0.1 的每启用步 2 个名额复核。报告应同时给出 frequency、每启用 batch 的配额和实际翻转总数或比例。比较 frequency 时，启用时点和全训练翻转量都会变化。`git diff --check -- develop.md` 通过，尚未实现。

## 2026-11-11 — 区分 flip 配额上限和实测比例

- 改动范围与文件：无代码改动，仅更新 `develop.md`。旧版实际翻转数是逐步配额与负分候选数的较小值，累计上限为 `floor(k × 累计 completion 数)`。零负分时翻转数为零，整数配额不追补。
- 验证与待办：按现有 `select_flips` 复核。拟议逐 batch 规则中，k 是取整前目标，报告需标明取整后的配额及实际翻转率。`git diff --check -- develop.md` 通过，尚未实施。

## 2026-11-11 — 设计累计与逐 batch flip 共用频率控制

- 改动范围与文件：无代码改动，仅更新 `develop.md`。旧 `TUNIX_DTV_FLIP_MAX_FRACTION` 保持累计语义，拟议 `TUNIX_DTV_FLIP_BATCH_FRACTION` 选择逐批最近偶数配额，`TUNIX_DTV_FLIP_FREQUENCY` 对两种配额生效，默认 1。先决定当前 actor 更新是否启用，再按所选规则分配配额。跳过步复用普通 batch 梯度与同一个优化器，旧累计配额只在启用步推进，已有小数余量暂停。
- 验证与待办：核对 `DTVFlipTrainer` 的 JIT、配额元数据以及 actor 步数/梯度累积路径。当前 16 条与 frequency=2 时，旧配额 1/0/2/0/1，新配额 2/0/2/0/2。后续需验证 JIT 动态步数、跳过步与普通更新的等价、旧默认和旧 checkpoint 兼容、恢复时频率相位和计数。`git diff --check -- develop.md` 通过，未实施或运行 TPU。

## 2026-11-11 — 实现 DTV flip 逐 batch 偶数配额与更新频率

- 改动范围与文件：`tunix/rl/dtv_flip_trainer.py`、`my_example/run_dtv_flip.sh`、`tests/rl/dtv_flip_trainer_test.py`、`docs/dtv_flip.md`、`develop.md`。新增 `TUNIX_DTV_FLIP_BATCH_FRACTION` 和两种模式共用的 `TUNIX_DTV_FLIP_FREQUENCY`。旧命令默认累计配额、频率 1，旧 v1 checkpoint 可继续按原配置恢复。
- 实现：JIT 用 optimizer 调用数和恢复的 actor step 计算频率，梯度累积的各 micro-batch 共用启用相位。跳过步直接计算普通 batch 梯度，共用原 optimizer，累计配额及余量暂停。新模式取最近偶数，等距时向上，批间不转移；两模式都只翻最低负分。JSONL 记录配置、配额、实际翻转数、启用步和全程两个实测比例。新 checkpoint 校验配置并恢复计数。
- 验证：`XLA_FLAGS=--xla_force_host_platform_device_count=4 JAX_PLATFORMS=cpu TUNIX_FLIP_TEST_ISOLATED=1 /tmp/tunix-flip-frequency-venv/bin/python -m unittest discover -s tests/rl -p dtv_flip_trainer_test.py` 29 项通过。含新旧配额序列、运行时跳过评分、同一 AdamW 状态下的梯度更新、四设备梯度累积、旧元数据兼容和真实 Orbax 相位恢复。另通过 BF16 LoRA 嵌套输入小测、9 项 CPU 隔离 PCGrad/CAGrad 回归、`bash -n`、Ruff `E9,F` 和 `git diff --check`。
- 风险与待办：验证使用 JAX 0.8.1、Flax 0.12.1 的 CPU 隔离环境。真实 TPU 的两条 JIT 分支编译和 GSM8K 端到端仍待服务器验证。

## 2026-11-11 — 准备 Eric v5p-8 的 clean GSM8K 固定 batch flip

- 改动范围与文件：无代码改动，仅更新 `develop.md`。提供本地显式提交清单与推送命令，以及在已登录的 Eric v5p-8 单 worker 上快进拉取并 nohup 启动的命令。服务器仓库按 `$HOME/Project_8k/tunix`，复用 `.venv_jax081` 或 `.venv`。
- 启动配置：沿用最近 clean seed5 的 `dtv batch`、accuracy reward、4×4、691 更新、完整 1319 题 pre/post 与 launcher 默认长度 256/768。新 `TUNIX_DTV_FLIP_BATCH_FRACTION=0.1`、`TUNIX_DTV_FLIP_FREQUENCY=2`，全新目录。第 1、3、5 步启用，每步最多翻 2 条负分；偶数步普通更新。独立保存提交 SHA、PID、退出码和产物。
- 验证与待办：本地提交片段、服务器片段及其 nohup 内层均通过 `bash -n`，`git diff --check` 通过。未执行提交、推送或连接节点。首次真实 TPU 运行需核对 JSONL 的启用序列和 2/0/2 配额。

## 2026-11-11 — 盘点 GSM8K baseline 梯度路径与成本测量优先级

- 改动范围：无代码改动，仅更新 `develop.md`。原表 7 个 baseline 配置（Vanilla、Random/Reward 各 5%/10%、LearnAlign、GradAlign），rebuttal 新增 5 个（PODS、GRPO+DS、Norm Top-50%、PCGrad、CAGrad），共 12 个配置、10 个 baseline 家族；加 DTV 和 DTV-Loo 为 14 个正式对比配置。DTV-flip 和历史消融不计入，不代表全部正式种子已完成。
- 核对结果：Random/Reward 虽不依赖梯度评分，当前 FixedFilterTrainer 会临时生成一棵完整 per-completion 梯度树。Norm 与正式 DTV/LOO 的源码分别计算 full 和 policy 两棵逐条梯度树；PCGrad/CAGrad 默认使用逐条 policy 梯度、一个聚合 full batch 梯度与小 Gram 矩阵；LearnAlign/GradAlign 仅在选择阶段临时分块求逐条梯度，长期保存的是低维投影特征。Vanilla/PODS/DS 无额外逐条梯度树。源码逻辑不能确定 XLA 实际缓冲峰值，旧压力测试不与 XProf 窗口峰值混用。
- 验证与待办：静态核对正式路径、launcher、selector/curriculum 和现有 benchmark 白名单；`git diff --check -- develop.md` 通过。成本补测优先 Norm、PCGrad、CAGrad、DS；DS 须含被拒生成，alignment 须跨选择阶段。未改 benchmark、未运行 TPU 或生成新实测。

## 2026-11-11 — 澄清 group 梯度、PODS/DS 与 alignment 计时边界

- 改动范围：无代码改动，仅更新 `develop.md`。group 与 batch 是评分/选择范围，不是 DTV/LOO 的两种梯度；正式 group 版按回答用 policy 梯度评分、聚合入选回答的 full 梯度更新。Norm Top-50% 按 policy 梯度平方范数每题留二，同样以入选 full 梯度更新。
- 代码核对：PODS 按观测奖励选高方差子集并重算组内 advantage，普通聚合反传与训练 mismatch 排名反转是两回事。DS 在现有密集奖励上判断 `std>0`，不足四组时生成下一个完整 4×4 候选批，不追加 actor 更新；不凭无逐条梯度推断墙钟开销很小。
- 计时建议与验证：复核 curriculum 默认 LearnAlign 预热 300 prompts（4 prompts/步即 75 步）后一次全池选择、GradAlign 每 10 个 update 前选择。历史完整墙钟先标明 seed/评测/保存边界；补测 LearnAlign 一次完整选择阶段、GradAlign 对齐 5 个完整选择周期，并分别报 selector/更新、额外 rollout token 与阶段 HBM。对照共享 loss hook、两个 trainer、PODS/DS 和 alignment 源码，`git diff --check -- develop.md` 通过。未启动或修改训练。

## 2026-11-11 — 确认六 baseline 补测范围与 LearnAlign 摊销口径

- 改动范围：无代码改动，仅更新 `develop.md`。不补 Random/Reward filter；优先 GradAlign、PODS、GRPO+DS、Norm Top-50%、PCGrad、CAGrad。旧 benchmark 进入 `main.py` 的 benchmark 分支后禁用 checkpoint 并在模型导出前返回；仍保留日志/计量报告及 memory 模式的 XPlane。六方法尚未接入，尤其普通 alignment 入口仍保存模型；不能用原训练 launcher 代替 benchmark。
- LearnAlign 只按完整算法成本事后摊销：50×75/691≈5.427 个预热更新等效量，50×616/691≈44.573 个选择后更新等效量，还应计 50/691×一次完整 selector 耗时。不能实际缩为 5/45 步后称同口径实测，也不对 HBM 峰值做加权。优先使用用户保留的同口径完整墙钟，必要时另量全池选择阶段。
- 验证与待办：核对 `main.py` 提前返回、现有 launcher 与 Python 白名单、`alignment_main.py` 正常训练产物路径及 LearnAlign curriculum；复算系数，`git diff --check -- develop.md` 通过。六项可在接入和 smoke 验证后同 worker 串行排队，单独检查 trace 大小和显存事件覆盖；未修改训练或启动任务。

## 2026-11-11 — 接入六种 GSM8K baseline 的无 checkpoint 成本 benchmark

- 改动范围：`my_example/rebuttal/{grpo_benchmark.py,run_grpo_benchmark.sh,grpo_benchmark.md,gradient_norm_trainer.py}`、`my_example/{pods.py,dynamic_sampling.py,alignment_main.py}`、`my_example/alignment_baselines/{curriculum.py,gradient_features.py}`、`tunix/rl/{rl_learner.py,gradient_conflict_trainer.py}`、`tests/my_example/grpo_benchmark_test.py` 及 `develop.md`。仅 opt-in profiling，普通训练算法、超参、保存流程与 launcher 不变。
- 新测量：PODS、DS、Norm、PCGrad、CAGrad 的 timing 15+50、memory 1+2。GradAlign timing 20+50（5 完整周期），memory 0+1（首轮 selector 和首次更新）；绕过首 batch 形状探测对 lazy selector 的提前执行，分开统计 selector 和训练 token/时间。DS 含被拒与超额组的全部生成，PODS 验证 16 条生成/8 条更新。统一 clean seed13、原 691 步 LR schedule 和已有 benchmark accuracy reward 口径；旧记录的 reward override 不作假定。
- 磁盘与 HBM：两次检查所在卷默认至少 6 GiB 可用；不是 trace 上限，原 trace 不自动删除。XProf 离线工具强制四设备并分列 stack+heap，但不自动认定常驻覆盖。建议 9 GB 时先排 timing，再逐个采集并转移 trace。GradAlign 的首轮窗口与其他方法 1+2 分开标注。
- 验证与待办：16 项本地 CPU benchmark 单测（含六方法双模式 dry-run、DS/PODS 工作量、GradAlign lazy 周期、磁盘和 XProf 覆盖）、23 项 DS、2 项 alignment curriculum、9 项隔离 PCGrad/CAGrad、Ruff E9/F、shell 语法与 `git diff --check` 通过。完整 alignment/PODS 框架回归被本机缺 `metrax` 阻断。未连接 TPU、推送或实际训练；真实首轮 trace 大小、覆盖和 TPU 集成待服务器 smoke。LearnAlign 历史启动间隔 6:20:51 除 691≈33.07 秒/更新，属于含加载/评测/选择/保存导出的整次作业摊销，非纯训练或 50 步实测。

## 2026-11-11 — 区分 PODS smoke 与六方法正式计时队列

- 改动范围：无代码改动，仅更新 `develop.md`。用户贴出 PODS 短测的 `reviewer_timing_eligible=false` 及 `excluding_logged_compile_steps.iterations=1`；后者是去掉记录到编译的步之后的统计，不是正式队列的完成状态。六组正式 timing 由独立 nohup 块启动。
- 验证与待办：核对当前 launcher 默认窗口及 benchmark 输出字段，`git diff --check -- develop.md` 通过。以当前 `$BENCH/timing_queue.log`、退出码和实际 launcher/Python 进程确认状态，不用 `ps | grep seed` 推断；未访问远端或启动训练。

## 2026-11-11 — 提供六组正式墙钟只读汇总

- 改动范围：无代码改动，仅更新 `develop.md`。用户报告六组跑完；提供调用现有离线验收函数并打印每组窗口、时间、生成量、编译步及 DS/GradAlign 明细的命令。默认不混入 smoke、HBM 或历史 Vanilla。
- 验证与待办：核对 `check_run`、`check_comparable` 与 `summary.json` 字段，`git diff --check -- develop.md` 通过。未读取服务器实际结果，待用户回传汇总。

## 2026-11-11 — 合并 GSM8K 九方法正式墙钟

- 改动范围：无代码改动，仅更新 `develop.md`。合并旧 Vanilla/DTV/DTV-Loo 与新 PODS、GRPO+DS、Norm Top-50%、PCGrad、CAGrad、GradAlign 用户回传结果，50 步均值依次为 7.071/8.304/7.758/7.281/15.500/7.899/7.747/8.040/44.883 s。相对旧 Vanilla 为 1.000/1.174/1.097/1.030/2.192/1.117/1.096/1.137/6.347 倍；跨批次历史参照，不声称同一 worker/提交的配对比较。
- 验证与限制：按用户回传窗口总秒数复算比值。DS 102 个候选批、208 个丢弃组，生成 394630 token（旧 Vanilla 的 2.12 倍），窗口记录编译步 21/24。GradAlign 5 轮 selector 共 1920.858 s（85.6%），共 1039204 token，其中 866397 为 selector。旧 HBM 三组仍是短窗口，新六组尚未回传。`git diff --check -- develop.md` 通过，未访问 TPU。

## 2026-11-11 — 设计 Random/Reward 与 LearnAlign 补测

- 改动范围：无代码改动，仅更新 `develop.md`。Random/Reward 复用正式 group 固定比例路径，15+50 timing、1+2 HBM；5%/10% 为随机取整的期望过滤率。全量表测四个配置，若只需代表性成本则优先两种 10%，不冒称覆盖 5%。
- LearnAlign 阶段：默认 300 prompts/4 即 75 次真实训练更新，计入 691 步；一次完整全池 selector 后再做 616 次更新。普通 JIT 预热不同于这 75 步。拟测真实 75 步、全池 selector 与后续 50 步，分报，若按 616 步外推需标估算；已有整场墙钟可按实际完成更新数摊销，不与短窗口直比。HBM 分阶段采短 trace，不用整池长 trace，不把样本窗口最高值称整场峰值。
- 验证与待办：核对 `FixedFilterTrainer`、alignment config/curriculum 与 launcher 白名单，`git diff --check -- develop.md` 通过。尚未实现入口或启动远端任务。

## 2026-11-11 — 区分 LearnAlign 的同形状成本与模型状态

- 改动范围：无代码改动，仅更新 `develop.md`。5 与 75 步的单步 GRPO 路径相同，但分别经历 20/300 次 prompt 访问；固定 691 步调度时还处在 69 步学习率预热的不同侧。selector 从当时模型采样并计算正确率与梯度特征，因此同种信号不意味着同一信号或同一后续数据分布。
- 验证与边界：核对 curriculum、`p(1-p)`、梯度分块与 LR schedule；允许 5 步做同形状工程 pilot，不以此替代正式 75 步状态下的测量。`git diff --check -- develop.md` 通过；未执行 TPU。

## 2026-11-11 — 确定 LearnAlign 两列墙钟口径

- 改动范围：无代码改动，仅更新 `develop.md`。两列可分别报告选择前与选择后秒/更新，但一次性全池选择需单列总秒数或写入表注；全程均值须计入选择成本。其他方法没有 LearnAlign 专属的选择前训练阶段，不等于没有 benchmark 预热或 GradAlign 周期选择。
- 验证与待办：复核默认 75/616 更新划分及旧 50 步窗口，`git diff --check -- develop.md` 通过。现有整场日志不能单独恢复两个阶段的均值，未执行新计时。

## 2026-11-11 — 改用 LearnAlign 10+50 短窗口成本协议

- 改动范围：无代码改动，仅更新 `develop.md`。按用户决定，benchmark 专用提前学习改为 40 prompts / 10 次更新，以第 6–10 步平均报选题前墙钟；真实全池 selector 单独计时，完成后测第 11–60 步共 50 次更新。保留 691 步 LR schedule、选择池、selector rollout 和训练形状，不改正式 LearnAlign 的 75 步配置。
- 验证与待办：核对 `--learnalign-warmup-prompts` 和 curriculum 阶段边界；`git diff --check -- develop.md` 通过。该协议少跑 65 次提前训练，不减少全池 selector 工作量；标注为 10-step pre-learning cost probe，不冒称 75 步原方法实测。尚未实现或运行。

## 2026-11-11 — 设计 Random10/Reward10/LearnAlign benchmark 接入与分阶段 HBM

- 改动范围：无代码改动，仅更新 `develop.md`。固定过滤新增两个显式 benchmark 路由，复用 `FixedFilterTrainer` group 0.10，timing 15+50、memory 1+2；不写逐条诊断，窗口后聚合实际过滤比例。LearnAlign 复用独立 alignment 入口，仅 benchmark 设 40 prompts / 10 步，完整 selector 前后由 curriculum 发边界事件；保留 691 步调度，计前 6–10、完整 selector、后 11–60。
- HBM 方案：提前学习第 2–3 步与选题后第 11–12 步分别开短 trace、分目录和报告；后一窗口必须等全池 selector 完成后再启用。两份采集可独立排队以适应低磁盘。可选另采少量 selector chunks 作为第三个诊断窗口，不纳入两段 GRPO 峰值，不把部分窗口称整场峰值；四设备不足则显式缺测。
- 验证与待办：核对 benchmark 单窗口实现、固定过滤 env/诊断、LearnAlign lazy curriculum 和现有 selector hook；`git diff --check -- develop.md` 通过。待批准后实施与验证，未改 benchmark 或启动 TPU。

## 2026-11-11 — 实现 Random10、Reward10 和 LearnAlign 分阶段成本 benchmark

- 改动范围与文件：`my_example/rebuttal/{grpo_benchmark.py,run_grpo_benchmark.sh,grpo_benchmark.md}`、`my_example/alignment_main.py`、`my_example/alignment_baselines/curriculum.py`、`tunix/{rl/fixed_filter_trainer.py,sft/peft_trainer.py}`、`tests/my_example/grpo_benchmark_test.py`、`develop.md`。仅新增 benchmark 路径，正式训练配置、学习率调度及保存行为不变。
- 计量：clean seed13。Random/Reward 复用 group 10% 期望配额，计时 15+50、HBM 1+2；实际过滤数留在设备，窗口后批量读取。LearnAlign 提前训练 10 步，报第 6–10 步、一次完整 2,764×8 selector 及第 11–60 步；筛选不计入第 11 步。HBM 独立采第 2–3 与 11–12 步，后者等全池筛选结束才开 trace。两者均不覆盖 selector HBM。所有新增窗口不评测、不保存 checkpoint 或模型。
- 验证与待办：本地 `JAX_PLATFORMS=cpu python -m unittest discover -s tests/my_example -p grpo_benchmark_test.py` 18 项、`alignment_curriculum_test.py` 2 项、Ruff E9/F、`bash -n` 和 `git diff --check` 通过。完整 alignment 回归的两个用例和原 fixed-filter suite 因本地缺 `metrax` 无法执行，交由服务器 CPU 环境复验。未提交、推送、连接远端或初始化 TPU；真实 TPU 流程和 XProf 四设备覆盖待验证。短 trace 的 6 GiB 可用空间门槛不保证最终大小，需分开采集并保留或转移原始 trace。

## 2026-11-11 — 准备 Eric v5p-8 固定 batch flip clean 四 seed 队列

- 改动范围与文件：无代码改动，仅更新 `develop.md`。提供已登录 Eric 单 worker 后快进拉取和顺序执行 0/13/21/42 的命令。沿用 clean GSM8K、`dtv batch`、固定 batch 比例 0.1、频率 2、4×4、691 更新与 1319 题 pre/post，首步启用 flip。
- 输出：队列及各 seed 的 run 根目录均以各自的上海时间 `YYYYMMDD_HHMMSS` 结尾。保存独立日志、提交 SHA、队列 PID 和退出码，任一训练失败停止。
- 验证与待办：核对已提交的 launcher 与分支；外层及后台片段 `bash -n`、`git diff --check` 通过。模拟四 seed 正常完成及 seed13 失败，验证顺序、时间戳目录、日志与退出码。未连接服务器或实际启动训练。

## 2026-11-11 — 准备 ziao1 双 worker 的 CAGrad / PCGrad clean 五 seed 队列

- 改动范围与文件：无代码改动，仅更新 `develop.md`。同一 nohup 命令按 hostname 路由到 worker0 CAGrad、worker1 PCGrad，各按 5/0/13/21/42 串行。复用正式 GSM8K launcher、policy 冲突处理、CAGrad c=0.5、单 worker 4 TPU 及原 pre/post 评测与保存；显式关闭训练 reward rank reversal。
- 验证与待办：真实 launcher 的 10 组 `--dry-run` 均核对 seed、fraction=0、KL 模式、c、4 TPU、1319 评测预算和输出路径；外层及后台片段 `bash -n` 通过。队列禁止覆盖，run 路径为 `mismatch0_YYYYMMDD_HHMMSS`，检查每次运行的无反转日志和评测导出。未访问远端、初始化 TPU 或启动训练；执行前需确认各 worker 空闲及磁盘空间。

## 2026-11-11 — 解释 CAGrad c0p5 标签及约束

- 改动范围与文件：无代码改动，仅更新 `develop.md`。核对 `run_gradient_conflict_baseline.sh`、`tunix/rl/cagrad.py` 及 `gradient_conflict_trainer.py`：c=0.5 限制每题方向相对四条回答的平均 policy 梯度偏移范数，半径为平均梯度范数的 50%；不控制保留率、污染或学习率。policy 路径只改写 policy 梯度，仍保留原 batch KL。
- 论文来源：Liu et al. (NeurIPS 2021) Eq. (3) 定义此约束；[附录 B.3](https://arxiv.org/pdf/2110.14048#page=19) 记录 Meta-World SAC 在 {0.1, 0.5, 0.9} 中选择，MT50 用 0.5、MT10 用 0.9；0.5 亦出现在 §5.1 消融中。GSM8K 是组内 completion 级适配，clean 和 mismatch20% 固定相同的 c，不声称这是 GSM8K 调优结果或原文通用默认。
- 验证与待办：静态核对 launcher 默认值、求解约束及聚合路径；`git diff --check -- develop.md` 通过。未做超参扫描或启动训练。

## 2026-11-12 — 汇总 Random10/Reward10/LearnAlign 成本结果的只读命令

- 改动范围与文件：无代码改动，仅更新 `develop.md`。为用户指定的 `rebuttal_grpo_gsm8k_cost_filters_learnalign_seed13_clean_20261111_132552` 提供离线验收和 Markdown 行输出，追加到已有九方法表。LearnAlign 分列第 6–10 步、完整 selector、第 11–60 步，不把 selector 计为一次 optimizer 更新。
- 验证与限制：核对当前 `summary.json`、`check_run` 与 `check_comparable` 字段；相对 Vanilla 使用此前用户回传的精确 353.5537697679829/50 秒基准。跨批次历史参照，不假定同 worker/commit；新数据在服务器读取，不虚构结果。未连接服务器或启动 TPU。`git diff --check -- develop.md` 通过。

## 2026-11-12 — 修正空 BENCH 的 HBM 启动命令并列出补采范围

- 改动范围与文件：无代码改动，仅更新 `develop.md`。用户 `/hbm_random10.log` 路径表明 BENCH 为空，且 shell 在 Project_8k 上层。提供自含 bash 块，显式仓库、环境和结果根目录，使用方法名+日期时间的新采集目录，不依赖旧 shell 变量，不覆盖失败产物。
- 范围与口径：补 PODS/DS/Norm/PCGrad/CAGrad/Random10/Reward10 的 1+2，GradAlign 的 0+1，LearnAlign prelearn 1+2 与 postselect 10+2。当前未实现 selector HBM 独立 trace，Pool selection 留缺测，不以训练阶段峰值代替；postselect 重做全池选择，不能承诺只需两步时间。表中报告四设备窗口 stack+heap 峰值的最大值，非各芯片之和，保留窗口和常驻覆盖限定。
- 验证与待办：核对 launcher、XProf 离线提取与窗口检查；启动片段 `bash -n`、`git diff --check -- develop.md` 通过。9GB 时逐项采集并转移原 trace，不自动删除；未访问远端或初始化 TPU。

## 2026-11-12 — 补齐 ziao2 XProf 离线环境与 run 路径大小写

- 改动范围与文件：无代码改动，仅更新 `develop.md`。用户在 ziao2 未找到唯一 `/tmp/tunix-xprof.*` 环境；这不能区分未安装、清理或存在多份。提供独立 `.venv_xprof_2242` 安装 XProf 2.24.2 的服务器命令，不改 `.venv_jax081`，随后读取现有 trace。
- 核对：用户 RUN 末尾误写 `/RUN`，应为 `/run`；父目录退出码为零不能证明子目录路径正确。要求检查 `summary.json` 和原始 XPlane，再离线提取四芯片峰值。官方 PyPI 确认 2.24.2 存在，对齐之前截图版本。
- 验证与待办：`git diff --check -- develop.md` 通过。未访问服务器、安装包或重跑训练；如环境安装或原 trace 覆盖有问题，保留报错，不填写虚构 HBM。

## 2026-11-12 — 提取 Eric v5p-8 clean GSM8K 固定 batch flip 五 seed 评测

- 改动范围与文件：无代码改动，仅更新 `develop.md`。按用户给出的 seed 0/5/13/21/42 五个目录，读取各自 `results/*__eval_accuracy__meta.json`，输出每 seed 一行 TSV。保留 pre/post 的 accuracy、partial accuracy、format accuracy、num_correct 与 total。
- 验证与待办：核对 exporter 文件名和字段。Python 模拟五份 JSON 验证 seed 顺序、列数与 1319 题校验，`git diff --check -- develop.md` 通过。实际数据由服务器命令读取。

## 2026-11-12 — 核对 GSM8K Random Flip 与频次对照的设计

- 改动范围与文件：无代码改动，仅更新 `develop.md`。当前 `FixedFilterTrainer` 的 random 模式将选中梯度 mask 为零并按保留数归一化。`DTVFlipTrainer` 已实现频次和完整梯度取反，选择仅支持 DTV 与 DTV-LOO。GSM8K GRPO 没有 Random Flip 路径。
- 拟议对照：复用 `DTVFlipTrainer` 的频次、完整梯度签名聚合和普通更新分支。对 clean 五 seed，从已完成 DTV 决策 JSONL 冻结每步实际翻转数；随机对照在相同启用步从当前整个 batch 均匀无放回抽取对应数量。固定随机流并保存来源、步号、实际翻转数与比例。直接每启用步翻满 2 条会与 DTV 实际翻转量产生差异。比较频次时，同样的固定 batch 配额下频率变化也会改变全程翻转量。
- 验证与待办：只读核对 trainer、launcher 与 JSONL 字段，`git diff --check -- develop.md` 通过。待实施前从服务器验证每 seed 的实际计数记录完整，未访问远端或运行训练。

## 2026-11-12 — 核对 Random Flip 数量匹配对训练速度的影响

- 改动范围与文件：无代码改动，仅更新 `develop.md`。Random Flip 在训练前读入既有 DTV 日志的每步实际翻转数，训练时随机抽取位置。当前 GSM8K 的 sequence-mean-token-mean 口径下，可先对含 KL 的逐 completion loss 加固定 ±1，再对 batch 均值做一次反传，数学上等价于对对应逐 completion 梯度取符号后平均。
- 验证与待办：核对 DTV trainer 的启用步 `vmap`、alignment、普通步分支，以及 GRPO 默认 loss 归一化。`git diff --check -- develop.md` 通过。Random Flip 仍待实施，墙钟差异需实测。

## 2026-11-12 — 确定固定配额 Random Flip 的代码接入

- 改动范围与文件：无代码改动，仅更新 `develop.md`。按用户决定，Random Flip 使用相同固定 batch 配额和频率，从当前 batch 均匀无放回抽满配额。实际翻转量可与 DTV 不同，两者都记录实测数量和比例，无需读取已有 DTV 日志。
- 设计：在 flip launcher 与 `DTVFlipTrainer` 加 random 选择，复用 `nearest_even_quota`、actor 更新频次和日志。通过 GRPO opt-in loss 接口，在加入 KL 后对选中 completion 应用 -1，沿用默认 sequence-mean-token-mean 和原 batch 分母，一次反传。现有 Random Filter 的 0/1 mask 和保留数分母仍用于过滤。
- 验证与待办：核对 filter、flip、GRPO loss 注册与聚合入口，`git diff --check -- develop.md` 通过。尚未实施或运行。

## 2026-11-12 — 实现 GSM8K 固定配额 Random Flip

- 改动范围与文件：`my_example/run_dtv_flip.sh`、`tunix/rl/dtv_flip_trainer.py`、`tunix/rl/grpo/grpo_learner.py`、`tunix/rl/rl_cluster.py`、`tests/rl/dtv_flip_trainer_test.py`、`docs/dtv_flip.md`、`develop.md`。新增 opt-in `run_dtv_flip.sh random batch`，逐批比例默认 0.1，沿用最近偶数配额和 actor 更新频率。
- 实现：启用步用实验 seed 与 micro-step 派生独立随机 key，从整个 batch 均匀无放回抽满配额。给选中的 policy + KL loss 加负号，使用标准 sequence-mean-token-mean 聚合与一次 batch 反传。普通步复用原 loss；Random Flip 使用独立 checkpoint 版本以校验 seed，JSONL 保存索引、配额与两个实际累计比例，评分字段为空。
- 验证：JAX 0.8.1 四设备 CPU 隔离 `dtv_flip_trainer_test.py` 30 项通过，含 2/0/2、生产 GRPO 含 KL loss 与逐条梯度取反的一致性、随机索引恢复、launcher 和 trainer 路由。`gradient_conflict_test.py` 9 项通过；`bash -n`、Ruff `E9,F`、`git diff --check` 通过。
- 风险与待办：本地完整 trainer import 缺 `metrax`，隔离测试以轻量模型替代 rollout forward。真实 TPU 端到端和墙钟速度仍待实测。

## 2026-11-12 — 解释 Random10 与 PODS 的 HBM 差异

- 改动范围与文件：无代码改动，仅更新 `develop.md`。用户回传第 2–3 步四芯片 XProf 峰值，Random10 最大 34.3802 GiB、PODS 最大 8.6487 GiB。当前 PODS 在更新前将 4×4 条裁为 4×2 条，使用普通 batch 反传；FixedFilterTrainer 对全部 16 条 vmap 求逐条 full 梯度再按保留数聚合，未在反传前裁剪。
- 解释边界：差异与当前代码路径相符，不能全部归因为逐条梯度数组本身，还包括激活、编译临时缓冲和 stack reservation。Random 算法不必求逐条梯度，此处属于现有实现开销，不是算法固有下界。PODS 数值仅代表短窗口，不代表整场/所有长度峰值；对照四设备、stack/heap、配置与常驻覆盖，必要时读取完整报告。未优化或重跑方法。
- 验证：静态核对 `my_example/pods.py`、`tunix/rl/fixed_filter_trainer.py`、`tunix/sft/peft_trainer.py`；`git diff --check -- develop.md` 通过，未访问服务器。

## 2026-11-12 — 设计 Random Filter 的低 HBM 聚合反传

- 改动范围与文件：无代码改动，仅更新 `develop.md`。计划复用原随机配额、tie-break 和每组 mask，在完整 GRPO（含 KL）的逐 completion loss 上应用 0/1 权重，以保留回答数量为分母，仅一次聚合反传；输入保持 16 条固定形状，不生成逐条参数梯度树。
- 等价边界：保留原四回答 advantage，不重算；每条先按有效 token 数归一化，再按保留数平均，不能直接采用总 token 分母或 Random Flip 的原 batch 分母。保持 optimizer、裁剪、schedule 和 RNG。拟 opt-in 独立 loss hook，普通 baseline/flip 默认分支不动；Reward 可共用但需独立测试。
- 验证计划：同一 mask/参数/旧 logps/输入对比旧 vmap 与新聚合的 loss、参数梯度和一步 optimizer 状态，含零/变长 mask 和全部保留情况；真实 TPU BF16 对照与同窗口 XProf 后才报告成本改善，不承诺 bitwise 一致或预估显存值。旧训练结果不自动失效，新成本数据须注明优化实现版本。
- 验证：静态核对 FixedFilterTrainer、GRPO loss 和当前新增 Random Flip hook；`git diff --check -- develop.md` 通过。未修改训练代码或运行测试。

## 2026-11-12 — 准备 Eric v5p-8 Random Flip clean 五 seed 队列

- 改动范围与文件：无代码改动，仅更新 `develop.md`。提供本地显式提交和推送清单，以及 Eric 单 worker 快进拉取后的后台队列命令。沿用 DTV flip 的 clean GSM8K、accuracy reward、4×4、691 步与完整 pre/post 评测。按 0/5/13/21/42 顺序执行，使用 `random batch`、固定比例 0.1、频率 2。队列和每 seed 的目录用上海时间戳结尾，分别保存提交和退出码。
- 验证与待办：本地、服务器、后台三段 `bash -n` 通过。模拟验证五 seed 顺序、参数透传、目录命名以及 seed13 失败后停止，`git diff --check` 通过。未实际提交、推送、拉取或启动 TPU。

## 2026-11-12 — 排查 GRPO+DS XProf 空内存设备映射

- 改动范围与文件：无代码改动，仅更新 `develop.md`。用户 grpo-ds_20261112_102728 退出码 0，但离线转换返回空 allocator map。XProf 导入/转换已执行，非 RUN 路径或环境缺失；当前不能确定是采集缺失、原 trace 不完整还是解析兼容性。
- 核对与方案：现有 `check_run` 仅确认四设备清单与 XPlane 文件存在，不校验内存事件，所以训练 PASS 不等于峰值有效。先读取实际 trace 大小、测量窗口、版本及 profiler 日志，对比同 worker 成功的 Random/PODS；不重跑墙钟、不填零值、不拿 heap-only lifetime counter 替代 stack+heap 峰值，不自动重试采集。
- 验证：静态核对 `_start_trace`、`_stop_trace`、`check_run` 和 `observed_xprof_peaks`；`git diff --check -- develop.md` 通过。未修改训练代码或访问服务器，具体原因待诊断输出。

## 2026-11-12 — DS 0.14 MiB trace 的有界补采

- 改动范围与文件：无代码改动，仅更新 `develop.md`。用户 DS XPlane 为 142333 bytes，Random/PODS 约 1.7 GiB 且已成功解析；空内存设备映射与极小 trace 强烈支持设备侧内存数据未成功采集，但未确认具体原因。当前约 7.5GB 空间、日志无 ENOSPC，不认定磁盘故障；Grain profiling 版本警告不能独立解释 TPU HBM 缺失。
- 处理：保留旧产物，空闲同 worker 用新进程按原 DS 1+2 窗口只补采一次，结束后同一后台任务调用独立 XProf 环境解析四设备，将解析失败传播到队列退出码。若仍为空，停止重复采集并调查 profiler，而不是重复墙钟或填写假峰值。空间不足时先转移已完成的原 trace，不自动删除。
- 验证与待办：核对 launcher 的 DS memory 默认与离线接口；`git diff --check -- develop.md` 通过。未连接服务器、执行补采或修改代码。

## 2026-11-12 — DS 第二次空映射后停止重试并读取原始 XSpace

- 改动范围与文件：无代码改动，仅更新 `develop.md`。用户同配置补采仍返回空 memory IDs；停止继续排训练和安装升级。不将两次失败视为 DS 算法必然导致，也不把缺测填零。
- 检查：DS 复用同一 benchmark 的 start/stop trace，无专属停用 profiler 分支。依据 OpenXLA 官方 `xplane.proto`，提供独立 XProf 环境中的只读部分 protobuf 描述符，读取所有 DS 小文件的 XSpace errors/warnings 与 plane/line/event 数；文件大于64MiB跳过，避免重读成功的多GB trace。
- 验证与待办：本地 protobuf wire-format 构造样例验证 errors/warnings/plane/event 解析通过，`git diff --check -- develop.md` 通过。未实际读取远端 trace，尚未确定底层故障；下一步由采集器原始错误和设备事件是否存在决定，不调整过滤、生成或正式训练配置。

## 2026-11-12 — 确认 DS 两次采集均为 host-only

- 改动范围与文件：无代码改动，仅更新 `develop.md`。用户提供两次 XSpace 均只有 `/host:CPU` 与 `Task Environment`，无 TPU plane；errors/warnings 为空。确定当前原始文件不含可供恢复的设备峰值，不能通过换解析器、网页或忽略覆盖校验补出 HBM。
- 数据核对：两次测量均完成 2 optimizer updates、6 candidate batches、96 completions、32 update completions、19117 tokens，剔除 15 零方差组及 1 超额组；第 2、3 步记录编译。编译及约52秒窗口仅是线索，尚无证据证明时长上限或编译导致丢采。
- 静态发现：`Benchmark._start_trace` 未显式记录有效 profiler options，芯片数使用顶层 hasattr 分支；JAX 官方文档将此选项列为 advanced_configuration，需先确认服务器0.8.1实际接口。memory check 只查文件存在，不能等同四设备采集有效。建议修补采集参数可观测性与覆盖验收，不修改 DS 算法、不重跑墙钟、不原样第三次补采。
- 验证：静态检查 start/stop、窗口 drain、DS 计数及 check_run，核对 JAX profiling 官方文档；`git diff --check -- develop.md` 通过。未执行服务器命令、TPU 初始化、代码变更或 Git 提交。

## 2026-11-12 — 暂停 DS HBM 排查，继续其他方法采集

- 改动范围与文件：无代码改动，仅更新 `develop.md`。按用户安排将 DS HBM 标为 pending，保留已完成 timing 和两个 host-only 原始 trace；不重试、不升级环境、不影响其他方法训练或采集。
- 新证据：服务器 jax/jaxlib 0.8.1、libtpu 0.0.30；ProfileOptions 可构造，顶层 device_tracer_level 不可用，读取 advanced_configuration 时 protobuf Map 的 Python 转换抛 TypeError。此为只读诊断 getter 失败，不证明 setter 不可用，更不能单独认定为 DS 丢采根因。
- 验收与风险：其他方法每次单独采集并确认四设备 XProf stack+heap 窗口峰值；退出码0不是充分条件。DS 缺测不填0、不用快照冒充峰值。磁盘此前约7.5GB、成功 trace 约1.7GB/份，避免一次排队所有方法。
- 验证：复核用户诊断输出；`git diff --check -- develop.md` 通过。未执行训练、TPU 初始化、远端操作、提交或推送。
## 2026-11-12 — 复核GSM8K GRPO mismatch实现

- 改动范围：无实验代码改动；沿正式suite、learner构造、reward计算、advantage计算、evaluation及LearnAlign/GradAlign selector路径复核当前mismatch语义，仅更新日志。
- 修改文件：仅`develop.md`。
- 核心实现：mismatch为确定性的prompt-group reward-rank reversal。对每个prompt及noise seed计算SHA-256稳定分数，分数小于配置fraction时选中该prompt组；同一seed下20%集合严格嵌套于40%集合，实际比例为确定性近似值。
- 污染操作：每个prompt的4条completion保持文本和顺序不变，只把该组clean summed rewards按反向排名重新分配。例如`[4,0,2,-1] -> [-1,2,0,4]`。reward多重集、组内mean和std不变，但completion对应的reward及随后GRPO advantage符号/次序改变；tie组可能被选中但完全不发生有效变化。
- 作用范围：`RewardRankNoiseGRPOLearner`先正常计算dense training reward，再仅在TRAIN mode反转reward，之后标准GRPO按污染reward计算组内标准化advantage；EVAL直接返回clean rewards，pre/post 1319题评测不受污染。fraction为0时仍使用原始`GRPOLearner`。
- 公平性：suite把相同fraction和对应experiment seed传给每种method，因此同seed、同prompt在Baseline/Random/Reward/DTV/DTV-Loo中具有相同确定性污染身份；在线生成的response可能因模型轨迹不同而不同，但prompt污染集合规则一致。
- Alignment扩展：LearnAlign所有selector candidates及GradAlign candidates对binary exact-correctness selector rewards应用同一rank reversal；GradAlign held-out validation direction保持clean。被选中prompt进入实际GRPO update后，dense reward再按相同prompt规则独立污染。
- 审计指标：记录configured fraction、selected-group fraction、effective-group fraction、changed-completion fraction和reward-assignment mean absolute delta；`selected`不等于`effective`，尤其在tie或对称reward组中。
- 验证：静态检查`my_example/reward_rank_noise.py`、`train.py`、`run_reward_rank_noise_suite.sh`、alignment selector路径、标准GRPO advantage实现及对应unit tests；未运行训练或修改模型代码。

## 2026-11-12 — 确认 GSM8K Gradient-norm Top-50% 的筛选方向

- 改动范围与文件：无代码改动，仅更新 `develop.md`。该 baseline 按每题四条 completion 的 policy 梯度 L2 范数降序保留两条，过滤较小的两条；同范数按原顺序打破平局。更新平均保留项的 full 梯度（含 KL），不重算 advantage。
- 验证：静态检查 `my_example/rebuttal/gradient_norm_trainer.py` 的 `group_top50_mask` 和训练更新分支，`git diff --check -- develop.md` 通过。未运行训练。

## 2026-11-12 — DS HBM 改为有界单迭代采集方案

- 改动范围与文件：无代码改动，仅更新 `develop.md`。用户已完成其他方法 HBM，现恢复 DS 排查；提供现有 launcher 的 1 warmup + 1 measured 命令，只采完整第2步，成功后才考虑独立进程 2+1 采第3步，不自动循环重试。
- 口径：算法、seed13、clean、候选补采、actor 更新和691步 schedule不变；改变的是采集窗口。不能认定52秒触发某个 profiler 时限。两个分开窗口若成功只能报告其 observed maximum，不声称连续窗口或全训练峰值；独立常驻覆盖确认仍需保留。
- 验收：训练 check 后立即用独立 XProf 环境调用 xprof-observed，验证四设备 stack+heap；解析成功才发布 xprof_observed.json、退出0。失败仍保留原始数据并停止，不修改 JAX/libtpu，也不重跑 timing。启动前6GiB磁盘检查，不删除旧文件。
- 验证：两种单步 launcher --dry-run通过，nohup/退出码/解析组合命令 bash -n通过，git diff --check通过。未运行 TPU、远端操作、Git提交或推送。

## 2026-11-12 — DS 单迭代 HBM 仍未通过覆盖验收

- 改动范围与文件：无代码改动，仅更新 `develop.md`。用户第2步单独采集在 xprof-observed 仍返回 memory IDs=[]；按既定停止条件不继续第3步，不再将缩短窗口作为已验证修复。最新文件未直接读取，不能凭转换结果断言其原始 planes 与前两次完全相同。
- 核对：Benchmark.run 为 DS 与其他方法共用 trace 生命周期；DynamicSamplingMixin 仅覆盖同步过滤/补采与队列交付，没有专属 profiler stop。未发现足以确认根因的 Python 分支。当前确定的是四设备内存采集/转换验收失败，不是此 traceback 证明训练失败。
- 后续范围：需独立 profiler 对照与有效配置/启动停止日志定位，兼容0.8.1的 setter 必须先验证，不能把先进配置修改当成确定修复。保持正式 DS 算法和已测 timing不变；暂将 HBM 标缺测，不以 heap-only snapshot、Vanilla峰值或推算替代。未执行远端/TPU、升级、训练代码修改或 Git提交。
- 验证：静态复查 Benchmark.run/_run_with_compile_log 与 DynamicSamplingMixin._fill_training_batch/_prepare_data；git diff --check -- develop.md通过。

## 2026-11-12 — 实现 GRPO+DS 同窗口 HBM 诊断采集

- 改动范围：仅新增可选的 DS memory benchmark 路径，保留 clean seed13、四芯片单 worker、原补采与筛选、actor update 和691步 LR schedule；预热一次、连续采完整训练第2–3步。正式训练与已有 timing 不变。
- 文件：`my_example/rebuttal/grpo_benchmark.py`、`my_example/rebuttal/run_grpo_ds_hbm.sh`、`my_example/rebuttal/grpo_benchmark.md`、`tests/my_example/grpo_benchmark_test.py`、`develop.md`。
- 机制：同进程先用四设备小型 JIT 运算生成独立 XPlane，单独的 XProf 环境验证四设备 stack+heap，否则训练前失败。JAX 0.8.1 仅写入 advanced_configuration，不读 protobuf getter；记录请求参数与窗口。训练 trace 单独验收；外层退出0要求真实训练 trace 解析通过，不使用 probe、快照或 allocator lifetime peak 替代。
- 验证：JAX/JAXlib 0.8.1 本地 setter 测试通过；四个 CPU 模拟设备完成真实 JIT 与 XPlane 导出（XProf 转换模拟）。`JAX_PLATFORMS=cpu python -m unittest discover -s tests/my_example -p grpo_benchmark_test.py` 22项通过；shell 语法、launcher dry-run、benchmark 模块 Ruff、git diff --check通过。
- 风险/待办：没有实际 TPU 或远端测试；libtpu 运行时对请求的处理及 DS trace 是否完整要实测，预检通过不保证后续采集成功。采集仅覆盖第2–3步，不能自动认证常驻覆盖或完整训练峰值；不重跑既有 timing。

## 2026-11-13 — 设计 GradAlign / LearnAlign HBM 分阶段测量

- 改动范围：无代码改动，仅更新 `develop.md`。用户 DS 新队列已到训练 trace 的最终 XProf 转换，allocator map 仍为空；保留原产物与 timing，DS HBM 继续缺测，不再原样重试。
- GradAlign：现有 memory 0+1 包含首轮30条 validation prompts、160条 candidates 各4 rollouts（共760）和第1次更新。优先测此完整窗口；长 trace 若失败，另设计对真实 reference/candidate 分块和 actor update 的短窗，不以单独更新代表 selector。
- LearnAlign：现有 1+2 覆盖预学习第2–3步，10+2 覆盖完整 selector 之后的第11–12步，不覆盖 selector 本身。拟新增 benchmark-only chunk 采集 hook，在保持2764 prompts×8 rollouts、正式分块与全池排名的前提下，按预注册索引（首/中/尾）短采真实 selector 分块，复用同次 run 的 post-select 采集；只称 sampled/observed peak。10步预学习是当前 benchmark 配置，不冒充正式训练默认75步。features 回传主机、最终 NumPy 排序不是全池 TPU 张量。
- 验证与风险：静态核对 launcher、benchmark selector 边界、两个 curriculum 与 estimator；核对 XProf 窗口峰值口径。四设备 stack+heap、窗口/阶段、同硬件版本和常驻覆盖单独核验。未启动 TPU 或修改代码；连续全阶段真峰值不能由短窗保证。

## 2026-11-13 — 实现 GradAlign / LearnAlign HBM 采集入口

- 改动范围：复用 GradAlign 完整首轮 0+1 与 LearnAlign 预学习 1+2；LearnAlign 10+2 可选开启 selector 分块采集，只在实际全池的第1、346、691块启停，保持原数据、估计和排名。每块即时四设备 XProf 验收；通过后同一进程采选择后第11–12次更新。DS 默认和正式训练/墙钟路径不改。
- 文件：`my_example/alignment_baselines/gradient_features.py`、`my_example/rebuttal/grpo_benchmark.py`、`my_example/rebuttal/run_alignment_hbm.sh`、`my_example/rebuttal/grpo_benchmark.md`、`tests/my_example/grpo_benchmark_test.py`、`develop.md`。
- 验证：`JAX_PLATFORMS=cpu python -m unittest discover -s tests/my_example -p grpo_benchmark_test.py` 25项通过；alignment 测试运行36项，2项因本地未安装 metrax 无法通过导入，其余通过。三种实际 launcher 参数 dry-run、shell语法、Ruff benchmark 及修改文件语法/未定义名检查、git diff --check通过。
- 口径与待办：首轮 GradAlign 峰值含首次编译。LearnAlign 选择峰值仅为三个短窗观测的最大值，不替代全阶段精确峰值。任何窗口缺少四设备数据则标缺测并保留 trace；10+2 共四份 trace，需预留存储；磁盘阈值不等于文件大小上限。未运行真实 TPU、远端命令或 Git 提交推送。

## 2026-11-13 — 区分旧 DS 报错与新 Alignment HBM 日志

- 改动范围与文件：无代码改动，仅更新 `develop.md`。用户贴出的路径是已有 DS 单步目录 `rebuttal_grpo_gsm8k_ds_hbm_step2_seed13_clean_20261112_153304`，报告 method=grpo-ds、optimizer 1→2；训练窗口校验通过，XProf 仍无 allocator 数据，不能用于判定 GradAlign/LearnAlign 结果。
- 验证与待办：本地确认提交 `9fb6d51` 和新入口的三个 phase 名称；`git diff --check -- develop.md` 通过。服务器实际运行状态未核实，提供按 phase 查找日志、退出码和结果 JSON 的只读命令，不重跑 DS。

## 2026-11-13 — GradAlign 完整首轮 trace 缺少可解析的 HBM

- 改动范围与文件：无代码改动，仅更新 `develop.md`。用户首轮 GradAlign benchmark 校验通过：完成760条 selector rollout、164784个 selector tokens 和1次 actor update；窗口721.827秒，含首次编译，不用作正式墙钟。
- 问题与待办：最终 XProf 转换返回空 allocator map，不能认定训练失败、OOM 或已定位 profiler 根因；新 GradAlign 原始 trace 尚未检查。保留产物，先看内外层退出码与 XPlane 大小，不重复录制完整首轮。若需要补采，按真实 reference chunk、candidate chunk 和 actor update 分短窗，不改选择池和 rollout；只报窗口观测，不补填全首轮精确峰值。
- 验证：静态核对 GradAlign 0+1 launcher 和四设备提取 gate、核对 XProf 官方窗口峰值定义；`git diff --check -- develop.md` 通过。未运行 TPU、远端或 Git 操作。

## 2026-11-13 — GradAlign 退出码与原始 trace 定位

- 改动范围与文件：无代码改动，仅更新 `develop.md`。用户核实内层退出0、外层1、唯一 XPlane 4,685,698 bytes；直接失败点为 XProf 未提取 allocator 记录，不是文件未生成或训练 OOM。体积不足以证明 host-only，也不能断言721.8秒窗口导致丢采。
- 验证与待办：复查入口顺序和 `xprof_window` 校验；依据 OpenXLA XSpace schema 提供只读 plane/event/error/warning 检查，本地 synthetic protobuf 通过，`git diff --check -- develop.md` 通过。待用户查看原始 planes 区分设备采集缺失与已有设备事件但无可用内存记录；不重跑、未连接远端。

## 2026-11-13 — GradAlign 原始 XPlane 确认仅含 host 事件

- 改动范围与文件：无代码改动，仅更新 `develop.md`。用户提供原始文件 inventory：`/host:CPU` 两条线、273196 个事件；`Task Environment` 无事件；无 TPU plane，errors/warnings 为空。确定此文件没有可恢复的 TPU HBM 数据，但不能由此确定底层丢采原因，也不能断定与 DS 根因相同。
- 验证与待办：复核用户只读输出，`git diff --check -- develop.md` 通过。保留原始产物与已测 timing，当前 HBM 记缺测；不要重复解析或重跑完整窗口。若补采，另行实现真实阶段短窗与四设备验收。

## 2026-11-13 — GradAlign 首轮短窗补采设计

- 改动范围与文件：无代码改动，仅更新 `develop.md`。拟新增独立 `gradalign-segmented` HBM 入口，保留旧入口和 timing。使用原 selector 第1轮、完整30 reference +160 candidate、4 rollout/题、原排序和首个训练更新。首轮只开启四个窗口：reference #1（4题）、#8（2题）、candidate #1（4题）、排序后的首个完整训练 batch（含训练 rollout 和 actor update）。
- 实现边界：复用 LearnAlign estimator 的分块 hook 并显式标注 reference/candidate；短窗从真实生成前到特征回主机后，不改变批尺寸与采样 RNG。仅新模式跳过 before_iteration 的长 trace，在 selector 完整结束后打开普通训练 trace；计数与 timing 起点不重置。每段需四设备通过 stack+heap 验收，首段失败即停；已有效的局部产物保留，不汇总成完整结果。
- 验证与风险：静态核对 curriculum、estimator、before_iteration/selector_round 和训练更新边界；`git diff --check -- develop.md` 通过。实施后拟测试 trace 不重叠、完整760 selector rollout与1次 optimizer update、失败传播和旧入口兼容。四窗最大值仅为 sampled phase peak，需预留磁盘；不保证短窗修复 runtime 丢采。未运行训练、远端或 Git 写入。

## 2026-11-13 — 扩展为 DS、GradAlign、LearnAlign 共用 HBM 方案

- 改动范围与文件：无代码改动，仅更新 `develop.md`。按用户要求把三者纳入同一 opt-in 短窗采集和验收。DS 首先覆盖原第2步全部真实补采批（生成、logps、reward/advantage、筛选）及最终组装和 actor update；不再录整步。GradAlign 参考首/尾、候选首块和首个训练 batch；LearnAlign 预学习、全池首/中/尾及选择后更新沿用原预算。
- 公共机制：真实窗口落盘后立即检查 XSpace errors/warnings、planes/事件，再转换并校验四个 allocator 的窗口 stack+heap，区分 host-only、设备记录存在但内存转换/覆盖不足等；每窗独立保留 trace 和结果，失败终止该方法，不跨方法阻塞。玩具 preflight 仅诊断，不作为训练采集成功证明。任一计划窗口缺失不发布完整方法峰值；保留已通过窗口，汇总仅称观测峰值。
- 验证与待办：核对 DS 补采/组装、现有 selector hook/actor update phase 与 XProf 官方两种采集方式；`git diff --check -- develop.md` 通过。若真实最短窗口依旧 host-only，需改变诊断条件（同环境已知成功路径对照或按需采集），不自动重试、不给三方法编造结果。未改训练/采集代码或执行 TPU、远端、Git。

## 2026-11-13 — 实现 DS、GradAlign、LearnAlign 分段 HBM

- 改动范围：新增 `run_alignment_hbm.sh … --segmented`。DS 预热1步，仅测第2步全部候选批、组装和 actor 更新；GradAlign 完整首轮内测三个指定 selector 窗口及选后训练；LearnAlign 预学习及全池首/中/尾和选后窗口保持原设计。默认训练、旧 launcher 行为和已有 timing 不变。
- 文件：`my_example/dynamic_sampling.py`、`my_example/alignment_baselines/gradient_features.py`、`my_example/rebuttal/{grpo_benchmark.py,grpo_benchmark.md,run_alignment_hbm.sh,xplane_inventory.py}`、`tests/my_example/{grpo_benchmark_test.py,dynamic_sampling_test.py}`、`develop.md`。
- 验收：真实窗口逐段落盘，内存映射读取原始 plane/事件、errors 和 warnings，再用四设备 XProf stack+heap 窗口峰值校验。host-only、缺失窗口或无有效 allocator 均不发布整项峰值；中途已通过的数据保留。输出为观测窗口最大值，不冒充连续首轮或全训练峰值。
- 验证：JAX_PLATFORMS=cpu 的 grpo_benchmark、dynamic_sampling、alignment_curriculum 分别30、25、2项通过；四组 launcher 参数 dry-run、shell语法、Ruff（benchmark/解析器全检查，其他变更 E9/F）、git diff --check通过。未执行 TPU、远端或 Git 写入。
- 风险/待办：同一空闲四芯片 worker 实测；短窗不保证修复底层 TPU 丢采。失败需看对应 `xplane_inventory.json` 与 `xprof.log`，不重复原长窗口。磁盘 guard 不保证全部 trace 都放得下。

## 2026-11-13 — ziao1 worker0 启动前退出排查

- 改动范围与文件：无代码改动，仅更新 `develop.md`。本地分段代码已在 `dbc0c70`。原启动块以 `set -e` 执行静默 `test -x`，ziao1 需单独核实 XProf 环境，不假定 ziao2 的 venv 同步；尚无服务器输出可确认具体退出点。
- 验证与待办：核对独立 XProf import、磁盘检查、active-job 与 tracked code guard、日志及退出码写入顺序；核对固定 XProf 2.24.2 PyPI 页面；`git diff --check -- develop.md` 通过。给出无 TPU 的只读诊断和仅在 venv 确认不存在时的独立安装选项；不执行远端命令、安装、训练或 Git 写入。

## 2026-11-13 — ziao1 worker0 确认缺少 XProf 解释器

- 改动范围与文件：无代码改动，仅更新 `develop.md`。用户确认主机 `t1v-n-a9c72b46-w-0`、HEAD `dbc0c70`、训练 venv 可用但 XProf 解释器缺失；旧启动块会在 `test -x` 处退出。提供独立 XProf 2.24.2 安装、CPU 导入验证及单项启动命令；不覆盖异常既有 venv。
- 验证与待办：核对用户输出与当前入口，`git diff --check -- develop.md` 通过。约11G 可用不保证多份 trace 的空间，安装后复查并一次跑一项。未实际安装、远端运行或修改训练环境。

## 2026-11-13 — ziao1 GRPO+DS 分段 HBM 已通过

- 改动范围与文件：无代码改动，仅更新 `develop.md`。用户日志显示 `Alignment HBM EXTRACTION PASS (grpo-ds)`，结果已发布在 `rebuttal_grpo_gsm8k_grpo-ds_hbm_segmented_seed13_clean_20261113_035210/xprof_observed.json`；峰值数字未提供，不作推测。
- 验证与待办：核对 PASS 位于最终 JSON 原子改名之后；汇总要求第2步所有实际候选批、组装和 actor 更新均有四设备结果。给出只读汇总命令，建议确认外层退出0、按最大观测 GiB/chip 报告，不作墙钟或全程峰值。未执行远端命令，`git diff --check -- develop.md` 通过。

## 2026-11-13 — 提供 ziao1 GradAlign 分段 HBM 启动命令

- 改动范围与文件：无代码改动，仅更新 `develop.md`。沿用 DS 已通过的 ziao1 worker0、`dbc0c70` 和独立 XProf 环境，指定 `gradalign --segmented`、clean seed13、首轮完整计算与四段采集，后台独立目录用时间戳命名。
- 验证与待办：launcher 0+1 dry-run、后台命令 bash -n、`git diff --check -- develop.md` 通过。运行前复查磁盘和 worker 空闲，外层退出0与最终 JSON 才算通过。未启动远端任务。

## 2026-11-13 — ziao1 GradAlign 分段 HBM 已通过

- 改动范围与文件：无代码改动，仅更新 `develop.md`。用户日志显示 `Alignment HBM EXTRACTION PASS (gradalign)`，最终 JSON 已写入 `rebuttal_grpo_gsm8k_gradalign_hbm_segmented_seed13_clean_20261113_042217/xprof_observed.json`，峰值数字尚未提供。
- 验证与待办：按已核对的 `segments` 和 `max_device_peak_hbm_gib` 字段提供只读命令，并检查外层退出码；结果为首轮四个采集窗口的最大观测值。未执行远端命令；`git diff --check -- develop.md` 通过。

## 2026-11-13 — 提供 LearnAlign 三阶段 HBM 启动命令

- 改动范围与文件：无代码改动，仅更新 `develop.md`。ziao1 worker0 沿用已通过 DS 与 GradAlign 的环境。先单独预学习1+2，再独立运行10+2，后者跑完整候选池并短采第1、346、691块和第11–12步。分三阶段报告，不混用 overall 与阶段峰值。
- 验证与待办：两组现有 launcher dry-run、后台命令 bash -n、`git diff --check -- develop.md` 通过。每项确认外层退出0及最终 JSON；第二项留四份 trace，检查剩余空间，未启动远端任务。

## 2026-11-13 — LearnAlign 预学习已通过，准备 selector 与选择后采集

- 改动范围与文件：无代码改动，仅更新 `develop.md`。用户报告 `learnalign-prelearn` 最终提取 PASS，给出第2–3步的逐芯片与最大峰值只读命令，以及 ziao1 worker0 的 `learnalign-postselect --segmented` 启动命令；没有收到峰值数值。
- 验证与待办：核对已有 launcher 分支与输出字段，`git diff --check -- develop.md` 通过。第二次留四份 trace，先查磁盘与 worker 状态；确认外层退出0再分别报告 selector sampled peak 与第11–12步峰值。未启动远端任务。

## 2026-11-13 — 对齐 LearnAlign 墙钟与 HBM 三阶段口径

- 无代码改动，仅更新 `develop.md`。静态核对：墙钟为提前学习第6–10步、完整全池选择、第11–60步；HBM 为提前学习第2–3步、selector 三个分块、第11–12步，后两阶段合在同次启动。表按阶段对齐，不声称相同采样窗口或全阶段精确峰值。`git diff --check -- develop.md` 通过；未启动远端任务。

## 2026-11-13 — 提供 worker1 PPO 历史 checkpoint 配对结果汇总

- 无代码改动，仅更新 `develop.md`。只读核对相邻 DTV_PPO 的 historical/fixed checkpoint CSV 生成器，确认按来源 checkpoint、训练 seed、完成轮数和 comparison 分组，CSV 的 `seed` 为 probe rollout seed，`delta_return=left_return-right_return`。给出 worker1 本地标准库汇总命令，不传输原始结果；仅报告描述统计，不将同一历史 seed 的 probe 当独立训练 seeds。
- 验证：用本地 HalfCheetah smoke CSV 加 historical 字段在内存测试，五组汇总正常；`git diff --check -- develop.md` 通过。未访问远端 CSV 或执行服务器命令，真实结果待用户运行。

## 2026-11-13 — LearnAlign selector 首块通过后的静默区间

- 无代码改动，仅更新 `develop.md`。静态核对只有第1、346、691块打印 HBM 采集进度；第2–345块仍正常执行但没有逐块日志。用户首块 PASS 不能证明卡住或已完成；按既有完整选择墙钟约2小时估算下一采样点量级约1小时，非硬超时。提供只读日志/进程/退出码/磁盘检查。未访问远端；`git diff --check -- develop.md` 通过。

## 2026-11-13 — LearnAlign 运行中静默与进程活动核验

- 无代码改动，仅更新 `develop.md`。用户确认 PID 1152596 存在、未写退出码、剩余磁盘约9.2G，但没有最新服务器时间和进程活动差值。提供按指定 job 读取日志静默时长与两次进程 CPU 时间的只读检查；两者仅为线索，不能证明 TPU 进度或死锁。未访问服务器或停止任务；`git diff --check -- develop.md` 通过。

## 2026-11-13 — LearnAlign 首块后静默 27 分钟

- 无代码改动，仅更新 `develop.md`。用户日志最后写入 05:33:06 UTC，截至 06:00:26 静默 27 分钟；15 秒内进程累计 CPU 时间增加 1 秒，主线程两次在 futex 等待。尚未超出预计到第346块的时间量级，CPU 活动不能证明 TPU 分块进度；建议继续观察同一任务。未访问远端或执行训练；`git diff --check -- develop.md` 通过。

## 2026-11-13 — LearnAlign selector 中间分块通过

- 无代码改动，仅更新 `develop.md`。用户日志确认同一任务第1、346块均通过 HBM 验收，先前静默不代表卡在首块。等待第691块、选后第11–12次更新和最终验收；未取得整项峰值。未访问远端或执行训练；`git diff --check -- develop.md` 通过。

## 2026-11-13 — LearnAlign selector 结果可保留，选后采集被磁盘 guard 拦住

- 无代码改动，仅更新 `develop.md`。用户日志确认第1、346、691块全部通过、完整 selector 完成；`selector_hbm.json` 在打开 postselect trace 前写出，应独立验收保留。外层退出1因空闲5.89 GiB低于6 GiB，不是 OOM/XProf 丢采；第11–12步未测。
- 核对：无 benchmark checkpoint，旧进程退出后不能从 selector HBM 报告恢复选后训练。若必须补齐，可用底层 launcher 的10+2 memory并清除 selector profiler 开关，只录最后一份 trace，但仍需重算选择；否则表内选后HBM记缺测。未启动远端或删除产物；`git diff --check -- develop.md` 通过。

## 2026-11-13 — 记录 LearnAlign Pool selection 观测峰值

- 无代码改动，仅更新 `develop.md`。用户报告 selector 第1、346、691块分别为34.6378、34.8544、34.8544 GiB/chip，故 Pool selection 填34.8544 GiB/chip（采样最大观测值）。Early learning 另取第2–3步已通过的报告，数值未提供；Post-selection 因磁盘门槛未采集，填N/A。核对用户数值取最大值，`git diff --check -- develop.md` 通过。

## 2026-11-13 — 提供 LearnAlign 只录 postselect 的补测命令

- 无代码改动，仅更新 `develop.md`。核实失败 benchmark 无 checkpoint、入选池仅在内存，不能 resume。保留 selector 34.8544；另起相同 clean seed13 10+2，关闭 selector profiler，照常重算全池并只录第11–12步。给出10 GiB保守启动检查，保留原6 GiB采集 guard、原始 XPlane 和四设备验收；不删除任何产物、不执行远端。
- 验证：真实 launcher 参数 dry-run、后台命令 bash -n、`git diff --check -- develop.md` 通过；仍需在空闲 ziao1 worker0 实测，耗时主要为全池重算。

## 2026-11-13 — 区分 LearnAlign 训练步、selector 分块与 HBM 采样

- 无代码改动，仅更新 `develop.md`。静态核对 postselect-only 的10+2需要12次实际优化器更新，前10步后重算691个 selector 分块（2764题×8=22112条回答，无优化器更新），本次只录第11–12步，不重录 selector 三块。旧失败 run 不能续跑，既有 selector 峰值仍可用。未执行训练或远端操作；`git diff --check -- develop.md` 通过。

## 2026-11-13 — 核对 LearnAlign 补测任务是否已经退出

- 无代码改动，仅更新 `develop.md`。用户 `ps ef | grep seed` 只匹配 grep 且打印环境，不能确定补测成功或失败。给出按目标目录查外层退出码、日志与对应进程的只读命令，不终止任何进程。未执行远端操作；`git diff --check -- develop.md` 通过。

## 2026-11-13 — 复核 rebuttal 的 GRPO 分层过滤率

- 改动范围与文件：无代码改动，仅更新 `develop.md`。区分 Clean 与 Mismatch-20% 的整体过滤率、同一 Mismatch-20% run 内被指定反转与未被指定反转的 prompt 组，以及按训练实际使用的 post-reversal advantage 符号分层的 completion 过滤率。各率分母为该层全部候选，DTV-Loo 使用实际 post-cap mask，零 advantage 单列；指定反转但未改变 reward 的组不等同于有效污染。
- 验证：用标准库核对仓库上级五份 LOO JSONL（各 691 步、每步 16 条），实际删除 12,233/55,280 = 22.12916064%，而阈值未施加保留下限时为 13,040/55,280 = 23.58900145%。现存 JSONL 无 advantage、prompt ID 和逐组噪声标记；DTV 正式入口也不输出同类逐条 mask。静态核对 noise scalar 聚合、实际 mask 及既有 fixed-checkpoint 审计分层；`git diff --check -- develop.md` 通过。
- 风险/待办：若能精确验证历史 prompt 顺序，可按 noise hash 为 LOO mask 恢复指派标签，但无逐条 reward 或 advantage 仍不能恢复符号或有效反转。缺失原始联合记录时，既有 `score` 审计可提供独立标注的 fixed-checkpoint 切片，不代表原五 seed 在线训练。未运行 TPU 或访问远端。

## 2026-11-13 — LearnAlign 合并为单行的报告口径

- 无代码改动，仅更新 `develop.md`。核对 benchmark 的提前学习5步、选择后50步和一次完整选择，按用户实测总秒数相加为7523.9900，除以55个更新得136.7998 s/update；相对 Vanilla 原始353.5537697679829/50 为+1834.64%。此为不同窗口下的每步摊销比较；如需固定50个更新，从原CSV取5个提前学习与45个选择后更新并保留全额选择成本，不线性缩放。中位数不能从两个阶段中位数合并；已测 HBM 最大34.8544 GiB/chip须标明选择后缺测。验证：本地数值计算、静态核对报告字段，`git diff --check -- develop.md` 通过。未执行远端操作。

## 2026-11-13 — 设计 GRPO rebuttal 过滤分层离线汇总

- 改动范围与文件：无代码改动，仅更新 `develop.md`。拟新增只读 `my_example/rebuttal/summarize_grpo_filtering.py`，优先读取可追溯的历史联合记录或已完成 Mismatch-20% fixed-checkpoint `unit_utility.csv`，后者必须单列诊断口径；不修改 trainer 或重跑五 seed。
- 统计与验收：同一 run 内按反转指派、训练实际使用的过滤前 advantage 正/负/零及其交叉分层汇总删除数、候选数和比例；有效反转另列。LOO 用保留下限后的 mask，缺字段或重复行不猜测、不将空层写成 0%，两维边际计数应可还原总体。
- 验证与待办：静态核对现有 `audit_grpo_utility.py` 的 `score` 路径、`unit_utility.csv` 字段及 `utility_math.py` 已有分层；现存历史 LOO JSONL 不能直接回答正负 advantage。无可用审计结果时才考虑预先固定候选池的无更新打分，明确样本范围。未启动实验或实现脚本；`git diff --check -- develop.md` 通过。

## 2026-11-13 — 只读检查 GCS 的历史 GRPO 过滤记录

- 改动范围与文件：无代码改动，仅更新 `develop.md`。按用户授权只读列出 GCS，未写远端、下载模型或启动 TPU。
- 验证：`gcloud storage ls` 确认 `gs://node-v5-jason/GRPO_GSM8K/saved_mismatch20/` 的十组正式模型归档与同前缀下 `logs/` 的结果归档。十组均有逐步 skipped-samples CSV；仅 LOO 的五组有 selection JSONL。流式 `gcloud storage cat | shasum -a 256` 核实 LOO seed5 与此前检查的本地副本相同。两份 seed0 stdout 无 advantage 或联合字段。对 GSM8K 和 DTV 前缀按 `**/unit_utility.csv`、`**/audit_summary.json` 查找均无匹配；同样的文件名通配能找到已知 LOO 文件。`git diff --check -- develop.md` 通过。
- 风险/待办：归档结果未发现足以计算正/负 advantage 分层的逐条联结记录；未检查各 TPU 的本地盘。先找本地 utility 审计产物，缺失时再决定是否做单 checkpoint、无 optimizer update 的诊断。

## 2026-11-13 — LearnAlign 选择后 HBM 补测已通过

- 无代码改动，仅更新 `develop.md`。核对用户附件：ziao1 worker0 补测 `rebuttal_grpo_gsm8k_learnalign-postselect-only_hbm_seed13_clean_20261113_080232` 外层退出0、完成第11–12步，打印最终 `Post-selection HBM PASS`；可关闭 SSH/终端，无需杀进程。日志未包含峰值数值；结果在该目录 `xprof_observed.json`。未访问远端；`git diff --check -- develop.md` 通过。

- 提取命令：无代码改动。按上述固定目录检查外层退出码、`memory_phase`、`iterations_inclusive` 与四设备字段，输出 Post-selection 峰值，并与既有提前学习和 selector 观测值取最大用于单行表。未访问远端或猜测补测数值；`git diff --check -- develop.md` 通过。

## 2026-11-13 — 设计五 seed 短程在线 GRPO 过滤审计

- 改动范围与文件：无代码改动，仅更新 `develop.md`。拟新增 rebuttal 专用 runner 和离线汇总，复用正式 DTV/DTV-Loo 的 group-policy 路径；只做 Mismatch-20%，seed 5/0/13/21/42，每种方法各运行一个短窗口。建议各 32 次真实更新（每方法 2,560 条候选），先做两方法各 1 步 smoke。短跑停止与 691 步 LR schedule 分离，不做评测或保存模型。
- 记录与验收：将 reward reversal 实际产生的指派/有效标记与训练使用的 advantage 沿 TrainExample 同行传递，使用两个 actor 各自的实际 mask（LOO 取 post-cap），不按后台日志的到达顺序 join。仅记录审计所需标量和 ID，不保存梯度。按方法、seed、污染和符号统计删除数/候选数；核对 4×4、真实更新数、无重复、分层边际与每步删除总数相符。
- 验证与待办：静态核对 `my_example/reward_rank_noise.py`、GRPO learner、正式 seeded launcher、两个 actor 与外层迭代停止边界；`git diff --check -- develop.md`。短跑只能称 early-training diagnostic，不替代历史全程数据；两方法各自在线训练，同 seed 不意味着后续生成完全相同。未修改实验代码或运行 TPU。

## 2026-11-13 — 实现 Clean / Mismatch-20% 在线过滤审计

- 改动范围：新增 `my_example/rebuttal/{grpo_filter_audit.py,run_grpo_filter_audit.sh}`、`tests/my_example/grpo_filter_audit_test.py`；更新 `my_example/{main.py,reward_rank_noise.py,rebuttal/README.md}`、`tunix/rl/{grpo/grpo_learner.py,rl_learner.py,self_inf_trainer.py,self_inf_loo_trainer.py}`、`tests/my_example/reward_rank_noise_test.py` 和本日志。审计默认关闭，沿用正式 group-policy 评分、full 梯度更新和 691 步 schedule，不加 optimizer 或选择逻辑。
- 实现：Clean 与 Mismatch-20% 均跑 DTV、DTV-Loo × seed 5/0/13/21/42 × 32 次真实更新。另有四组 seed5 单步 smoke。不评测、不做 benchmark、不保存模型。直接捕获 reward reversal 标记及 actor 处理的同一行 advantage、最终 mask；核对实际 Optax 更新数、逐步删除数、LOO 保留下限、同 seed prompt 顺序/初始 LoRA/污染指派与统一模型和提交。输出逐行决策及合并/逐 seed 分层表。
- 验证与待办：CPU 审计 7 项（含真实 JAX/NNX DTV/LOO JIT 小模型对照与 4/20 组 dry-run）、benchmark 回归 30 项、Ruff E9/F、`bash -n`、`git diff --check` 通过。完整 reward-rank-noise suite 本机缺 metrax，需服务器 CPU 复核，再执行真实 TPU smoke。未提交、推送、初始化 TPU 或运行远端；报告仅代表前 32 步。

## 2026-11-14 — 核实 GSM8K 难度标签

- 无代码改动，仅更新 `develop.md`。核对 [OpenAI 原始数据说明](https://github.com/openai/grade-school-math#dataset-details) 和 [TFDS schema](https://www.tensorflow.org/datasets/catalog/gsm8k#feature_structure)：无逐题官方难度标签。现有在线审计可按 prompt hash 离线关联参考解的算式标记数（复杂度 proxy），但未保存逐条 correctness，不能用 advantage 重建 0–4 条答对数。后者若需要，应区分固定模型预先估计的难度与在线观测成功率。未启动训练；`git diff --check -- develop.md` 通过。

## 2026-11-14 — 汇总 GRPO 正负 advantage 与污染分层过滤率

- 无代码改动，仅更新 `develop.md`。读取上级目录 `rebuttal_grpo_gsm8k_filter_audit_20261113_130114`，用 `python3 -m my_example.rebuttal.grpo_filter_audit` 从 20 个原始 run 重建 Markdown 和 JSON，均与归档相同，`exit_code=0`。每方法每条件为前 32 步、5 seed 共 2,560 条候选。
- Mismatch-20% 指派反转 vs 未指派：DTV 18/524=3.44% vs 74/2036=3.63%，DTV-Loo 143/524=27.29% vs 388/2036=19.06%；有效反转子集分别为 18/284=6.34% 和 143/288=49.65%，不作因果对照。Clean 正/负分别为 DTV 5.77%/4.98%、LOO 34.35%/43.11%；Mismatch 正/负为 DTV 7.81%/5.97%、LOO 34.00%/41.23%。零 advantage 均未删除；LOO 负高于正的方向在两个条件各 5 seed 一致，但指派反转组的汇总正负排序并非如此。
- 汇报边界：以上只描述早期训练，不能替代完整 691 步总体结果，也不能把训练 advantage 等同于答对/有用或把有效反转子集差异当作因果效应。未运行训练或访问远端；`git diff --check -- develop.md` 通过。

- Rebuttal 精简稿：无代码改动。按感谢、原完整训练总率与准确率增量、Assumption 1 对应的同题组内参考（DTV 含自身，LOO 排除自身并应用最低保留）、五 seed 前 32 步分层数据组织。对照本地 `summary.md`，保持正/负及指派/未指派顺序；不把分层结果外推至全程。仅更新日志，`git diff --check -- develop.md` 通过。

- Correctness 核查：无代码改动，仅更新本日志。逐行检查在线审计 20 份 `decisions.jsonl`、共 10,240 条，均未保存 `correct` 或 completion 正文；不能由 advantage 推断答对。独立 fixed-checkpoint utility 审计有 correctness 字段，但不能混作同一批在线结果。未启动补测；`git diff --check -- develop.md` 通过。

- Correctness pilot 估时：无代码改动，仅更新本日志。建议优先 seed5、Mismatch-20%、前32步，只添加独立的未污染数值答案正确性标记并沿用最终 mask；最低成本只跑 LOO，若需直接对比则同 seed 再跑 DTV。每方法 128 组/512 候选，报告正确/不正确与可选唯一正确的删除数及分母。历史审计 stdout 无耗时戳；参考已记录的 DTV/LOO 约378秒预热15步、稳定窗口约8秒/步，粗估缓存可用时单进程8–15分钟、两方法串行16–30分钟。结果仅作单 seed 早期描述，未实施或启动；`git diff --check -- develop.md` 通过。

## 2026-11-14 — 实现 DTV / DTV-Loo 短程 correctness 审计

- 改动范围：`my_example/rebuttal/{grpo_filter_audit.py,run_grpo_filter_audit.sh,README.md}`、`tunix/rl/grpo/grpo_learner.py`、`tests/my_example/grpo_filter_audit_test.py`、`develop.md`。新增独立 `correctness` 模式：仅 Mismatch-20%、seed5、DTV 与 DTV-Loo 各前32次真实更新，保留原691步学习率调度；不评测、不存 checkpoint、模型或回答正文。
- 记录与统计：采用仓库 GSM8K 评测的数值提取器，与未污染标准答案比较；correctness 位随同行 metadata 传给现有 actor 审计，与实际 post-cap mask 联合计数。输出全部、答对、未答对和同题唯一答对的删除数及分母，空层为 N/A；唯一答对为答对子集。未改训练 reward、advantage 或 mask。
- 验证与待办：10 项 CPU 审计测试通过（含真实 JAX/NNX actor JIT、两组 dry-run、正确性与污染/advantage 独立、Markdown/JSON 汇总）；从历史20组重建原 Markdown 和 JSON 逐字一致；Ruff E9/F、`bash -n` 和 `git diff --check` 通过。未提交推送或运行 TPU；服务器实测后仅作为单 seed 早期描述。

## 2026-11-14 — 将 correctness 短跑分成 Clean 和 Mismatch-20% 两个独立队列

- 改动范围：`my_example/rebuttal/{grpo_filter_audit.py,run_grpo_filter_audit.sh,README.md}`、`tests/my_example/grpo_filter_audit_test.py`、`develop.md`。在前一节尚未提交的实现上追加条件参数；每次只允许显式选择 `clean` 或 `mismatch0.2`，对应噪声 0 或 0.2。每台 v5p-16 用一个空闲 worker、4 颗 TPU，串行跑 DTV/DTV-Loo，均为 seed5、32 更新；各自生成独立汇总，不跨服务器混合记录。
- 验证：11 项 CPU 审计测试通过，包括两条件 dry-run、Clean 无反转标签、两套独立汇总与拒绝错误条件；历史五 seed 审计的 Markdown/JSON 复算逐字一致。Ruff E9/F、`bash -n`、`git diff --check` 通过。未提交、推送、连接服务器或启动 TPU，真实运行仍待验证。

## 2026-11-14 — 补齐 correctness 审计其余四个 seed

- 改动范围：`my_example/rebuttal/{grpo_filter_audit.py,run_grpo_filter_audit.sh,README.md}`、`tests/my_example/grpo_filter_audit_test.py` 和 `develop.md`。新增 `correctness-rest`，每个条件单独在同一个 worker 串行跑 DTV/DTV-Loo × seed 0/13/21/42，各 32 次更新，不重跑 seed5。原训练算法、691 步调度和 correctness 定义均不变。
- 汇总：每条件四个新 seed 共 2,048 条/方法；可用 `--seed5-root` 离线合并同条件历史 seed5，共 2,560 条/方法。先加删除数和候选数再算比例；保留每 seed 和各自 commit，拒绝条件、模型/设备/JAX、评分定义或数据矩阵不一致。不同 worker 的 Clean 与 Mismatch-20% 不混合。
- 验证与待办：13 项 CPU 测试通过（含两条件各八组 dry-run、四/五 seed 分母与跨 commit 汇总）；旧五 seed advantage 审计 Markdown/JSON 逐字复现，Ruff E9/F、`bash -n`、`git diff --check` 通过。未提交、推送或启动 TPU。

- 诊断：无代码改动，仅更新本日志。用户 Mismatch-20% seed0 DTV 在至少 8 步后因 correctness 审计直接 `float("54,000")` 抛错；与 HBM 警告无关。用本地 Python 复现，确认预测提取器另有逗号截断限制；当前建议仅规范化合法带千分位的标准答案以保留已完成统计口径，预测提取、训练 reward 与 mask 不变。失败 run 不生成最终决策文件或 checkpoint；串行队列遇到退出码 1 停止。未执行远端；`git diff --check -- develop.md` 通过。

## 2026-11-14 — 修复 correctness 审计的 GSM8K 标准答案千分位解析

- 改动范围：`my_example/rebuttal/grpo_filter_audit.py`、`tests/my_example/grpo_filter_audit_test.py` 和 `develop.md`。仅在审计中转换合法千分位标准答案（如 `54,000`），不改模型回答提取、训练 reward、advantage、mask 或结果 schema；已成功完成的 seed5 结果仍可合并。
- 验证与待办：CPU 审计 14 项通过，包含千分位、非法逗号、原模型回答提取不变；旧五 seed advantage 汇总 Markdown/JSON 逐字复现。Ruff E9/F 和 `git diff --check` 通过。未提交、推送或启动 TPU；失败的 Mismatch-20% 四 seed 队列须用新目录从 seed0 重启。

## 2026-11-14 — 对齐 correctness 四 seed 与原 advantage 五 seed

- 改动范围：无代码改动，仅更新 `develop.md`。用 Python 标准库读取两份 correctness 附件与原 20 个 advantage run。核对每条分组分母、正确/不正确边际和四 seed 汇总；两份附件只包含 0/13/21/42，不把原 advantage 的 seed5 当作 correctness 数据。
- 结果：重叠的 16 个 method × condition × seed 总删除数/候选数完全一致。Clean DTV 58/2048、LOO 400/2048；Mismatch-20% DTV 59/2048、LOO 414/2048。加原 advantage 的 seed5 后为 74/2560、531/2560、92/2560、531/2560。所有 advantage 零值候选均未过滤；总体仍包括它们。历史正式 691 步与新前 32 步另列，不按单条记录合并独立运行。
- 验证与待办：离线对照逐 seed 与 pooled counts、污染分层和非零 advantage 分母；`git diff --check -- develop.md` 通过。两份 seed5 correctness 原始或汇总产物仍待提供，不需要因此重跑；未访问远端。

- 32 步表复核：无代码改动，仅更新本日志。从逐 seed advantage 汇总重算正/负/零与总体，确认用户 LaTeX 中四行正负百分比正确；限制到 correctness 附件的四 seed 后，每方法每条件的两种分层总计完全相等。此次不引用 691 步比例，五 seed correctness 不补猜。验证：Python 计数断言与 `git diff --check -- develop.md` 通过。

- 补齐 seed5：无代码改动，仅更新本日志。合并用户提供的 seed5 correctness 与两份四 seed 附件。Clean DTV/LOO 正确过滤 44/1232、235/1240，未答对 30/1328、296/1320；Mismatch-20% 为 52/1267、239/1236 和 40/1293、292/1324。四个总体均与五 seed advantage 一致（74、531、92、531 / 2560），且逐 seed 总数也一致。验证：Python 断言与 `git diff --check -- develop.md` 通过；未执行训练。

## 2026-11-15 — 添加 clean GSM8K 隔步定额 Self-Inf Filter

- 改动范围与文件：`my_example/run_dtv_flip.sh`、`tunix/rl/dtv_flip_trainer.py`、`tunix/rl/rl_cluster.py`、`tests/rl/dtv_flip_trainer_test.py`、`docs/dtv_flip.md`、`develop.md`。旧 Self-Inf filter 每步过滤负分，没有固定配额或频次。新增 `filter batch` 入口，启用步对完整梯度做标准 batch DTV，屏蔽配额内最低负分，按保留数归一化；跳过步走普通 GRPO。
- 对照配置：沿用 clean seed0/5/13/21/42、4×4 与 691 更新，pre/post 各 1319 题。比例 0.1 沿用最近偶数规则，16 条最多过滤 2 条。频率 2 选择第 1、3、5…步。日志使用 `dtv_filter_*`，checkpoint 识别过滤模式。提供在 Eric 单 worker 上以时间戳目录串行启动的命令。
- 验证与待办：JAX 0.8.1 四设备 CPU 隔离 `dtv_flip_trainer_test.py` 31 项通过，含四设备 2/0/2 过滤、保留梯度数值、负分不足、路由、launcher 和 checkpoint 模式校验。Ruff E9/F、launcher 和队列 `bash -n`、五 seed 成功及失败停止模拟、`git diff --check` 通过。未提交推送、连接 Eric 或运行真实 TPU。

## 2026-11-15 — 准备 clean GSM8K 每步定额 DTV filter 五 seed 队列

- 改动范围与文件：无代码改动，仅更新 `develop.md`。沿用 Eric 单 worker、clean GSM8K 与固定 batch 配额 0.1，用 `frequency=1` 每次 actor 更新启用。按 DTV 分数由低到高最多过滤 2/16 条负分 completion。顺序运行 0/5/13/21/42，输出使用独立 `freq1` 上海时间戳目录。
- 验证与待办：核对已提交 `37af0d4` 的 launcher 与 trainer；外层及后台命令 `bash -n`，模拟五 seed、参数传递和 seed13 失败即停，`git diff --check` 通过。待 Eric 空闲后手动启动。

## 2026-11-15 — 在 ziao2 双 worker 并行准备每步 DTV filter seed21/42

- 改动范围与文件：无代码改动，仅更新 `develop.md`。从 `node-v5p-16-ziao2`（`us-central1-a`）worker0 快进到已提交分支，归档运行源码及提交号，经 gcloud 内网 SCP 暂存到 worker1。校验包 SHA256，rsync 备份覆盖文件并校验安装，保留各 worker 的环境、数据和日志。
- 启动：worker0 seed21、worker1 seed42，各单进程四本地 TPU，clean GSM8K、`filter batch`、k=0.1、frequency=1。沿用 4×4、691 更新、pre/post 各 1319 题，输出上海时间戳目录。
- 验证与待办：核对 Google Cloud SCP/SSH 参数及归档路径，外层、远端安装和后台启动片段 `bash -n`，`git diff --check` 通过。实际 SSH、文件权限、同步与 TPU 启动由服务器执行。

## 2026-11-17 — 排查同 seed 的跨服务器 GRPO 结果分歧

- 改动范围与文件：无代码改动，仅更新 `develop.md`。核对 GSM8K 的 seed 仅直接注入数据 shuffle 和 rollout，模型下载未显式固定 Hugging Face revision，LoRA 调用未显式传实验 RNG。Qwix 官方实现的缺省路径可使用固定 RNG，因此不能据此认定 LoRA 随机。launcher 加载的本地 .env、checkpoint 恢复、实际导入源码与设备/依赖配置均需按 run 核对。
- 诊断：先检查 pre/post 指标、完成步数、restore 与实际过滤配置，再比较早期 rollout、reward、KL、输出长度和 DTV 分数/权重。JAX/XLA 数值差异可改变采样及近零 score 的符号，在线 rollout 可放大早期差异；无两份运行材料时无法确认具体根因。
- 验证与待办：静态核对 seeding、模型、评测、过滤与 checkpoint 入口，并比对 JAX 和 Qwix 官方文档，`git diff --check -- develop.md` 通过。未读取或重跑服务器训练。

## 2026-11-16 — 复核 GSM8K DTV 与 Grad-norm 50% 的配对显著性

- 改动范围与文件：无代码改动，仅更新 `develop.md`。使用历史 Grad-norm 50% 五 seed 评估表、Clean DTV 评估表，以及 `gs://node-v5-jason/GRPO_GSM8K/saved_mismatch20/logs/` 下五个 DTV 评估 JSON，按 seed 0/5/13/21/42 配对；每次评估 1,319 题。
- 验证：只读 `gcloud storage cat` 核对 Mismatch-20% 的 post-train 记录，离线 Python 使用配对差值与 df=4 的 t 分布复算。Clean exact：DTV − Grad-norm −1.0917 pp，p=0.27451349，与 rebuttal 记录的 0.275 一致；Mismatch-20% exact：+1.9409 pp，p=0.38196816，95% CI [−3.5501, +7.4318] pp。Partial 的 p 值分别为 0.48783963 与 0.41346665。`git diff --check -- develop.md` 通过。
- 风险/待办：没有证据支持两条件下的单独方法差异达到双侧 0.05 显著性；均值排名反转本身也不构成对方法与污染条件交互效应的检验。未运行训练或修改远端数据。

## 2026-11-17 — 核对 GSM8K global/eval/rewards/sum 曲线口径

- 改动范围与文件：无代码改动，仅更新 `develop.md`。图来自训练循环的周期性 validation reward。默认把 TFDS train 的 3072 条按四题分 batch，691 批用于训练，余下 77 批（308 题）用于训练内评估，每题生成四条。纵轴是各条 completion 的 reward 分量求和后再跨 completion 求均值。完整 1319 题是独立 pre/post test accuracy，另存 eval JSON。
- 验证与待办：只读核对 launcher、`main.py` 数据切分和 `rl_learner.py` eval/聚合。672 是默认 32 步间隔下 691 以内最后的评估步，仅凭曲线末步不能确认是否训练完成。`git diff --check -- develop.md` 通过。

## 2026-11-17 — 检查跨 v5p 主机 seed21 第 126 步 loss 分歧

- 改动范围与文件：无代码改动，仅更新 `develop.md`。用户提供的 v5p-8 与 v5p-16 单 worker 启动摘要一致。提供只读检查命令，输出当前环境版本、run 启动及恢复信息、早期与 112–142 步的 TensorBoard 和 DTV 过滤决策。Actor 更新步与 rollout global step 分开打印。检查过滤前后 loss、KL、reward、completion 长度、过滤数与非有限数。
- 验证与待办：核对原 TensorBoard exporter、logger、决策字段与 Grain 官方 profiling 文档。合成数据验证第 126 步输出、缺失 tag 与非有限数定位，shell 及 Python 语法、`git diff --check -- develop.md` 通过。未读取两台服务器上的实际指标，根因待比较。

## 2026-11-17 — 对齐 v5p-8 与 v5p-16 的 seed21 训练日志

- 改动范围与文件：无代码改动，仅更新 `develop.md`。读取两份用户附件。模型 snapshot、mesh (4,1)、训练前 623/1319 和配置摘要吻合。v5p-8 的 Flax/Optax 为 0.12.6/0.2.8，v5p-16 单 worker 为 0.12.5/0.2.6。已记录的 actor 指标从第 3 步、rollout 指标从 global step 2 出现差异。
- 峰值：v5p-16 的 actor 第 127 步过滤前 loss 2.6634319、过滤后 3.0427449、保留样本平均 KL 38；beta 0.08 时 KL 项约 3.04。第 128 步 loss/KL 回落至 0.022808131/0.012695312，global eval step 128 reward 为 1.875。可见窗口支持一次 KL 峰值，附件无最终 post-train，无法判定整轮 collapse。软件版本与主机差异需受控比对。
- 验证与待办：Python 按 actor/global 步号分别对齐，复算峰值、配额和 KL 贡献；核对 GRPO KL 与过滤后保留均值，`git diff --check -- develop.md` 通过。未执行远端训练。

## 2026-11-17 — 设计同主机交叉环境复现与 KL 尖峰诊断

- 改动范围与文件：无代码改动，仅更新 `develop.md`。在 v5p-16 单 worker 的独立 venv 重建 v5p-8 依赖，先对照同主机原环境与重建环境的 clean seed21 前 8 步。保留 691 步调度、数据切分、过滤和 rollout，记录首批输入与 LoRA 初始状态、前两次更新及第三批生成 token。当前现有 audit launcher 是 group/policy 路径，不能直接代替定额 batch/full DTV filter。
- 后续：若早期轨迹随环境变化，则在兼容依赖下拆查 Flax 与 Optax；若同环境跨主机仍分叉，再核对 runtime、设备布局与 XLA。复现特定尖峰时观察 120–135 步的逐 completion KL 与最大有效 token log-ratio，并结合训练后评测判定是否持续。
- 验证与待办：核对 launcher、warmup 依赖 max_steps、KL 估计器和现有审计入口，参考 Python venv 与 pip freeze 官方文档，`git diff --check -- develop.md` 通过。未实施 probe、迁移环境或启动训练。

## 2026-11-17 — 准备 v5p-8 环境包与 v5p-16 worker1 独立实验目录

- 改动范围与文件：无代码改动，仅更新 `develop.md`。从 v5p-8 的实际 venv 导出依赖版本并打包可离线安装的 wheels。排除本地 Tunix 安装，由 v5p-16 worker0 另打包已提交的启动源码及 commit。通过 TPU VM SCP 传到 worker1 后，在全新目录解包并用同 Python 版本重建 venv。保留目标已有数据与凭据路径。
- 验证与待办：核对 pip wheel 与离线安装新 venv 方式；三段命令 `bash -n`、代码归档路径及 `git diff --check` 通过。预检归档 SHA256、Python 版本和架构、包版本差异、pip check 和 CPU 导入。未实际下载 wheels、传输或启动 TPU。worker1 对照应固定同一代码和数据，分别使用原环境与新环境。

## 2026-11-17 — 排查 worker1 环境恢复提前退出

- 改动范围与文件：无代码改动，仅更新 `develop.md`。复用 worker1 的两个归档和 SHA256 文件，提前检查可读性和校验和，逐个输出可用解释器及签名。用环境包里的 pip wheel 启动离线安装，并校验已安装依赖的版本。
- 验证与待办：本地 `bash -n` 通过。用合成归档验证 SHA 校验、离线安装、版本一致、CPU 导入检查入口和解释器签名不匹配时的退出提示。`git diff --check -- develop.md` 通过。旧命令的具体退出点仍待 worker1 输出确认，真实 wheelhouse 和 TPU 运行尚未验证。

- 权限跟进：无代码改动，仅更新 `develop.md`。worker1 的安装输出确认当前服务账号无法读取 Jason 所有的 0711 环境归档。提供仅针对两个归档及各自校验文件的 `sudo chown` 和 `chmod 600`，由当前账号重跑安装。四文件命令本地 `bash -n` 通过，远端 sudo 和安装结果待验证。

- Python 版本跟进：无代码改动，仅更新 `develop.md`。worker1 已通过文件读取和 SHA 校验，现有系统 Python 为 3.11.13 和 3.10.12，归档要求 3.11.15。核对 Astral 20260807 release 的 Linux x86_64 GNU 3.11.15 预编译包及 SHA256。提供在当前用户目录下载、校验和解压的命令，通过 `DTV_BASE_PYTHON` 复用原安装脚本。命令本地 `bash -n` 通过；远端下载、导入和训练待验证。

- 安装完成跟进：无代码改动，仅更新 `develop.md`。worker1 回传 `SETUP PASS`，确认新环境通过包版本、依赖和 CPU 导入检查，JAX/Flax/Optax 分别为 0.8.1/0.12.6/0.2.8，源码归档记录为 `37af0d4`。另段系统 Python 不匹配日志对应未提供独立解释器的安装路径。下一步用新 venv 检查训练/测试目录权限和 TPU 单进程四本地设备。命令本地 `bash -n` 与 `git diff --check -- develop.md` 通过，TPU 和 seed21 训练尚未验证。

- TPU 预检跟进：无代码改动，仅更新 `develop.md`。附件记录独立环境的 TPU 预检通过，backend 为 TPU，拓扑为 (1, 4, 4)。随后 `ll` 是原 repo，显示另一套候选 venv `.venv_jax081_1117`。给出使用两套解释器绝对路径读取版本的命令，待核对候选环境版本。命令本地 `bash -n` 与 `git diff --check -- develop.md` 通过，未开始训练。

## 2026-11-17 — 将 worker1 重建环境迁入原仓库

- 改动范围与文件：无代码改动，仅更新 `develop.md`。在原仓库 `.venv_jax081` 的最终路径创建 venv，复用现有 3.11.15 和离线 wheels，避免启动脚本中的解释器路径过期。若目标已存在则停止。核对版本清单、依赖和 CPU 导入后再清理旧副本。
- 验证与待办：核对 Python 3.11 venv 官方迁移说明。命令通过本地 `bash -n`，用模拟 wheelhouse 验证离线安装、版本清单、激活路径及目标已存在时停止，`git diff --check -- develop.md` 通过。待 worker1 执行。

## 2026-11-17 — 排查 worker1 定额 DTV filter 启动失败

- 改动范围与文件：无代码改动，仅更新 `develop.md`。原命令可能在日志建立前因 launcher 校验或 venv 路径静默退出。给出 worker1 后台命令，优先使用仓库 `.venv_jax081` 并核对版本，该路径不可执行时回退至已通过 TPU 预检的独立 venv。使用 worker0 的 `37af0d4` 归档源码，沿用 clean GSM8K seed21、单进程四芯片、0.1 定额和 frequency=1。将预检和训练写入同一 nohup 日志。
- 验证与待办：核对归档 launcher 参数。外层及后台脚本通过语法检查，模拟路径回退、两个解释器缺失时的日志和退出码，以及 seed21 与过滤参数传递。`git diff --check -- develop.md` 通过。原启动失败原因及真实训练仍待 worker1 日志确认。

- 启动成功跟进：无代码改动，仅更新 `develop.md`。用户确认新命令启动成功。提供只读命令复查旧仓库的 filter 入口与两个 Python 路径，核对新日志是否启用了独立 venv 及实际源码。语法和 `git diff --check -- develop.md` 通过。旧命令的精确失败位置仍取决于当时输出或当前复查结果，训练完成状态未验证。

- 运行环境确认：无代码改动，仅更新 `develop.md`。用户提供的 run 日志显示 Qwix 和 Google 包从原仓库下的 `.venv_jax081/lib/python3.11/site-packages` 加载，Python 为 3.11.15，模型已加载并使用 (4, 1) mesh。结合启动脚本进入模型加载前的版本断言，可确认使用迁移后的 v5p-8 环境。日志摘录尚无 actor 更新或最终评测，训练状态待运行日志确认。

## 2026-11-17 — 对齐迁移环境后 seed21 的早期 actor 指标

- 改动范围与文件：无代码改动，仅更新 `develop.md`。读取迁移后 v5p-16 worker1 的 tqdm 摘录和旧两份 TensorBoard 导出。按 37af0d4 的指标实现将历史逐步 loss 转为累计均值并取三位小数。新 run 前 8 步全部匹配旧 v5p-8，第 3–8 步均与旧 v5p-16 worker0 不同。新摘录可确认完成至第 23 步。旧 v5p-16 的第 127 步 loss/KL 为 3.0427449/38，v5p-8 为 -0.019452624/0.018188477。
- 验证与待办：标准库复算并断言两组比较，核对 37af0d4 的进度条与指标聚合，`git diff --check -- develop.md` 通过。早期匹配证据支持软件环境带来的差异，原异常在 worker0、新 run 在 worker1，需同一 worker 对照才能单独归因。待新 run 取得 120–135 步的逐步 KL 和 loss。

## 2026-11-17 — 核对 GSM8K 软件依赖影响与审稿回复依据

- 改动范围与文件：无代码改动，仅更新 `develop.md`。从原始日志核对已记录的版本、rollout 和 DTV 决策。历史 run 在 rollout global step 2 的 reward 和长度分开，actor 第 3 步过滤条数同为 2，过滤索引分别为 1,2 和 2,3。核对 37af0d4 的 rollout PRNG、top-k/top-p sampling、NNX LoRA/autodiff、DTV 负分排序、AdamW 和指数 KL 估计器。
- 验证与待办：对照 Flax 0.12.6 release、Optax 0.2.6 与 0.2.8 的 AdamW 源码和 JAX 数值兼容性文档。两版 AdamW alias 的三项更新链相同，新版支持 weight-decay schedule；当前 GSM8K 使用标量 weight decay。当前日志支持 online rollout 与过滤决策发生分歧，以及重建依赖后早期 loss 匹配，单包和首个分歧张量待查。提供审稿英文表述与固定输入的阶段定位方案，未启动新实验。`git diff --check -- develop.md` 通过。

## 2026-11-17 — 同步 ziao1 worker1 的 seed21 run 到 worker0

- 改动范围与文件：无代码改动，仅更新 `develop.md`。提供从 `node-v5p-16-ziao1` worker1 使用 TPU VM SCP 内网递归复制指定 run 到 worker0 同级 logs 的命令，并在 worker0 输出主机名和目录占用。
- 验证与待办：核对 Google Cloud CLI 的 `--worker`、`--internal-ip`、`--recurse`，命令通过本地 `bash -n` 与 `git diff --check -- develop.md`。实际传输与目标写权限待远端执行。

- 权限跟进：无代码改动，仅更新 `develop.md`。SCP 已连上 worker0，创建目标 run 目录时被拒绝。给出在 worker0 端用 `sudo install -d` 只为本次 run 建立可写目录，再从 `run/.` 直接递归复制内容。核对本地 gcloud 路径实参保留逻辑，使用 OpenSSH 本地 SFTP 模拟上级目录不可写场景，确认隐藏文件和嵌套内容进入现有 run 目录。命令通过 `bash -n` 与 `git diff --check -- develop.md`，实际远端 sudo 和复制待验证。

## 2026-11-17 — 汇总 Seed21 两条完整 GSM8K 训练

- 改动范围与文件：无代码改动，仓库仅更新 `develop.md`。读取同级 `Seed21` 两条历史 run 的 nohup、DTV 决策、跳过计数及评测导出，与早期 TensorBoard 摘录对齐。两条均完成 691 更新，测试 623/1319 起点一致，最终 v5p-8 为 754/1319、v5p-16 worker0 为 128/1319。迁移环境的 worker1 run 未在该目录。
- 时间线：rollout global step 2 首次可见分歧，actor 第 3 步首次分歧 DTV 分数与 mask，第 5 步过滤数量首次不同。第 127 步 KL=38 而下一步回落；验证 reward 第 160 步见顶，第 192 起持续下滑，第 288 跌破初始值，至第 672 未恢复为正。全程实际过滤 843/11056 与 669/11056，最终累计均值 KL 分别约 0.056 与 0.282。
- 验证与待办：逐条断言 691 条决策、配额和过滤数，并与导出 CSV 逐步交叉验证；用 stdout 复核完整评测与累计指标。生成工作区外 `seed21_validation_reward.png`，逐点核对两组 22 个 CSV 数据点，渲染后目视检查。`git diff --check -- develop.md` 通过。完整逐步 TensorBoard、token 轨迹、迁移环境的最终结果未在 Seed21 目录，单包归因仍未验证。

## 2026-11-23 — 核查 GSM8K Tunix 的官方代码基线

- 改动范围与文件：无代码改动，仅更新 `develop.md`。检查本地完整 Git 历史、远端引用、版本声明和自定义分支起点。
- 结论：当前 `for_GRPO_8kBaseline` 与 `origin/main` 的共同祖先为 `c948ebe21c2edb2fcc4d152e1bd7192011229001`，官方作者 Zachary Garrett，提交时间 2025-12-22，消息 `Code update`。首个自定义提交 `486ee09bc57549a26de6004e967031b5f2fd2f76`（2026-01-07，Add GRPO example and dynamic batch curation）的唯一父提交即该共同祖先。该官方基点及当前 `pyproject.toml` 均声明 `google-tunix` 0.1.6，二者该文件无差异；准确引用应给出官方 commit，而非声称从已核验的 v0.1.6 release tag 克隆。原实验 `6fba11c` 也有相同官方共同祖先。
- 验证：`git merge-base HEAD origin/main`、`git merge-base 6fba11c origin/main`、`git show` 父提交和版本声明、`git diff c948ebe HEAD -- pyproject.toml`、`git diff --check -- develop.md` 通过。官方 GitHub/原始文件网页读取返回 Cache miss，未据此作额外在线验证；本地没有 tag 引用。未 fetch、切分支、训练或提交推送。

## 2026-12-12 — 记录 GSM8K flip 的完整梯度与伪代码

- 改动范围与文件：无代码改动，更新 `docs/dtv_flip.md` 和 `develop.md`。沿实际 launcher、GRPO loss、DTVFlipTrainer 与优化器调用核对 full policy+beta*KL 的评分与翻转范围，新增完整 loss 定义、DTV/LOO 参考范围、两种配额、frequency、signed mean、原优化器及日志伪代码。明确 batch 的 16 条评分与每题 4 条 advantage 分组、LoRA 求导范围、KL 日志保持普通均值、Random Flip 和 Filter 的差别。
- 验证命令与结果：只读逐函数核对实现；标准库 AST 提取实际 nearest_even_quota，验证 16/32/64/512 的 0.1 配额为 2/4/6/52，复核旧配额序列 1/2/1/2/2 和 frequency=2 相位 1/3/5；检查 Markdown 围栏与代码引用。`git diff --check -- docs/dtv_flip.md develop.md` 通过。
- 已知风险/待办：本次仅补充实验说明，未执行训练或改动梯度计算。具体历史 run 仍以其 decisions JSONL 的 scope、quota_policy、frequency、score_objective 和 flip_application 为准。梯度累积时各 micro-batch 独立评分与配额，频率共用 actor update 相位。

## 2026-12-21 — 评估旧 Tunix 增加 SAGE EMA 的改动范围

- 改动范围与文件：无代码改动，仅更新 `develop.md`。检查 DTVFlipTrainer、launcher、RL cluster 与 checkpoint 管理，评估新增 batch SAGE reference 并复用现有 flip/filter 预算、频次与聚合的实现复杂度。当前代码尚无 SAGE EMA 状态。
- 核对结果：现有训练步骤已具有完整梯度、选负分和两种编辑聚合。主要新增项为 FP32 EMA 状态和偏差校正、跨逻辑更新的状态管理、方法入口及日志。旧 checkpoint 仅保存模型参数与 JSON metadata，EMA 张量需要专门保存和恢复。原 vmap 形成 per-completion 梯度树，真实 1B 的流式实现需要额外计算与有限精度一致性验证。
- 验证与待办：只读追踪 `_train_step`、`signed_mean`、`_kept_mean`、frequency 相位、Optax MultiSteps 和 checkpoint save/restore。`git diff --check -- develop.md` 通过。建议 frequency 仅控制编辑、EMA 每次逻辑更新推进一次，作为待确认的设计语义。既往 EMA 失败实现未提供，无法由旧 pre-train accuracy 判断其故障来源；本次未实现或运行 SAGE。

## 2026-12-21 — 本地实现旧 Gemma/GSM8K SAGE EMA

- 改动范围：新增 batch SAGE 的 flip/filter 分支，保留原 GRPO full policy+KL loss。FP32 原始均值进入未校正 EMA，并按逻辑更新计数校正 reference；frequency 只控制编辑，跳过步仍推进 EMA。流式逐 completion 梯度避免 N×P 数组；原 learner 分次传入的累积 micro-batch 跨调用合并，一次逻辑 batch 只更新一次 EMA/Adam。复用现有最近偶数/累计预算和稳定负分选择，另支持 all-negative。
- 修改文件：新增 `tunix/rl/sage_trainer.py`、`my_example/run_sage.sh`、`tests/rl/sage_trainer_test.py`、`docs/sage.md`；修改 `tunix/rl/rl_cluster.py`、`tunix/rl/grpo/grpo_learner.py`、`my_example/run_dtv_flip.sh`、`my_example/main.py` 和 `develop.md`。SAGE 默认禁用训练 checkpoint 加载/保存及最终 merged 模型导出，post-eval 使用内存参数。新增 smoke 输入截断保留原691步LR schedule和数据切分。
- 验证：新建 `/private/tmp/tunix-sage-venv` 本地CPU环境，JAX/JAXlib 0.8.1、Flax 0.12.6、Optax 0.2.8。四CPU隔离模式 SAGE 14项通过，包含 EMA前三步解析式、beta0与旧DTV/Adam的FP32和BF16对照、真实GRPO loss的16条评分、signed full loss梯度、零预算、frequency跳过步、padding、LoRA与四设备JIT、非有限loss不推进状态、跨调用梯度累积、checkpoint关闭和launcher。旧 DTV flip 回归31项通过。命令为 `TUNIX_SAGE_TEST_ISOLATED=1 JAX_PLATFORMS=cpu XLA_FLAGS=--xla_force_host_platform_device_count=4 /private/tmp/tunix-sage-venv/bin/python -m unittest discover -s tests/rl -p sage_trainer_test.py`，旧回归使用 `TUNIX_FLIP_TEST_ISOLATED=1` 与 `dtv_flip_trainer_test.py`。Ruff E9/F、py_compile、两个launcher的bash -n和git diff --check通过。
- 已知限制：隔离测试替代Trainer基类，不代表完整生产依赖/真实1B/TPU验证；本地Python为3.12。流式与旧并行归约可能存在舍入差异，BF16对照采用显式容差，不声称位级复现。JSONL保存逐条决策和梯度均值/EMA/reference范数，不保存完整梯度向量；无checkpoint时中断需从头重跑。
- 执行范围：最初获授权时仅查询过TPU节点列表，未启动远端任务。用户随后明确只改本地，后续无TPU访问、提交或推送。服务器smoke与训练留待用户执行。

## 2026-12-22 — 提交 SAGE 实现并准备正式启动命令

- 改动范围与文件：本次无训练代码新增，仅更新 `develop.md`，提交已验证的 SAGE 实现、测试、启动脚本和相关算法文档。其余 rebuttal 文件保留工作区改动。
- 启动口径：按前文主验证条件准备 seed21、Mismatch-20%、beta_EMA=0.5、固定 batch fraction=0.1、frequency=1 的单 worker 四芯片命令，原691次更新、768生成上限和完整pre/post评估，checkpoint及模型导出关闭。16条有效completion的最近偶数配额为2，实际编辑数受有限负分候选数量限制。
- 验证：复核 SAGE 14项与旧DTV回归31项通过的本地日志；Ruff E9/F、两个launcher及服务器命令的bash -n、git diff --check通过。本次提交推送结果以Git输出为准，未执行服务器拉取或训练。

- 五 seed 跟进：无代码改动，仅更新 `develop.md`。核对 SAGE 经 run_dtv_flip.sh 调用同一个 run_grpo_gemma.sh，数据、Gemma、LoRA、采样、KL、AdamW与评估使用当前旧版DTV flip配置。确认五seed集合为5/0/13/21/42，并按用户要求提供该顺序的串行队列；条件继续用上一条Mismatch-20%，beta_EMA=0.5、batch比例0.1、frequency=1。模拟核对顺序与参数，以及seed13失败时队列退出码7并停止。`bash -n`、模拟队列和 `git diff --check -- develop.md` 通过。SAGE实现提交2b7400a已推送，队列未在服务器执行。

## 2026-12-22 — 修复 SAGE 冻结 backbone 的跨 trace 状态错误

- 现象与原因：服务器 pre-train 为623/1319，首次 actor lowering/求导报 `Cannot mutate Param from a different trace level`。SAGE 原 functional_loss 捕获了外层冻结NNX Param对象，生产 compute_per_token_logps 的嵌套NNX JIT在内层回写状态触发trace检查。先前tiny forward测试未覆盖该冻结状态与嵌套JIT组合。
- 修改文件：`tunix/rl/sage_trainer.py`、`tests/rl/sage_trainer_test.py`、`docs/sage.md`、`develop.md`。改用可训练及冻结状态的纯数组叶子作为functional gradient输入，并在当前trace内重建两部分NNX状态；EMA、loss、预算及编辑公式沿用已有实现。
- 验证：新增最小重现测试在修复前触发同样TraceContextError。修复后，SAGE16项分别在Flax0.12.5和0.12.6、JAX0.8.1/Optax0.2.8的四CPU隔离模式通过，覆盖实际production logps/GRPO loss/NNX JIT装饰器、小型冻结backbone+LoRA、首次lowering、optimizer donation与连续三步。原DTV回归31项通过，Ruff E9/F、语法及git diff --check通过。
- 待办：推送该修复后由用户在原服务器环境执行三步smoke，再重启五seed队列。真实Gemma/TPU运行仍待确认，本地未访问TPU。

- 服务器拉取冲突核对：无代码改动，仅更新 `develop.md`。按用户清单逐项检查，本地9个modified路径与54个服务器untracked路径均存在，全部已纳入HEAD 8a3aa8a且这些路径本地无未提交改动。服务器基点4d662c2跟踪上述9个路径、未跟踪上述54个路径，并且是8a3aa8a祖先。冲突符合旧Git基点配合后续源码复制的状态，具体服务器本地差异内容尚未读取。Python逐路径检查、git ls-tree/status/merge-base及git diff --check通过。

- 直接对齐远端：无代码改动，仅更新 `develop.md`。用户选择直接使用Git内容，提供服务器原目录fetch并reset --hard FETCH_HEAD的命令，覆盖tracked修改及妨碍写入的同路径untracked文件。远端树未跟踪data/logs/venv路径，临时Git仓库验证该场景下这些无关目录保留。未在用户服务器或本地项目执行reset；git diff --check通过。

- reset权限跟进：无代码改动，仅更新 `develop.md`。附件确认fetch成功、reset因源码目录创建/删除权限失败并中止，不能据此认为源码已对齐。提供修复当前项目顶层、.git和报错涉及的my_example/tunix/tests/docs目录所有权与owner写权限，再重新fetch/reset的命令；logs只调整顶层，以便创建新run。脚本bash -n和git diff --check通过，远端权限和reset结果待用户执行。

- 五seed启动静默退出跟进：无代码改动，仅更新 `develop.md`。用户输出确认服务器位于for_GRPO_8kBaseline且pull成功。核实2b7400a为8a3aa8a祖先，旧命令后续test检查可能因venv/数据不可访问静默退出。提供显示HEAD、修复祖先、Python路径权限/符号链接、数据访问和实际包版本的只读命令。bash -n和git diff --check通过，真实退出位置待服务器诊断输出确认。

- venv权限定位：无代码改动，仅更新 `develop.md`。namei确认venv解释器指向SA家目录内的 `dtv-cpython31115.1dqMni/python/bin/python3.11`，该运行时父目录0700阻止Jason访问。提供只为该Python运行时增加遍历/读取执行权限，并将项目venv归属当前账号的命令，随后检查Python与JAX/Flax/Optax导入。bash -n和git diff --check通过；未在服务器改权限或执行训练。

## 2026-12-23 — 审计 SAGE EMA Flip 五seed退化与历史环境线索

- 改动范围与文件：无代码改动，仅更新 `develop.md`。按用户指定顺序0/5/13/21/42读取五组pre/post JSON，post正确数为512/631/709/464/704，总题数均1319，pre均623。重算准确率38.8173/47.8393/53.7528/35.1782/53.3738%，五seed均值45.7923%、样本标准差8.4609个百分点，较pre平均低1.4405个百分点。
- 历史核对：原始附件确认2026-11-17异常run位于ziao1 v5p-16 worker0（t1v-n-a9c72b46-w-0），Flax0.12.5/Optax0.2.6；正常Eric v5p-8（t1v-n-24d57121-w-0）为0.12.6/0.2.8。JAX/JAXlib0.8.1与libtpu0.0.30一致。旧Clean DTV filter seed21测试分别128/1319与754/1319。迁移到ziao1 worker1后仅有已核对的早期轨迹，不能用历史记录确认本轮实际包版本或单包根因。

- 补充核对：无代码改动，仅更新本日志。原始附件核实上述主机/版本组合；五seed按用户明确的0/5/13/21/42顺序映射到worker0/0/0/1/1。worker0均值46.8031%、worker1均值44.2760%，两组seed不同，不能据此估计worker效应。代码中beta0评分会把reference转回梯度dtype，beta0.5使用FP32内积；属于需量化的评分精度差异。提供两worker只读环境及源码哈希检查命令，bash -n通过。未修改算法或访问TPU。

- 环境检查回传：无代码改动，仅更新 `develop.md`。用户输出确认worker0为Python3.11.13/Flax0.12.5/Optax0.2.6，worker1为3.11.15/0.12.6/0.2.8，JAX/JAXlib0.8.1、libtpu0.0.30、Qwix0.1.8、Grain0.2.18相同。两端HEAD均8a3aa8a，SAGE/model/train三文件SHA256与本地一致。五seed来自两个不同环境，worker1自身仍有seed21低分与seed42较高分，不能把全部退化归因于旧环境。回传末尾command-not-found由把终端提示符/输出当命令粘贴导致，版本查询本身已成功。下一步仍需实际run日志、决策和逐步KL来定位退化与比较实现；本次未更换服务器依赖或重训。哈希断言与git diff --check通过。
- 代码复核：EMA更新、偏差校正、当前batch纳入、负分稳定选择和full-gradient flip公式符合当前定义。SAGE还采用流式FP32归约；beta0评分保留旧dtype，beta0.5用FP32内积，两路径第一步数学reference相同而数值精度不同。真实Gemma固定rollout上的beta0与旧DTV等价尚未验证。旧评估器独立判定数值正确及完整格式，seed13准确率高于格式率符合代码行为。
- 验证与限制：标准库复算全部计数、差值和样本标准差，读取历史原始附件并逐函数核对，git diff --check通过。本轮只有最终JSON，本地未提供对应SAGE原始run，因此无法定位退化开始步、KL尖峰、实际编辑比例、EMA/reference范数或实际环境。若沿用上轮队列，本轮条件是Mismatch-20%，历史Clean filter结果只作为环境诊断线索。

## 2026-12-23 — SAGE 多步独立梯度复核与只读运行诊断

- 改动范围：未修改训练算法或启动配置。新增只读运行检查工具，补充多步独立梯度 oracle 和诊断说明。用户正在 worker1 重跑0/5/13，本次未访问TPU、调整依赖、重启或中止任务。
- 修改文件：新增 `my_example/rebuttal/inspect_sage_run.py`、`tests/my_example/inspect_sage_run_test.py`；更新 `tests/rl/sage_trainer_test.py`、`docs/sage.md`、`develop.md`。
- 核查结果：当前实现按原始full policy+KL逐条梯度形成FP32均值，每次逻辑更新推进一次未校正EMA和计数，偏差校正后共用reference；有限负分稳定排序、flip权重-1、原有效数分母、一次原优化器更新符合约定。流式单条求导/FP32归约与旧vmap归约有数值差异，beta0与正beta评分乘积/reduction精度也不同，真实Gemma固定rollout控制仍未验证。EMA保留裁剪前KL梯度；EMA与当前batch均值可冲突，属于需日志判断的算法机制，不据此认定实现错误。
- 工具读取：nohup/config及环境摘要、decision JSONL、完整评测JSON、验证reward CSV、可选TensorBoard事件；校验计数、frequency相位、配额、负分排序、符号和累计编辑比例，汇总梯度/reference范数峰值、由score重建的均值-reference余弦和逐步KL/loss。无模型加载和TPU初始化。无需复制venv、权重、checkpoint或.env。
- 验证：四CPU隔离模式SAGE17项通过，新增8步×flip/filter×frequency1/2显式逐条梯度对照，包含KL尖峰、AdamW和裁剪，核对EMA、score、权重、参数和Adam状态。命令 `TUNIX_SAGE_TEST_ISOLATED=1 JAX_PLATFORMS=cpu XLA_FLAGS=--xla_force_host_platform_device_count=4 /private/tmp/tunix-sage-venv/bin/python -m unittest discover -s tests/rl -p sage_trainer_test.py`。检查工具标准库4项测试、Ruff E9/F、git diff --check通过；补充3步真实SageTrainer JSONL写出与检查工具端到端联调，读取3条、违规0条，均值-reference余弦约0.99999999。非有限保护测试会按预期打印callback错误，测试整体通过。
- 限制/待办：现有SAGE完整原始run尚未提供，不能定位seed21/42的首次异常步或证明其故障原因。用户已给出的worker1 seed42 post=704/1319=53.3738%，高于pre=623/1319；若问题指中途loss或相对匹配DTV退化，需要对应轨迹和基线。tiny CPU测试通过不代表真实Gemma/TPU数值一致或方法收益得到验证。

- 提交推送跟进：用户授权上传本次检查工具。提交范围为上述五个诊断/测试/文档文件，训练实现未修改，其他rebuttal文件不包含。检查工具4项测试、Ruff E9/F和git diff --check再次通过。服务器读取命令通过bash -n及模拟目录端到端测试，自动选取已完成1319题post-eval且匹配SAGE flip/beta0.5/固定batch0.1/frequency1的seed21、42，排除未完成run及queue；多目录匹配时停止并提示。输出独立时间戳JSON报告，不启动模型或修改原结果。真实worker1读取待用户执行，提交推送结果以Git输出为准。

## 2026-12-26 — SAGE Group EMA 与 Mismatch-20% Flip 队列

- 改动范围和文件：tunix/rl/sage_trainer.py、tunix/rl/rl_cluster.py、my_example/run_sage.sh、my_example/run_dtv_flip.sh、my_example/run_sage_mismatch20_queue.sh、my_example/rebuttal/inspect_sage_run.py、tests/rl/sage_trainer_test.py、tests/my_example/inspect_sage_run_test.py、docs/sage.md、develop.md。
- TUNIX_SAGE_EMA_TYPE 默认 batch。group 使用同一份旧全局 moment 和当前题有效 full gradient 均值做偏差校正。验证题组、流式评分、全 batch 排序与预算，每次更新只推进一次全局历史。新增每题参考范数，组模式停用单参考余弦推断。
- 验证：本地 CPU JAX 0.8.1、Flax 0.12.6、Optax 0.2.8，TUNIX_SAGE_TEST_ISOLATED=1 JAX_PLATFORMS=cpu XLA_FLAGS=--xla_force_host_platform_device_count=4 python -m unittest discover -s tests/rl -p sage_trainer_test.py 通过 19 项。4×4 五步对照 beta=0/0.5、f2、padding、逐条分数、signed loss、Adam 和 EMA，含额外小型 GRPO/LoRA 首步测试。修正首次测试中直接写入 oracle 参数的问题。TUNIX_FLIP_TEST_ISOLATED=1 同模式 dtv_flip_trainer_test.py 31 项、python tests/my_example/inspect_sage_run_test.py 5 项、bash -n、模拟五 seed 队列与 git diff --check 通过。
- 待办：用户在 worker0 启动正式实验。尚未验证真实 Gemma TPU 编译、显存、训练收益或实际编辑率。未改 baseline 训练流程。

## 2026-12-28 — Gaussian 与 Toy GRPO 的 Method 复现入口

- 新增 controlled_verification 下的 run_method.sh、method_run.py、gain_tradeoff.py、geometry_audit.py、geometry_figures.py、matched_verification.py，更新 toy_grpo.py、README.md 和根目录 develop.md。按独立运行目录汇总 Gaussian 30 seeds 和 Toy GRPO p20/p50/p80 rank reversal，输出 2 张三联图和 6 张单图。训练和旧版诊断入口保持原逻辑。
- 本地验证：bash -n controlled_verification/run_method.sh，指定 CV_PYTHON 后执行 bash controlled_verification/run_method.sh。4 项单元测试、数值交叉检查和 8 张 PNG 的 ZIP、尺寸与 DPI 检查通过。20% Gaussian 的三组 gain 为 0.103398、0.168759、0.172212，p50 的三组 gain 为 0.587127、0.548080、0.594939 pp。
- 限制：仅 p50 绘制 GRPO 图，三档均保留原始数据。服务器尚未运行，缺少本地依赖时需要可用的 pip 和软件包源。不使用 TPU。

## 2026-12-29 — SAGE 对齐 GSM8K 论文 DTV 的 policy 评分与完整梯度编辑

- 核实 run_dbc_self_inf_policy.sh group、GRPOLearner、SelfInfTrainer。组内最终 reward 全等时 advantage 与 policy 分数为零，默认阈值保留四条和 KL。完整评分的单独 DTV Flip/Filter 入口维持原状。
- 修改 tunix/rl/sage_trainer.py、tunix/rl/rl_cluster.py，复用 GRPO 的 policy loss 注册接口。SAGE 默认 TUNIX_SAGE_SCORE_OBJECTIVE=policy，历史 EMA、当前均值和评分均排除 KL，Flip/Filter 仍编辑完整梯度。total 保留旧实验口径。修改 my_example/run_dtv_flip.sh 的 SAGE 分支、my_example/run_sage_mismatch20_queue.sh、my_example/rebuttal/inspect_sage_run.py、docs/sage.md，标记和检查评分口径。新增 tests/rl/sage_trainer_test.py、tests/my_example/inspect_sage_run_test.py 中的回归用例，更新 develop.md。
- 本地 /private/tmp/sage-group-1226/bin/python，JAX_PLATFORMS=cpu、XLA_FLAGS=--xla_force_host_platform_device_count=4，分别设置 TUNIX_SAGE_TEST_ISOLATED=1 和 TUNIX_FLIP_TEST_ISOLATED=1 后运行 python -m unittest discover -s tests/rl -p sage_trainer_test.py 与 dtv_flip_trainer_test.py，21 和 31 项均通过。python tests/my_example/inspect_sage_run_test.py 6 项通过。bash -n、py_compile、git diff --check 通过。覆盖同分组、非零 KL、已有历史、跳步、Group beta0 全负候选 Filter 对照 DTV、带符号完整梯度与 Adam 状态。
- 风险：仅本地隔离 CPU 小模型，未测完整 TPU/Gemma 或训练收益。policy 模式无编辑且全有效步沿用 GRPO 的 batch token 平均 KL 日志，有编辑步沿用逐条 KL 再平均。既有 SAGE 数据按 total 解读，复跑旧配置需要显式选择 total。

## 2026-12-29 — SAGE Policy-only 评分与完整 Flip 的单芯片并行启动

- 新增 my_example/run_sage_policy_parallel.sh，更新 docs/sage.md、develop.md。沿用 seed5、Mismatch-20%、固定 batch 0.2、frequency 2、mesh (1,1)。先同时跑 Batch/Group × β=0/0.5，四组成功后补 Batch/Group × β=0.2。支持 all、priority、extra 三个入口。独立芯片、端口和时间戳目录，检查决策配置、691 步和 1319 题评测。
- 验证：bash -n 检查启动器和后台脚本；python3 /private/tmp/verify_sage_policy_parallel_1229.py 用真实下游启动脚本和参数解析器、模拟训练及日志，验证三种模式和首轮失败停止逻辑通过。git diff --check 通过。只读核对 worker0 分支、同名文件与环境覆盖状态。
- 风险：未在节点启动训练。隔离 CPU 测试和启动器模拟不能确认 TPU 峰值显存或准确率。仅提交本次 SAGE 实现、测试、启动器和文档，保留其余本地改动。

## 2026-12-29 — 固定 DTV 论文图输出目录及清理重复副本

- 修改 controlled_verification/run_method.sh、method_run.py、README.md、.gitignore、develop.md，新增 controlled_verification/cleanup_runs.py。验证后发布 8 张 PNG 和 ZIP 至 logs/plots/，统计数据与日志归至 dtv_data/，复用 logs/.dtv-cache/。可选 --clean-old-runs 核对 f61077c 导出源码、成功标志、汇总和逐文件结果，跳过未确认的副本。
- 本地 bash -n、bash controlled_verification/run_method.sh、带 --clean-old-runs 的模拟目录测试通过。4 个单元测试和 8 张图片验证通过。已验证旧副本清理、保留修改过的源码和无关 PNG。未修改训练。
- 限制：服务器 SSH 受当前执行环境限制，尚未在服务器执行。原 controlled_verification/runs/ 历史实验不自动删除。

## 2026-12-29 — DTV 参考方向范围对照与 Vanilla 零基线

- 修改 controlled_verification/{gain_tradeoff.py,geometry_figures.py,run_method.sh,README.md}、.gitignore、develop.md，新增 controlled_verification/batch_rank.py。保留单组精确枚举，另加 4×4 的跨组与组内打分配对比较。绘图基线是相对 Vanilla 的收益差为 0。
- 验证：bash controlled_verification/run_method.sh --batch-study 通过，原 4 项测试、1–99% 单组线性检查、两套 ZIP 和 300 DPI 检查通过。另抽 10 万批独立验证 p50、反转率 20%，跨组 DTV 和 Loo 相对 Vanilla 为 +0.10463、+0.13064 pp，与分层估计一致。
- 这是共享策略的固定点模拟，新增批次对照使用 Monte Carlo，实际训练若只在组内打分不能用它代替组内结论。未改训练、未连接节点。

## 2026-12-29 — Controlled Verification 论文图排版

- 更新 controlled_verification/gain_tradeoff.py、batch_rank.py、geometry_figures.py 和 develop.md。三联图编号和标题统一放在横轴下，单图保留无编号标题。Geometry 和 Sweep 图例移至右下，缩短竖向参考线避免文字遮挡。
- 验证：运行 bash controlled_verification/run_method.sh --batch-study，检查 Gaussian、单组及 4×4 图，两个 ZIP 均含 8 张 300 DPI PNG，与独立文件相同。summary、batch_rank、single_rank_grid 三份 CSV 的校验值未变。
- 仅本地生成，尚未推送或更新服务器目录。为给右下角图例留空间，调整了 sweep 纵轴范围，未修改实验数据。

## 2027-01-02 — ICML Toy GRPO 独立子图

- 修改 controlled_verification/{README.md,batch_rank.py,gain_tradeoff.py,geometry_figures.py,run_method.sh}、.gitignore 和 develop.md。--grpo-only 在 logs/plots 仅导出三张独立 p50 PNG 及 DTV_GRPO_PNG.zip，按讨论简化六个坐标轴及参考梯度图例，标题、编号和增益单位留给 LaTeX。同步发布固定分母逐 rollout 效用统计到 dtv_data/grpo_utility.csv。
- 两个工作目录均运行 bash controlled_verification/run_method.sh --grpo-only，4 项单元测试通过。核验 ZIP 仅有 geometry、sweep、tradeoff 三张 1770 × 1560、300 DPI PNG，目检无标题、裁切和文字遮挡。shasum -c 核对 batch_rank.csv 与 grpo_utility.csv 均和改图前一致。bash -n 与 git diff --check 通过。
- 本地 CPU 模拟，未访问 TPU 或更改模型训练。增益仍为百分点，历史三联图文件若存在会保留，不打进本次 ZIP。

## 2027-01-02 — Toy GRPO 右上角局部放大及统一背景

- 变更 controlled_verification/{geometry_figures.py,gain_tradeoff.py,paper_style.py} 与 develop.md。4×4 Geometry 右上角绘制 Zoom 2.0× 正方形，复用三根更新向量，移动上方重叠计数，透明图例。三张图统一使用淡灰横网格，同时淡化成功率等高线和 20% 参考线。
- 验证 bash controlled_verification/run_method.sh --grpo-only 通过 4 项单测、3 张独立 PNG 与 ZIP 格式校验。shasum -c 确认 batch_rank.csv、grpo_utility.csv 与改图前完全一致。Matplotlib 实测两轴放大倍率均为 2.0，方框不遮挡 ×2，目视检查三张单图，git diff --check 通过。
- 范围限于本地 CPU 出图。局部图只包含 population gradient、Vanilla 和 DTV，位置适配当前 p50 示例。若更换样例需重查放大区域及标注。未改训练代码或访问 TPU。

## 2027-01-02 — 更正 Toy GRPO 放大框位置与 20% 参考线

- 修改 controlled_verification/geometry_figures.py、controlled_verification/gain_tradeoff.py 和 develop.md。将 Zoom 2.0× 移至左上角，恢复两处重合计数的右侧标注。Sweep 20% 参考线贯穿纵轴全高，两个收益值分列两侧，透明图例留出线的通道。
- bash controlled_verification/run_method.sh --grpo-only 通过 4 项测试与 3 张独立 PNG 校验。Matplotlib 核验左上角正方形两轴均为 2 倍，参考线与上下边界齐平且避开图例及数值。shasum -c 核对 batch_rank.csv、grpo_utility.csv 和 tradeoff PNG 完全一致。git diff --check 通过。
- 仅在本地 CPU 核验当前论文图。未更改训练或连接节点，服务器字体若不同，文字间距可能略有区别。

## 2027-01-02 — Gemma 起点的配对 GRPO 梯度验证

- 新增 controlled_verification/gemma_step0.py。修改 my_example/rebuttal/utility_runtime.py，仅在显式 initial_policy=True 且 checkpoint=None 时跳过恢复。同步更新 develop.md。正式训练、配置和启动脚本保持原样。
- 从 Gemma-3-1B-IT 和新初始化的 LoRA 出发。每题生成 4 条回答，Clean 和 20% rank reversal 复用相同回答。独立干净题只用于测量。分别记录每题与整批的 policy gradient cancellation、独立一阶效用、分母固定为 16 的差值、每题等量随机过滤的精确期望、实际反转题数和参数一致性。结果写入 logs/gemma_step0 下的新目录。
- 本地验证通过。用 NumPy 环境执行 python -B -m controlled_verification.gemma_step0 --mode plan，默认 32 道候选题和 64 道独立题，共 384 条回答。--heldout-prompts 4 按预期被拒绝。用 python -B 临时合成数据测试验证 AST、恢复入口保护、全保留、固定分母、随机对照与穷举一致、零梯度和完全抵消。模拟运行 smoke 和 score 验证只生成一次、无有效反转的告警、CSV 行数、JSON 序列化和禁止覆盖。git diff --check 检查本次代码。
- 未连接 TPU，未执行真实模型、训练或推送。待在单 worker 四芯片验证 --mode smoke，再用 --mode score 试跑。起点仅代表新初始化策略。独立目标是固定回答的干净 policy surrogate，投影为一阶代理，不能据此报告 AdamW 实际单步收益或最终准确率。区间以当前起点和独立梯度为条件，稀少的过滤或反转可能需要更大的样本。

## 2027-01-02 — Gemma 起点单 worker 四个独立 chip

- 修改 controlled_verification/gemma_step0.py、my_example/rebuttal/utility_runtime.py 和 develop.md。起点验证按 chip 启动独立进程，隔离设备、端口和输出。每个进程加载一次模型，采用 (1, 1) mesh，原 checkpoint 验证仍要求四个本地设备。未改动训练入口。
- 默认 score 每个 chip 处理 25 个配对 batch。全局不重复取 400 道候选题，每批 4 题 × 4 个回答。使用 100 个按全局 batch 编号派生的 rollout seed。两种奖励条件与各方法共用回答。每个进程重复计算相同的 64 题独立参考，汇总前检查数据划分、LoRA、独立梯度摘要、参数不变性和批次覆盖。全量统计包含未过滤的平局，按 batch 做配对 bootstrap。
- 验证通过。python -B -m controlled_verification.gemma_step0 --mode plan 确认默认 100 批。临时 NumPy 模拟脚本 dtv_step0_parallel_501.py 用真实 spawn 进程和模拟模型执行 smoke、score，核对四个独立端口、4 和 100 个唯一批次、CSV 行数、配对、覆盖保护和独立梯度不一致时拒绝汇总。另检查 40 批分配与非法参数拒绝。git diff --check 通过。
- 尚未提交、推送或连接 TPU。单芯片 HBM、libtpu 并发、实际采样和跨进程梯度一致性待四进程 smoke 验证。结果仅是一组固定起点和固定独立参考下的配对一阶投影，不能解释为独立训练种子或实际参数更新收益。

## 2027-01-02 — 发布 Group GRPO 论文三张独立图

- 发布 controlled_verification/run_method.sh 的 --paper-group 入口，以及同目录的 group_paper.py、group_rank.py、group_quadrants.py、group_seed_gallery.py、geometry_figures.py、gain_tradeoff.py、test_group_rank.py、README.md、GRPO_GROUP_GUIDE.md。同步更新 .gitignore 和 develop.md。保留 --grpo-only 原入口，未改动 Gemma 或训练代码。
- 本地 CPU 执行 bash controlled_verification/run_method.sh --paper-group，8 项测试通过，完成 1000 个种子、每种子 2048 批的计算。核验 63 行汇总、ZIP 和 3 张 1770 × 1560、300 dpi PNG。基于远端最新提交的临时副本通过 bash -n 和 8 项测试，用相同 NPZ 重绘后与三张原图逐字节一致。
- 未连接 TPU。服务器字体可能影响排版。Seed 647 仅用于几何示意，另外两图使用全部 1000 个种子。
