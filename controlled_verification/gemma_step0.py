"""Paired Gemma-3-1B-IT/GSM8K gradient audit before the first optimizer step.

Run from the repository root with python -m controlled_verification.gemma_step0
--mode plan|smoke|score. Only smoke/score load the model (one four-chip TPU
worker, one independent process per selected chip). All projections are
loss-gradient dot products. No optimizer step is taken.
"""

from __future__ import annotations

import argparse
from datetime import datetime, timezone
import hashlib
import multiprocessing
import json
import os
from pathlib import Path
import sys
import traceback

import numpy as np

from my_example.rebuttal import audit_grpo_utility as audit
from my_example.rebuttal import utility_math as metrics
from my_example.rebuttal.utility_runtime import UtilityRuntime


def parse_args(argv=None):
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--mode", choices=("plan", "smoke", "score"), default="plan")
    p.add_argument("--seed", type=int, default=0)
    p.add_argument("--noise-seed", type=int)
    p.add_argument("--chips", default="0,1,2,3", help="Distinct local chip IDs, e.g. 0 or 0,1,2,3")
    p.add_argument("--port-base", type=int, default=18600)
    size = p.add_mutually_exclusive_group()
    size.add_argument("--candidate-prompts", type=int, help="Total unique prompts across all chips")
    size.add_argument("--batches-per-chip", type=int, help="Default: 1 for smoke and 25 for score/plan")
    p.add_argument("--heldout-prompts", type=int)
    p.add_argument("--completion-length", type=int, default=768)
    p.add_argument("--backbone-path", help="Local Gemma backbone directory (default: training downloader)")
    p.add_argument("--tokenizer-path", default="gs://gemma-data/tokenizers/tokenizer_gemma3.model")
    p.add_argument("--train-data-dir", default="./data/train")
    p.add_argument("--output-dir", help="New directory only. Defaults to logs/gemma_step0/<run>")
    p.set_defaults(model_id="google/gemma-3-1b-it", lora_rank=64, lora_alpha=64.,
                   prompt_length=256, temperature=1., top_p=.95, top_k=64,
                   beta=.08, epsilon=.2, scope="group", mask_application="full",
                   loo_min_keep_fraction=.25, zero_epsilon=1e-12, min_headroom_fraction=.05,
                   reward_mode="accuracy", heldout_reward_mode="same", candidate_noise=0.,
                   pool_prompts=3072, train_fraction=.9, partition_file=None)
    args = p.parse_args(argv)
    args.sample_seed = args.rollout_seed = args.seed
    args.dataset_shuffle_seed = 42 + args.seed
    if args.noise_seed is None:
        args.noise_seed = args.seed
    if min(args.seed, args.noise_seed) < 0 or args.completion_length < 1:
        p.error("seeds must be nonnegative and completion length must be positive")
    smoke = args.mode == "smoke"
    chips = args.chips.split(",")
    if not set(chips) <= set("0123") or len(set(chips)) != len(chips):
        p.error("--chips must list distinct integers from 0 through 3")
    args.chips = [int(c) for c in chips]
    if not 1024 <= args.port_base <= 65535 - max(args.chips):
        p.error("invalid TPU port range")
    if args.candidate_prompts is None:
        if args.batches_per_chip is None:
            args.batches_per_chip = 1 if smoke else 25
        args.candidate_prompts = 4 * len(chips) * args.batches_per_chip
    elif args.candidate_prompts % (4 * len(chips)):
        p.error("--candidate-prompts must give each chip an equal number of whole batches")
    else:
        args.batches_per_chip = args.candidate_prompts // (4 * len(chips))
    if args.heldout_prompts is None:
        args.heldout_prompts = 8 if smoke else 64
    split = int((args.pool_prompts // 4) * args.train_fraction) * 4
    for name, count, low, high in (("candidate", args.candidate_prompts, 4, split),
                                   ("heldout", args.heldout_prompts, 8, args.pool_prompts - split)):
        if count % 4 or not low <= count <= high:
            p.error(f"{name} prompts must be a multiple of 4 in [{low}, {high}]")
    return args


def mismatch20(host, seed):
    """Keep tokens/logps fixed. Recompute advantages once, before any mask."""
    from my_example.reward_rank_noise import RewardRankNoiseConfig, apply_reward_rank_noise
    from tunix.rl.grpo.grpo_learner import compute_advantages

    noise = apply_reward_rank_noise(host["clean_rewards"], host["prompt_strings"], 4,
                                    RewardRankNoiseConfig(.2, seed))
    return dict(host, observed_rewards=noise.corrupted_rewards,
                advantages=np.asarray(compute_advantages(noise.corrupted_rewards, 4), dtype=np.float32),
                noise_selected=noise.selected_groups, noise_effective=noise.effective_groups)


def cancellation(gram, mask):
    """1 - norm(sum g_i) / sum norm(g_i) for active policy gradients."""
    denominator = np.sqrt(np.maximum(0., np.diag(gram)[mask])).sum()
    if not denominator:
        return None
    ratio = np.sqrt(max(0., gram[np.ix_(mask, mask)].sum())) / denominator
    return float(1. - np.clip(ratio, 0., 1.))


def group_cancellation(refs, gram, masks):
    """Record within-prompt cancellation separately from the 16-unit update."""
    gram = np.asarray(gram, dtype=np.float64)
    for j, row in enumerate(refs):
        block = slice(j * 4, (j + 1) * 4)
        for name in ("vanilla", "dtv", "loo"):
            row[f"{name}_cancellation"] = cancellation(gram[block, block], masks[name][block])
        for name in ("dtv", "loo"):
            before, after = row["vanilla_cancellation"], row[f"{name}_cancellation"]
            row[f"{name}_reduction"] = before - after if None not in (before, after) else None


def direction_rows(stats, masks, batch_id):
    """Linear projections let us compute the exact matched-random expectation."""
    u = np.asarray(stats["utility_full"], dtype=np.float64)
    gram = np.asarray(stats["gram"], dtype=np.float64)
    baseline = u.mean()
    base_cancel = cancellation(gram, masks["vanilla"])
    rows = []
    for name in ("vanilla", "dtv", "loo"):
        keep = masks[name]
        counts = keep.reshape(4, 4).sum(axis=1)
        if np.any(counts == 0):
            raise ValueError(f"empty group in {name} mask, check production scoring")
        total = u[keep].sum()
        projection = total / keep.sum()
        # Each response in group j has inclusion probability k_j / 4.
        random = (u * np.repeat(counts / 4., 4)).sum() / keep.sum()
        cancel = cancellation(gram, keep)
        rows.append(dict(batch_id=batch_id, method=name, kept=int(keep.sum()),
                         projection=float(projection), delta_vs_vanilla=float(projection - baseline),
                         fixed_B_delta=float(total / len(u) - baseline),
                         matched_random_projection=float(random),
                         delta_vs_matched_random=float(projection - random),
                         policy_cancellation=cancel,
                         cancellation_reduction=(base_cancel - cancel if base_cancel is not None
                                                 and cancel is not None else None)))
    return rows


def summarize_directions(rows, epsilon):
    summary = {}
    for name in ("vanilla", "dtv", "loo"):
        part = [row for row in rows if row["method"] == name]
        deltas = np.array([r["delta_vs_vanilla"] for r in part])
        result = dict(batches=len(part), batches_with_filtering=sum(r["kept"] < 16 for r in part),
                      wins=int((deltas > epsilon).sum()),
                      ties=int((abs(deltas) <= epsilon).sum()), losses=int((deltas < -epsilon).sum()))
        for key in ("kept", "projection", "delta_vs_vanilla", "fixed_B_delta",
                    "matched_random_projection", "delta_vs_matched_random",
                    "policy_cancellation", "cancellation_reduction"):
            valid = [r for r in part if r[key] is not None]
            values = [r[key] for r in valid]
            result[key] = metrics.fraction(values)
            if key in ("delta_vs_vanilla", "fixed_B_delta", "delta_vs_matched_random",
                       "cancellation_reduction"):
                result[key + "_batches"] = len(valid)
                result[key + "_ci95"] = metrics.cluster_interval(
                    values, [r["batch_id"] for r in valid], repeats=1000)
        summary[name] = result
    return summary


def score_batch(runtime, host, h, report, args, batch_id, condition, records):
    pg = runtime.gradients(host)
    full = runtime.gradients(host, full=True)
    stats = runtime.batch_statistics(pg, full, h)
    del pg, full
    runtime.snapshot_memory(f"{condition}_statistics_{batch_id}")
    masks = metrics.selection_masks(stats["score_dtv"], stats["score_loo"],
                                    scope=args.scope, min_keep_fraction=args.loo_min_keep_fraction)
    tables = {
        "references": audit.report_reference(stats, report["l2_norm"], args, batch_id, host, report),
        "units": audit.build_unit_rows(host, stats, masks, batch_id, report["split_half"]["available"]),
        "directions": direction_rows(stats, masks, batch_id),
    }
    group_cancellation(tables["references"], stats["gram"], masks)
    for table, rows in tables.items():
        for row in rows:
            row.update(chip=args.chip, rollout_seed=int(host["rollout_seed"]))
        records.setdefault(table, []).extend(rows)


def summarize(records, args):
    refs = records["references"]
    groups = {}
    for name in ("dtv", "loo"):
        deltas = [r[f"{name}_reduction"] for r in refs if r[f"{name}_reduction"] is not None]
        groups[name] = dict(defined_pairs=len(deltas), mean_reduction=metrics.fraction(deltas))
    return dict(selected_groups=sum(r["noise_selected"] for r in refs),
                effective_groups=sum(r["noise_effective"] for r in refs),
                within_group_policy_cancellation=groups,
                references=metrics.reference_summary(refs, epsilon=args.zero_epsilon),
                trajectories=metrics.unit_summary(records["units"], epsilon=args.zero_epsilon),
                directions=summarize_directions(records["directions"], args.zero_epsilon))


def save(output, report):
    temp = output / "summary.tmp"
    temp.write_text(json.dumps(report, indent=2, allow_nan=False) + "\n", encoding="utf-8")
    temp.replace(output / "summary.json")


def gradient_digest(runtime, tree):
    """Only transfer one reference leaf at a time, never the per-rollout gradients."""
    digest = hashlib.sha256()
    for leaf in runtime.jax.tree.leaves(tree):
        x = np.asarray(runtime.jax.device_get(leaf))
        digest.update(str((x.shape, x.dtype)).encode())
        digest.update(x.tobytes())
    return digest.hexdigest()


def run_chip(args, output, report):
    from my_example.rebuttal.grpo_filter_audit import clean_correctness

    candidates, heldout, report["partition"] = audit.select_examples(args)
    runtime = UtilityRuntime(args, None, output, initial_policy=True, single_chip=True)
    report.update(topology=runtime.topology, backbone=runtime.model_path, lora=runtime.initial_summary)
    save(output, report)
    held = [runtime.prepare(heldout[i:i+4], role="heldout", batch_id=i // 4)
            for i in range(0, len(heldout), 4)]
    h, target = runtime.heldout_gradient(held)
    del held
    report["heldout"] = target
    report["heldout_sha256"] = gradient_digest(runtime, h)
    if not target["informative"]:
        raise ValueError("zero heldout gradient: no utility signal, increase --heldout-prompts")
    if not target["split_half"]["positive_alignment"]:
        report["warnings"].append("Heldout halves lack positive alignment. Check a larger heldout set.")
    print("Heldout split-half cosine", target["split_half"].get("cosine"), flush=True)
    save(output, report)
    records = {"clean": {}, "mismatch20": {}}
    for step, batch_id in enumerate(args.batch_ids, 1):
        i = 4 * batch_id
        host = runtime.prepare(candidates[i:i+4], role="candidate", batch_id=batch_id)
        # Diagnostic only. Gold numbers may include thousands separators.
        host["correct"] = np.asarray(clean_correctness(host["text"], host["answers"]))
        for condition, data in (("clean", host), ("mismatch20", mismatch20(host, args.noise_seed))):
            score_batch(runtime, data, h, target, args, batch_id, condition, records[condition])
        print(f"Paired batch {step}/{len(args.batch_ids)} id={batch_id} seed={int(host['rollout_seed'])}",
              flush=True)
    report["parameter_check"] = runtime.assert_original_parameters("completed_step0")
    # The parent combines raw observations, never per-chip means or intervals.
    (output / "records.json").write_text(json.dumps(records, allow_nan=False), encoding="utf-8")


def assignments(args):
    # Global batch IDs also determine the PRNG stream in UtilityRuntime.prepare.
    # Increasing the requested count preserves every existing candidate batch.
    return {chip: list(range(index, args.candidate_prompts // 4, len(args.chips)))
            for index, chip in enumerate(args.chips)}


def chip_env(chip, args):
    port = str(args.port_base + chip)
    return dict(JAX_PLATFORMS="tpu", TPU_PROCESS_BOUNDS="1,1,1", TPU_CHIPS_PER_PROCESS_BOUNDS="1,1,1",
                TPU_VISIBLE_CHIPS=str(chip), TPU_PROCESS_PORT=port, TPU_PROCESS_ADDRESSES="localhost:" + port,
                CLOUD_TPU_TASK_ID="0", WANDB_DISABLED="true", WANDB_MODE="disabled",
                TUNIX_EXPERIMENT_SEED=str(args.seed), TUNIX_REWARD_MODE=args.reward_mode)


def worker(args, chip, batch_ids, output):
    # Spawn starts a fresh interpreter. Bind libtpu before loading any JAX code.
    os.environ.pop("JAX_PLATFORM_NAME", None)
    os.environ.update(chip_env(chip, args))
    args.chip, args.batch_ids = chip, batch_ids
    with (output / "run.log").open("x", buffering=1) as log:
        os.dup2(log.fileno(), 1)
        os.dup2(log.fileno(), 2)
        report = dict(status="running", chip=chip, batch_ids=batch_ids, warnings=[])
        try:
            if "jax" in sys.modules:
                raise RuntimeError("JAX imported before TPU chip assignment")
            (output / "fixed_rollouts").mkdir()
            run_chip(args, output, report)
            report["status"] = "complete"
            save(output, report)
        except Exception as exc:
            traceback.print_exc()
            report.update(status="failed", error=str(exc))
            save(output, report)
            raise


def merge(args, output, report):
    records = {"clean": {}, "mismatch20": {}}
    seeds = {}
    for chip, batch_ids in assignments(args).items():
        folder = output / f"chip{chip}"
        info = json.loads((folder / "summary.json").read_text())
        if (info["status"] != "complete" or info["chip"] != chip or info["batch_ids"] != batch_ids
                or not info["parameter_check"]["bitwise_equal"]):
            raise ValueError(f"incomplete or inconsistent run on chip {chip}")
        for key in ("partition", "backbone", "lora", "heldout_sha256", "heldout"):
            if report.setdefault(key, info[key]) != info[key]:
                raise ValueError(f"{key} differs on chip {chip}, refusing to pool")
        for warning in info["warnings"]:
            if warning not in report["warnings"]:
                report["warnings"].append(warning)
        shard = json.loads((folder / "records.json").read_text())
        for condition in records:
            for table, width in (("directions", 3), ("references", 4), ("units", 16)):
                rows = shard[condition][table]
                if [r["batch_id"] for r in rows] != [i for i in batch_ids for _ in range(width)]:
                    raise ValueError(f"missing or duplicate batches in {folder}/{condition}/{table}")
                for row in rows:
                    seed = seeds.setdefault(row["batch_id"], row["rollout_seed"])
                    if row["chip"] != chip or seed != row["rollout_seed"]:
                        raise ValueError("inconsistent chip or rollout seed for paired observations")
                records[condition].setdefault(table, []).extend(rows)
    if len(set(seeds.values())) != args.candidate_prompts // 4:
        raise ValueError("duplicate candidate rollout seed")
    for condition, tables in records.items():
        for table, rows in tables.items():
            rows.sort(key=lambda row: row["batch_id"])
            audit.append_csv(output / f"{table}.csv", [dict(condition=condition, **r) for r in rows])
    report["distinct_candidate_seeds"] = len(seeds)
    report["conditions"] = {name: summarize(rows, args) for name, rows in records.items()}
    if not report["conditions"]["mismatch20"]["effective_groups"]:
        report["warnings"].append("No effective reversal. These pairs cannot identify a noise effect.")
    for name, result in report["conditions"].items():
        print(name, "effective groups", result["effective_groups"], flush=True)
        for method in ("dtv", "loo"):
            data = result["directions"][method]
            print(method, "filtered batches", data["batches_with_filtering"], "/", data["batches"],
                  "wins/ties/losses", (data["wins"], data["ties"], data["losses"]),
                  "projection delta", data["delta_vs_vanilla"], "95% CI",
                  data["delta_vs_vanilla_ci95"], "vs matched random", data["delta_vs_matched_random"])
    for warning in report["warnings"]:
        print("WARNING", warning, flush=True)


def launch(args, output, report):
    processes = {}
    context = multiprocessing.get_context("spawn")
    try:
        for chip, batch_ids in assignments(args).items():
            folder = output / f"chip{chip}"
            folder.mkdir()
            proc = context.Process(target=worker, args=(args, chip, batch_ids, folder))
            proc.start()
            processes[chip] = proc
            print(f"chip {chip} pid={proc.pid} batches={len(batch_ids)} log={folder}/run.log", flush=True)
        for proc in processes.values():
            proc.join()
    finally:
        for proc in processes.values():
            if proc.is_alive():
                proc.terminate()
                proc.join()
    report["exit_codes"] = {str(chip): p.exitcode for chip, p in processes.items()}
    if any(report["exit_codes"].values()):
        raise RuntimeError(f"Chip failures {report['exit_codes']}. See chip*/run.log. No partial pooling.")
    merge(args, output, report)


def main(argv=None):
    args = parse_args(argv)
    report = dict(step=0, args=vars(args), status=args.mode, rank_reversal={"clean": 0., "mismatch20": .2},
                  paired_batches=args.candidate_prompts // 4, assignments=assignments(args),
                  candidate_rollouts=4 * args.candidate_prompts,
                  shared_heldout_rollouts=4 * args.heldout_prompts,
                  generated_rollouts=4 * (args.candidate_prompts + len(args.chips) * args.heldout_prompts),
                  fixed_B_delta="Retained sum divided by 16 minus Vanilla projection.",
                  cancellation="1 - norm(sum policy gradients) / sum norms. Undefined for zero mass. "
                               "Directions use all 16 units before filtering. References use groups of 4.",
                  projection="dot(clean heldout policy loss gradient, retained mean full loss gradient). "
                             "Positive predicts local loss decrease per unit SGD step. No actual update.",
                  uncertainty="Conditional on one initialized policy and heldout gradient. "
                              "Directions resample candidate batches. References resample prompts.",
                  warnings=["Pipeline check only."] if args.mode == "smoke" else [])
    if args.mode == "plan":
        print(json.dumps(report, indent=2))
        return
    os.umask(0o077)
    stamp = datetime.now(timezone.utc).strftime("%Y%m%dT%H%M%S%fZ")
    output = Path(args.output_dir or f"logs/gemma_step0/{args.mode}_seed{args.seed}_{stamp}").resolve()
    output.mkdir(parents=True, exist_ok=False)
    print("Output", output, flush=True)
    report["status"] = "running"
    save(output, report)
    try:
        launch(args, output, report)
        report["status"] = "complete"
        save(output, report)
    except Exception as exc:
        report.update(status="failed", error=str(exc))
        save(output, report)
        raise
    print("Results", output / "summary.json")


if __name__ == "__main__":
    main()
