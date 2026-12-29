"""Read existing SAGE artifacts without loading a model or starting training."""

from __future__ import annotations

import argparse
import csv
from fractions import Fraction
import json
import math
from pathlib import Path
import re
import statistics


def summarize_decisions(records):
    issues = []
    edited = seen = 0
    rows = []
    configurations = set()
    for position, row in enumerate(records, 1):
        def check(condition, message):
            if not condition:
                issues.append(f"record {position}: {message}")

        check(row.get('method') == 'sage', 'method must be sage')
        step = row.get('sage_ema_step')
        check(step == position, f'EMA step {step}, expected {position}')
        frequency = row['frequency']
        enabled = (position - 1) % frequency == 0
        check(bool(row['sage_enabled']) == enabled, 'frequency phase mismatch')
        ema_type = row.get('ema_type', 'batch')
        check(ema_type in ('batch', 'group'), 'invalid EMA type')
        objective = row.get('score_objective', 'total')
        check(objective in ('policy', 'total'), 'invalid score objective')
        check(row.get('edit_application', 'full') == 'full', 'invalid edit application')
        configurations.add((ema_type, objective, row.get('num_generations')) + tuple(row.get(key) for key in (
            'ema_beta', 'edit', 'frequency', 'budget', 'quota_policy', 'configured_fraction')))
        valid, weights = row['valid'], row['weights']
        check(len(weights) == len(valid), 'weights/valid shape mismatch')
        population = sum(valid)
        seen += population
        selected = row['selected_indices']
        count = len(selected)
        edited += count
        check(row['sage_count'] == count, 'edit count mismatch')
        check(len(set(selected)) == count, 'duplicate selected index')
        expected_weights = [1.0 if v else 0.0 for v in valid]
        for i in selected:
            check(0 <= i < len(valid) and valid[i], 'selected padding or invalid index')
            if 0 <= i < len(valid):
                expected_weights[i] = 0.0 if row['edit'] == 'filter' else -1.0
        check(weights == expected_weights, 'weight/sign mismatch')
        quota = row['sage_quota']
        if row['budget'] == 'all-negative':
            check(quota == (population if enabled else 0), 'all-negative quota mismatch')
        elif row['quota_policy'] == 'batch_nearest_even':
            ratio = Fraction(str(row['configured_fraction']))
            expected = 2 * min((population * ratio.numerator + ratio.denominator)
                               // (2 * ratio.denominator), population // 2)
            check(quota == (expected if enabled else 0), 'nearest-even quota mismatch')
        check(count <= quota, 'edits exceed quota')
        check(math.isclose(row['sage_cumulative_fraction'], edited / max(seen, 1),
                           rel_tol=2e-6, abs_tol=1e-7), 'cumulative edit fraction mismatch')
        scores = row['scores']
        cosine = None
        if enabled and scores is not None:
            check(len(scores) == len(valid), 'scores/valid shape mismatch')
            candidates = [i for i, (v, s) in enumerate(zip(valid, scores))
                          if v and s is not None and math.isfinite(s) and s < 0]
            expected_selected = sorted(candidates, key=lambda i: (scores[i], i))[:quota]
            check(set(selected) == set(expected_selected), 'finite-negative ranking mismatch')
            norms = (row.get('sage_raw_mean_norm'), row.get('sage_reference_norm'))
            if (ema_type == "batch" and population and all(x is not None and math.isfinite(x) and x > 0 for x in norms)
                    and all(s is not None and math.isfinite(s) for v, s in zip(valid, scores) if v)):
                cosine = sum(s for v, s in zip(valid, scores) if v) / (population * norms[0] * norms[1])
        else:
            check(not selected, 'inactive step edited samples')
        rows.append(dict(step=step, edits=count, population=population,
                         raw_mean_norm=row.get('sage_raw_mean_norm'),
                         reference_norm=row.get('sage_reference_norm'),
                         raw_mean_reference_cosine=cosine,
                         nonfinite_scores=row.get('sage_nonfinite_scores', 0)))
    if len(configurations) > 1:
        issues.append('method/configuration changed within decisions file')

    def largest(key):
        values = [r for r in rows if r[key] is not None and math.isfinite(r[key])]
        return sorted(values, key=lambda r: r[key], reverse=True)[:5]

    windows = []
    for start, stop in ((1, 32), (33, 96), (97, 160), (161, 224), (225, 288), (289, 691)):
        window = rows[start-1:stop]
        if window:
            n = sum(r['population'] for r in window)
            cosines = [r['raw_mean_reference_cosine'] for r in window
                       if r['raw_mean_reference_cosine'] is not None]
            windows.append(dict(first=start, last=start+len(window)-1,
                                edit_fraction=sum(r['edits'] for r in window) / max(n, 1),
                                mean_raw_reference_cosine=statistics.mean(cosines) if cosines else None))
    return dict(observed_updates=len(records), valid_completions=seen, edited=edited,
                configuration={'score_objective': records[0].get('score_objective', 'total'),
                               'edit_application': records[0].get('edit_application', 'full'),
                               'ema_type': records[0].get('ema_type', 'batch'), **{k: records[0].get(k) for k in (
                    'ema_beta', 'edit', 'frequency', 'budget', 'quota_policy', 'configured_fraction')}}
                if records else {},
                actual_edit_fraction=edited/max(seen, 1),
                invariant_violation_count=len(issues), first_violations=issues[:20],
                raw_mean_norm_peaks=largest('raw_mean_norm'),
                reference_norm_peaks=largest('reference_norm'), windows=windows,
                most_opposed_batches=sorted(
                    (r for r in rows if r['raw_mean_reference_cosine'] is not None),
                    key=lambda r: r['raw_mean_reference_cosine'])[:5],
                nonfinite_score_count=sum(r['nonfinite_scores'] for r in rows))


def read_tensorboard(path):
    try:
        from tensorboard.backend.event_processing.event_accumulator import EventAccumulator
        from tensorboard.util import tensor_util
    except ImportError:
        return dict(status='tensorboard package unavailable')
    if not path.is_dir():
        return dict(status='tensorboard directory missing')
    try:
        events = EventAccumulator(str(path), size_guidance={'scalars': 0, 'tensors': 0})
        events.Reload()
        result = {}
        tags = events.Tags()
        for tag in ('actor/train/loss', 'actor/train/kl', 'actor/train/sage_raw_loss',
                    'global/train/rewards/sum', 'global/train/completions/mean_length',
                    'global/eval/rewards/sum'):
            if tag in tags.get('scalars', []):
                points = [(p.step, float(p.value)) for p in events.Scalars(tag)]
            elif tag in tags.get('tensors', []):
                points = [(p.step, float(tensor_util.make_ndarray(p.tensor_proto).item()))
                          for p in events.Tensors(tag)]
            else:
                continue
            clean = [[s, v if math.isfinite(v) else None] for s, v in points]
            result[tag] = dict(first=clean[:8], last=clean[-5:],
                               highest=sorted((p for p in clean if p[1] is not None),
                                              key=lambda p: p[1], reverse=True)[:5],
                               nonfinite_steps=[s for s, v in clean if v is None],
                               around_127=[p for p in clean if 120 <= p[0] <= 135])
        return result
    except Exception as exc:
        return dict(status=f'TensorBoard read failed: {exc}')


def inspect(run):
    log_path = run / 'nohup.log'
    log = log_path.read_text(errors='replace') if log_path.exists() else ''
    log = log.replace('\r', '\n')
    metadata_lines = [line for line in log.splitlines() if re.search(
        r'^(host=|Python:|依赖:|code=|(?:jax|jaxlib|libtpu|flax|optax|qwix|grain)[= ]|'
        r'Config summary:|Reward rank reversal enabled:|'
        r'Model successfully downloaded to:|Using mesh counts:|pre-train:|post-train:)', line)]
    report = dict(run=str(run.resolve()), metadata=metadata_lines,
                  training_complete='Training complete.' in log,
                  tensorboard=read_tensorboard(run / 'tensorboard'), decisions={})
    for name in ('git_commit', 'exit_code'):
        if (run / name).exists():
            report[name] = (run / name).read_text().strip()
    for path in sorted((run / 'results').glob('*__decisions.jsonl')):
        records = []
        for number, line in enumerate(path.read_text().splitlines(), 1):
            try:
                records.append(json.loads(line))
            except json.JSONDecodeError as exc:
                raise ValueError(f'{path}, line {number}: {exc}') from exc
        report['decisions'][path.name] = summarize_decisions(records)
    report['validation_reward'] = {}
    for path in sorted((run / 'results').glob('*__global_eval_rewards_sum.csv')):
        with path.open(newline='') as stream:
            points = [[int(r['step']), float(r['value'])] for r in csv.DictReader(stream)]
        report['validation_reward'][path.name] = points
    report['eval_accuracy'] = {p.name: json.loads(p.read_text())
                               for p in (run / 'results').glob('*__eval_accuracy__meta.json')}
    return report


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--run', action='append', type=Path, required=True)
    parser.add_argument('--output', type=Path)
    args = parser.parse_args()
    reports = []
    for run in args.run:
        if not run.is_dir():
            parser.error(f'run directory does not exist: {run}')
        reports.append(inspect(run))
    output = json.dumps(reports, ensure_ascii=False, indent=2, allow_nan=False)
    if args.output:
        args.output.write_text(output + '\n')
    else:
        print(output)


if __name__ == '__main__':
    main()
