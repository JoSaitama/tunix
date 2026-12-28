"""Exact one-group GRPO policy-gradient experiment with no KL or clipping.

All actions are sampled independently from the same 4-action softmax. The
first two are correct. True rewards are used only to construct the environment
and evaluate updates. Selection sees advantages from observed rewards.
"""
import argparse
import csv
from itertools import product

import numpy as np

if __package__:
    from . import paper_style as style
else:
    import paper_style as style

OUT = style.OUT / "toy_grpo"
ACTIONS = np.array(list(product(range(4), repeat=4)))
BITS = np.array(list(product((0, 1), repeat=4)))
ETA = .1
MODES = ("flip", "rank")


def reverse_ranks(rewards):
    """Same stable tie rule as my_example.reward_rank_noise.reverse_reward_ranks."""
    order = np.argsort(rewards, axis=1, kind="stable")
    out = rewards.copy()
    np.put_along_axis(out, order, np.take_along_axis(rewards, order[:, ::-1], 1), 1)
    return out


def enumerate_groups(pi, mode, rates):
    clean = (ACTIONS < 2).astype(int)
    base = pi[ACTIONS].prod(axis=1)
    if mode == "flip":
        k = BITS.sum(1)
        prob = rates[:, None]**k * (1-rates[:, None])**(4-k)
        rewards = clean[:, None, :] ^ BITS
    elif mode == "rank":
        prob = np.column_stack([1-rates, rates])
        rewards = np.stack([clean, reverse_ranks(clean)], axis=1)
    else:
        raise ValueError(mode)
    actions = np.repeat(ACTIONS, prob.shape[1], axis=0)
    mass = (base[None, :, None]*prob[:, None, :]).reshape(len(rates), -1)
    np.testing.assert_allclose(mass.sum(1), 1, atol=1e-12, rtol=0)
    return actions, rewards.reshape(-1, 4), mass


def policy_gradients(actions, rewards, numerators):
    # pi is rational with denominator 200. For binary rewards the same
    # positive scale multiplies all gradients in a group. Score their integer
    # numerators to handle exact zero and equal-score ties deterministically.
    centered = 4*rewards-rewards.sum(1, keepdims=True)
    raw = centered[:, :, None]*(200*np.eye(4, dtype=int)[actions]-numerators)
    scale = 800*(rewards.std(axis=1, ddof=1)+1e-4)
    return raw / scale[:, None, None], raw


def selectors(raw):
    total = raw.sum(1, keepdims=True)
    score = (raw*total).sum(-1)
    cross = score-(raw*raw).sum(-1)
    keep = score >= 0
    loo = cross >= 0
    assert not np.any(loo & ~keep)
    # Original group cap of 25%, with stable top score to break ties.
    capped = ~loo.any(1)
    loo[capped, cross[capped].argmax(1)] = True
    return keep, loo, capped


def matched_subsets(keep):
    """All subsets with DTV's kept count, with equal conditional mass."""
    same_size = keep.sum(1)[:, None] == BITS.sum(1)
    rows, subsets = np.nonzero(same_size)
    return rows, BITS[subsets].astype(bool), 1/same_size.sum(1)[rows]


def success(pi, step):
    post = pi*np.exp(step)
    return post[:, :2].sum(1)/post.sum(1)


def norm(x):
    return np.linalg.norm(x, axis=-1)


def evaluate(pi, gradients, selection, weights, vanilla, true_grad):
    kept = selection.sum(1)
    masked = gradients*selection[:, :, None]
    total = masked.sum(1)
    update = total / kept[:, None]
    size = norm(update)
    active = size > 1e-12
    denom = norm(masked).sum(1)
    # A fully cancelled nonzero group has cancellation 1. All-zero inputs
    # have undefined cancellation, and do not enter the conditional mean.
    cancel = 1-np.divide(norm(total), denom, out=np.zeros_like(denom), where=denom>0)
    cosine = (update @ true_grad)/(np.maximum(size, 1e-12)*norm(true_grad))
    expectation = weights @ update
    variance = weights @ (size**2) - norm(expectation)**2
    bias2 = norm(expectation-true_grad)**2
    mse = weights @ (norm(update-true_grad)**2)
    np.testing.assert_allclose(mse, variance+bias2, atol=1e-12, rtol=0)
    return {
        "cosine": (weights @ (cosine*active))/(weights @ active),
        "cancellation": (weights @ (cancel*(denom>0)))/(weights @ (denom>0)),
        "gain": 100*(weights @ (success(pi, ETA*update)-pi[:2].sum())),
        "bias2": bias2, "variance": variance, "mse": mse,
        "selection_bias": norm(expectation-vanilla),
        "projection": expectation @ true_grad,
        "drop": weights @ (1-kept/4),
        "zero": weights @ (~active),
    }


def experiment(percent, mode, rates=style.RATES):
    if not 0 < percent < 100:
        raise ValueError("success probability must be strictly between 0 and 100%")
    numerators = np.array([percent]*2 + [100-percent]*2)
    pi = numerators/200
    true_grad = pi*(np.array([1, 1, 0, 0])-percent/100)
    actions, rewards, mass = enumerate_groups(pi, mode, rates)
    gradients, raw = policy_gradients(actions, rewards, numerators)
    keep, loo, capped = selectors(raw)
    vanilla = mass @ gradients.mean(1)
    results = {}
    for label, mask in [("Vanilla", np.ones_like(keep)), ("DTV", keep), ("DTV-Loo", loo)]:
        results[label] = evaluate(pi, gradients, mask, mass, vanilla, true_grad)
    rows, mask, prob = matched_subsets(keep)
    weights = mass[:, rows]*prob
    np.testing.assert_allclose(weights.sum(1), 1, atol=1e-12, rtol=0)
    results["Random"] = evaluate(pi, gradients[rows], mask, weights, vanilla, true_grad)
    np.testing.assert_allclose(results["DTV"]["drop"], results["Random"]["drop"])
    effective = mass @ np.any((actions < 2) != rewards, axis=1)
    for name, metrics in results.items():
        metrics["cap_rate"] = mass @ capped if name == "DTV-Loo" else np.zeros(len(rates))
        metrics["changed_group_rate"] = effective
    return {key: np.column_stack([results[m][key] for m in style.STYLES])
            for key in results["Vanilla"]}


def plot(folder, both, keys, title, layout):
    labels = {"cosine": "Alignment", "cancellation": "Cancellation", "gain": "Return gain (pp)",
              "bias2": r"Squared bias ($\times 10^{-3}$)", "variance": "Variance", "drop": "Drop ratio"}
    scale = {"bias2": 1000}
    limits = {}
    for key in keys:
        lo, hi = np.percentile(np.stack([x[key] for x in both.values()]), [0, 100]) * scale.get(key, 1)
        span = max(hi-lo, .01)
        limits[key] = (lo-.05*span, hi+.05*span)

    def draw(ax, panel):
        mode, key = panel.split("_")
        xlabel = "Reward flip (%)" if mode == "flip" else "Rank reversal (%)"
        style.curve(ax, both[mode][key]*scale.get(key, 1), labels[key], xlabel=xlabel, limits=limits[key],
                    legend="lower left" if key == "cosine" and mode == "flip" else
                    "upper left" if key == "drop" and mode == "rank" else None)

    panels = [mode+"_"+key for mode in MODES for key in keys]
    style.render(folder, title, panels, draw, layout=layout)


def write_exact(percent, results):
    folder = OUT/f"p{percent}"
    folder.mkdir(parents=True, exist_ok=True)
    fields = tuple(next(iter(results.values())))
    with (folder/"exact.csv").open("w", newline="") as f:
        writer = csv.writer(f)
        writer.writerow(["p_correct", "mode", "noise", "method", *fields])
        for mode, metrics in results.items():
            for i, rate in enumerate(style.RATES):
                for j, name in enumerate(style.STYLES):
                    writer.writerow([percent/100, mode, rate, name,
                                     *(metrics[k][i, j] for k in fields)])


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--success", type=int, nargs="+", default=[20, 50, 80],
                        help="Initial success percentages, e.g. --success 50")
    parser.add_argument("--layout", choices=("both", "single", "combined"), default="both")
    parser.add_argument("--plot-only", action="store_true", help="Use saved exact expectations")
    args = parser.parse_args()
    for percent in args.success:
        folder = OUT/f"p{percent}"
        folder.mkdir(parents=True, exist_ok=True)
        if args.plot_only:
            metrics = style.read_curves(folder/"exact.csv", "mode", MODES,
                                        ["cosine", "cancellation", "gain", "drop", "bias2", "variance"])
            both = {mode: {k: v[i] for k, v in metrics.items()} for i, mode in enumerate(MODES)}
        else:
            both = {mode: experiment(percent, mode) for mode in MODES}
            write_exact(percent, both)
            for mode, metrics in both.items():
                print(percent, mode, "20% return gain (pp)", metrics["gain"][8])
        plot(folder, both, ["cosine", "cancellation", "gain"], f"GRPO_p{percent}", args.layout)
        plot(folder, both, ["drop", "bias2", "variance"], f"GRPO_stats_p{percent}", args.layout)


if __name__ == "__main__":
    main()
