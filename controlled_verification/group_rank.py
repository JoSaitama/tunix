"""Within-prompt Toy GRPO controls. Shared logits with fixed prompt offsets."""
import csv
from zipfile import ZIP_DEFLATED, ZipFile

import numpy as np
from PIL import Image

from . import batch_rank as batch, gain_tradeoff as charts, toy_grpo as toy

st = toy.style
EXACT = np.array([1., 1., 0., 0.])
# Four synthetic answer types, checked against my_example/rewards.py in tests.
SHAPED = np.array([6.5, 4.5, 3., 0.])
SETTINGS = {
    "binary": (EXACT, [.5] * 4),
    "shaped": (SHAPED, [.5] * 4),
    "heterogeneous": (SHAPED, [.2, .4, .6, .8]),
}
METHODS = ("Vanilla", "Group DTV", "Group DTV-Loo")


def policies(probs):
    p = np.asarray(probs)
    return np.stack([p, p, 1-p, 1-p], axis=1) / 2


def target_gradient(pi):
    return (pi * (EXACT - (pi @ EXACT)[:, None])).mean(0)


def objective(pi, steps, values=EXACT):
    """Mean expected value over four fixed prompts after the same logit change."""
    weights = np.exp(steps)
    if np.all(pi == pi[0]):
        return (weights @ (pi[0]*values)) / (weights @ pi[0])
    return ((weights @ (pi*values).T) / (weights @ pi.T)).mean(-1)


def group_table(pi, values):
    # Enumerate 4^4 completions and two assignments once per prompt.
    actions = toy.ACTIONS
    clean = values[actions]
    obs = np.stack([clean, toy.reverse_ranks(clean)], axis=1)
    adv = (obs-obs.mean(-1, keepdims=True))/(obs.std(-1, ddof=1, keepdims=True)+1e-4)
    score_fn = np.eye(4)[actions][None, :, None] - pi[:, None, None, None, :]
    g = adv[None, ..., None] * score_fn
    # Group means have the same sign as sums. Stabilize zero dot products.
    total = g.sum(-2, keepdims=True)
    inc = (g*total).sum(-1).round(12)
    loo = (g*(total-g)).sum(-1).round(12)
    keep = loo >= 0
    # LOO falls back to one highest-scoring rollout per empty group, first on ties.
    flat = keep.reshape(-1, 4)
    empty = np.flatnonzero(~flat.any(-1))
    flat[empty, loo.reshape(-1, 4)[empty].argmax(-1)] = True
    return g, inc >= 0, keep


def draw_ids(pi, seed):
    rng = np.random.default_rng(seed)
    uniforms = rng.random((batch.SAMPLES, 4))
    ids = np.empty(uniforms.shape, int)
    for j, p in enumerate(pi):
        cdf = p[toy.ACTIONS].prod(-1).cumsum()
        cdf /= cdf[-1]
        ids[:, j] = np.searchsorted(cdf, uniforms[:, j], side="right")
    return ids, rng.random(ids.shape).argsort(axis=1)


def experiment(name, *, seed_ids=None, example_seed=0):
    if seed_ids is None:
        seed_ids = range(batch.SEEDS)
    if example_seed not in seed_ids:
        raise ValueError("The example seed must be included in seed_ids.")
    values, probs = SETTINGS[name]
    pi = policies(probs)
    target = target_gradient(pi)
    table = group_table(pi, values)
    weights = batch.mixture(st.RATES)
    seeds = []
    audits = []
    for seed in seed_ids:
        ids, order = draw_ids(pi, seed)
        strata, checks = [], []
        for k in range(5):
            idx = (np.arange(4), ids, (order < k).astype(int))
            g = table[0][idx].reshape(-1, 16, 4)
            masks = [np.ones(g.shape[:2], bool)] + [m[idx].reshape(-1, 16) for m in table[1:]]
            if seed == example_seed and k == 1:
                # First batch with a DTV removal, regardless of gain or utility.
                row = np.flatnonzero(~masks[1].all(axis=1))[0]
                example = pi, g[row], masks[1][row]
            lengths = toy.norm(g)
            full = g.mean(1)
            without = (full[:, None] - g/16).reshape(-1, 4)
            utility = 100*(objective(pi, toy.ETA*full)[:, None] -
                           objective(pi, toy.ETA*without).reshape(-1, 16))
            harmful = utility < -1e-12
            # Check the actual scoring reference (four rollouts), separately
            # from the final update that aggregates all retained samples.
            ref = g.reshape(-1, 4, 4).mean(1)
            norm = toy.norm(ref)
            ref_cos = (ref @ target)/(np.maximum(norm, 1e-12)*toy.norm(target))
            stats, audit = [], []
            for mask in masks:
                total = np.einsum("bnd,bn->bd", g, mask)
                update = total/mask.sum(1, keepdims=True)
                step = toy.ETA*update
                denom = (lengths*mask).sum(1)
                active = denom > 0
                cancel = 1-toy.norm(total)/np.maximum(denom, 1e-12)
                stats.append([*update.mean(0), (update**2).sum(-1).mean(),
                              100*(objective(pi, step).mean()-(pi @ EXACT).mean()),
                              (objective(pi, step, values).mean()-(pi @ values).mean()),
                              (~mask).mean(), (cancel*active).mean(), active.mean(),
                              ((update-target)**2).sum(-1).mean()])
                audit.append([(~mask).mean(), (harmful & ~mask).mean(),
                              (harmful & mask).mean(), (ref_cos*(norm > 1e-12)).mean(),
                              (norm > 1e-12).mean(),
                              100*(objective(pi, toy.ETA*total/16).mean()-(pi @ EXACT).mean())])
            strata.append(stats)
            checks.append(audit)
        s = np.einsum("rk,kmd->rmd", weights, strata)
        mean = s[:, :, :4]
        variance = s[:, :, 4] - (mean**2).sum(-1)
        bias2 = ((mean-target)**2).sum(-1)
        np.testing.assert_allclose(variance+bias2, s[:, :, 10], atol=1e-12)
        seeds.append(dict(gain=s[:, :, 5], variance=variance, bias2=bias2,
                          reward_gain=s[:, :, 6], drop=s[:, :, 7],
                          cancellation=s[:, :, 8]/s[:, :, 9]))
        audits.append(np.einsum("k,kmd->md", weights[charts.Q], checks))
    return {key: np.stack([s[key] for s in seeds]) for key in seeds[0]}, example, np.mean(audits, 0)


def write_results(data, results):
    with (data/"group_rank.csv").open("w", newline="") as f:
        out = csv.writer(f)
        out.writerow(["setting", "rate", "method", "delta", "paired_ci95",
                      *results["binary"][0], "gain_sd", "variance_sd"])
        for name, (d, _, _) in results.items():
            for i, rate in enumerate(st.RATES):
                for j, method in enumerate(METHODS):
                    diff = d["gain"][:, i, j]-d["gain"][:, i, 0]
                    out.writerow([name, rate, method, diff.mean(),
                                  2.04523*diff.std(ddof=1)/np.sqrt(batch.SEEDS),
                                  *(v[:, i, j].mean() for v in d.values()),
                                  *(d[key][:, i, j].std(ddof=1) for key in ("gain","variance"))])
    with (data/"group_utility.csv").open("w", newline="") as f:
        out = csv.writer(f)
        out.writerow(["setting","rate","method","drop","harmful_removed","harmful_kept",
                      "nonzero_group_mean_cosine","nonzero_group_fraction","fixed_B_gain_pp"])
        for name, (_, _, audit) in results.items():
            for method, (drop, neg_out, neg_in, cos, active, fixed) in zip(METHODS, audit):
                out.writerow([name, st.RATES[charts.Q], method, drop, neg_out/drop if drop else "",
                              neg_in/(1-drop), cos/active, active, fixed])


# Placement is fixed for the deterministic examples. Geometry axes have
# matching data scales, including the 2x inset.
GEOMETRY = {
    "binary": ((-.088, .092, -.066, .096), (-.0025, -.010, .030)),
    "shaped": ((-.149, .121, -.080, .163), (-.005, -.011, .049)),
    "heterogeneous": ((-.117, .083, -.068, .112), (-.003, -.005, .029)),
}
TRADEOFF = {
    "binary": (dict(xlim=(.036, .045), ylim=(.551, .658),
                    xticks=[.037, .039, .041, .043], yticks=np.arange(.56, .66, .02)),
               [(26, 16), (-26, -21), (28, 10)]),
    "shaped": (dict(xlim=(.046, .055), ylim=(.474, .53),
                    xticks=[.047, .049, .051, .053], yticks=np.arange(.48, .531, .01)),
               [(9, 33), (-17, -37), (-27, 26)]),
    "heterogeneous": (dict(xlim=(.044, .066), ylim=(.302, .386),
                          xticks=np.arange(.045, .066, .005), yticks=np.arange(.31, .39, .02)),
                      [(22, -4), (-22, 18), (-22, 18)]),
}


def render(plots, name, d, example):
    def draw(ax, panel):
        if panel == "geometry":
            bounds, window = GEOMETRY[name]
            view = dict(target=target_gradient(example[0]), objective=objective,
                        bounds=bounds, window=window, low_label=name == "shaped",
                        label_offsets={4: (-21, -4), 3: (-19, 2), 2: (6, 3)}
                        if name == "shaped" else {})
            charts.fig.draw_geometry(ax, False, example, group_view=view)
        elif panel == "sweep":
            charts.sweep(ax, d, False, batch=True, group=True)
            ax.set(ylim=(-.071, .081), yticks=np.arange(-.04, .081, .02))
        else:
            charts.tradeoff(ax, d, False, batch=True, group_axes=TRADEOFF[name])
        charts.panel_layout(ax, panel, combined=False, batch=True)

    for panel in ("geometry", "sweep", "tradeoff"):
        path = plots / f"Rank_group_{name}_{panel}.png"
        st._save(path, [panel], draw, 1)
        with Image.open(path) as img:
            if img.size != (1770, 1560) or round(img.info["dpi"][0]) != 300:
                raise ValueError(path)
            img.verify()
        yield path


def main():
    plots = batch.PLOTS
    data = plots / "dtv_data"
    data.mkdir(exist_ok=True, parents=True)
    results = {name: experiment(name) for name in SETTINGS}
    write_results(data, results)
    files = []
    for name, (d, example, _) in results.items():
        print(name, "20% gains (pp)", d["gain"][:, charts.Q].mean(0))
        files.extend(render(plots, name, d, example))
    with ZipFile(plots / "DTV_Group_GRPO_PNG.zip", "w", compression=ZIP_DEFLATED) as z:
        for file in files:
            z.write(file, file.name)
    print("Verified", len(files), "standalone group-scored PNGs.")


if __name__ == "__main__":
    main()
