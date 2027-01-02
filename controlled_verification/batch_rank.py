"""Paired 4 x 4 rank-reversal extension. Original one-group results stay separate."""
import argparse
import csv
import os
from math import comb
from pathlib import Path
from zipfile import ZipFile, ZIP_DEFLATED

import numpy as np
from PIL import Image

if __package__:
    from . import toy_grpo as toy, gain_tradeoff as charts
else:
    import toy_grpo as toy, gain_tradeoff as charts

st = toy.style
METHODS = ("Vanilla", "DTV", "DTV-Loo", "Group DTV", "Group DTV-Loo")
SEEDS, SAMPLES = 30, 2048
PLOTS = Path(os.environ.get("CV_METHOD_OUTPUT", Path(__file__).resolve().parents[1] / "logs" / "plots"))


def batch_masks(g):
    # Groups have different advantage scales. Use the actual gradients, not
    # group-specific integer numerators. Round only floating-point tie noise.
    dot = np.einsum("bnd,bd->bn", g, g.sum(1)).round(12)
    cross = (dot - np.einsum("bnd,bnd->bn", g, g)).round(12)
    keep = cross >= 0
    cap = g.shape[1] // 4
    rows = np.flatnonzero(keep.sum(1) < cap)
    top = np.argsort(-cross[rows], axis=1, kind="stable")[:, :cap]
    keep[rows] = False
    keep[rows[:, None], top] = True
    return dot >= 0, keep


def mixture(rates):
    # Integrate out the number of selected groups exactly. Uniformly randomize
    # their positions conditional on that number to respect stable tie breaking.
    w = np.array([comb(4,k)*rates**k*(1-rates)**(4-k) for k in range(5)]).T
    np.testing.assert_allclose(w.sum(1), 1.)
    return w


def utility_moments(pi, g, masks):
    """One-step utility of retaining one rollout, with fixed advantages and denominator."""
    size = g.shape[1]
    full = g.mean(axis=1)
    without = (full[:, None] - g/size).reshape(-1, g.shape[-1])
    def gain(u):
        return 100*(toy.success(pi, toy.ETA*u)-pi[:2].sum())

    utility = gain(full)[:, None] - gain(without).reshape(-1, size)
    harmful = utility < -1e-12
    rows = []
    for keep in masks:
        fixed = (g * keep[..., None]).mean(axis=1)
        rows.append([(~keep).mean(), ((~keep) & harmful).mean(), (keep & harmful).mean(),
                     (utility * ~keep).mean(), (utility * keep).mean(), gain(fixed).mean()])
    return rows


def experiment(percent, audit=None):
    num = np.array([percent]*2 + [100-percent]*2)
    pi = num/200
    target = pi*(np.array([1,1,0,0])-percent/100)
    actions, rewards, mass = toy.enumerate_groups(pi, "rank", np.array([0.]))
    all_g, raw = toy.policy_gradients(actions, rewards, num)
    group_masks = toy.selectors(raw)[:2]
    w = mixture(st.RATES)
    results = []
    for seed in range(SEEDS):
        rng = np.random.default_rng(seed)
        ids = 2*rng.choice(256, size=(SAMPLES,4), p=mass[0,::2])
        order = rng.random(ids.shape).argsort(axis=1)
        by_k = []
        audit_by_k = []
        for k in range(5):
            ix = ids + (order < k)
            g = all_g[ix].reshape(-1,16,4)
            masks = [np.ones(g.shape[:2],bool), *batch_masks(g),
                     *(m[ix].reshape(-1,16) for m in group_masks)]
            if k == 1 and seed == 0:
                example = (pi, g[0], masks[1][0])
            if audit is not None:
                audit_by_k.append(utility_moments(pi, g, masks[1:3]))
            stats = []
            lengths = toy.norm(g)
            for mask in masks:
                total = np.einsum("bnd,bn->bd",g,mask)
                update = total/mask.sum(1,keepdims=True)
                active = toy.norm(update)>1e-12
                denom = (lengths*mask).sum(1)
                cancellation = 1-toy.norm(total)/np.maximum(denom,1e-12)
                cosine = (update@target)/(np.maximum(toy.norm(update),1e-12)*toy.norm(target))
                stats.append([*update.mean(0), (update**2).sum(1).mean(),
                              100*(toy.success(pi,toy.ETA*update)-percent/100).mean(),
                              1-mask.mean(), (cancellation*(denom>0)).mean(),(denom>0).mean(),
                              (cosine*active).mean(), active.mean(), ((update-target)**2).sum(1).mean()])
            by_k.append(stats)
        # Mix raw moments before computing variance and bias, never average
        # conditional variances or conditional ratios directly.
        s = np.einsum("rk,kmd->rmd",w,by_k)
        avg = s[:,:,:4]
        v = s[:,:,4] - (avg**2).sum(-1)
        b = ((avg-target)**2).sum(-1)
        np.testing.assert_allclose(v+b,s[:,:,11],atol=1e-12)
        if audit is not None:
            # Pool weighted counts before dividing by the kept/removed mass.
            audit.append(np.einsum("k,kmd->md", w[charts.Q], audit_by_k))
        results.append(dict(gain=s[:,:,5],variance=v,bias2=b,drop=s[:,:,6],
                            cancellation=s[:,:,7]/s[:,:,8],cosine=s[:,:,9]/s[:,:,10]))
    return {key:np.stack([r[key] for r in results]) for key in results[0]}, example


def run(out):
    data = out/"dtv_data"
    data.mkdir(parents=True,exist_ok=True)
    with (data/"batch_rank.csv").open("w", newline="") as f:
        writer=csv.writer(f)
        audit = []
        for p in (20,50,80):
            d, example = experiment(p, audit if p == 50 else None)
            if p == 50:
                plotdata = d,example
            if p == 20:
                writer.writerow(["p","rate","method","delta","paired_ci95",*d])
            for i,q in enumerate(st.RATES):
                for j,method in enumerate(METHODS):
                    delta = d["gain"][:,i,j] - d["gain"][:,i,0]
                    writer.writerow([p,q,method,delta.mean(),2.04523*delta.std(ddof=1)/np.sqrt(SEEDS),
                                     *(v[:,i,j].mean() for v in d.values())])
            print(p, "20% gains",d["gain"][:,charts.Q,:].mean(0))
    d,example = plotdata
    with (data/"grpo_utility.csv").open("w",newline="") as f:
        writer = csv.writer(f)
        writer.writerow(["p","rate","method","drop","harmful_removed","harmful_kept",
                         "utility_removed_pp","utility_kept_pp","fixed_B_gain_pp"])
        for j,(drop,neg_out,neg_in,u_out,u_in,fixed) in enumerate(np.mean(audit,axis=0),1):
            np.testing.assert_allclose(drop,d["drop"][:,charts.Q,j].mean())
            writer.writerow([50,st.RATES[charts.Q],METHODS[j],drop,neg_out/drop,neg_in/(1-drop),
                             u_out/drop,u_in/(1-drop),fixed])
    return d,example


def single_group_scan(out):
    """Check all integer success percentages, including losses relative to Vanilla."""
    with (out/"dtv_data/single_rank_grid.csv").open("w",newline="") as f:
        writer = csv.writer(f)
        writer.writerow(["initial_success_pct","rank_fraction","Vanilla","DTV","DTV-Loo"])
        for p in range(1,100):
            rates = np.append(st.RATES, 1.)
            gains = toy.experiment(p, "rank", rates)["gain"][:,:3]
            np.testing.assert_allclose(gains, (1-rates[:,None])*gains[0] + rates[:,None]*gains[-1],
                                       rtol=0, atol=1e-12)
            for q, row in zip(st.RATES, gains[:-1]):
                writer.writerow([p, q, *row])


def plot(out, d, example, *, standalone_only=False):
    def draw(ax, key):
        if key == "geometry":
            charts.fig.draw_geometry(ax,False,example)
        elif key == "sweep":
            charts.sweep(ax,d,False,batch=True)
        else:
            charts.tradeoff(ax,d,False,batch=True)
        charts.panel_layout(ax, key, combined=len(parts) > 1, batch=True)
    keys = ["geometry","sweep","tradeoff"]
    panels = [(key, [key]) for key in keys]
    if not standalone_only:
        panels.insert(0, ("method", keys))
    files = []
    for suffix, parts in panels:
        path = out / f"Rank_batch_p50_{suffix}.png"
        st._save(path, parts, draw, len(parts))
        files.append(path)
    return files


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--grpo-only", action="store_true", help="Export three standalone GRPO PNGs for LaTeX")
    args = parser.parse_args()
    if not args.grpo_only and not (PLOTS/"Gaussian_method.png").is_file():
        raise FileNotFoundError("Run controlled_verification/run_method.sh first.")
    d,example = run(PLOTS)
    if not args.grpo_only:
        single_group_scan(PLOTS)
    files = plot(PLOTS, d, example, standalone_only=args.grpo_only)
    archive = "DTV_GRPO_PNG.zip" if args.grpo_only else "DTV_Batch_PNG.zip"
    if not args.grpo_only:
        files.extend(PLOTS / f"Gaussian_{part}.png"
                     for part in ("method", "geometry", "sweep", "tradeoff"))
    with ZipFile(PLOTS / archive, "w", compression=ZIP_DEFLATED) as z:
        for file in files:
            z.write(file, file.name)
            print("PNG:", file)
    if args.grpo_only:
        expected = {f"Rank_batch_p50_{key}.png" for key in ("geometry", "sweep", "tradeoff")}
        with ZipFile(PLOTS / archive) as z:
            if sorted(z.namelist()) != sorted(expected):
                raise ValueError("Expected exactly three standalone Toy GRPO figures")
            for name in expected:
                with z.open(name) as stream, Image.open(stream) as img:
                    if img.size != (1770, 1560) or round(img.info["dpi"][0]) != 300:
                        raise ValueError(f"Unexpected figure format: {name}")
                    img.verify()
        print("Verified 3 standalone GRPO PNGs at 300 dpi.")


if __name__ == "__main__":
    main()
