"""Paired 4 x 4 rank-reversal extension. Original one-group results stay separate."""
import csv
import os
from math import comb
from pathlib import Path
from zipfile import ZipFile, ZIP_DEFLATED

import numpy as np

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


def experiment(percent):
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
        for k in range(5):
            ix = ids + (order < k)
            g = all_g[ix].reshape(-1,16,4)
            masks = [np.ones(g.shape[:2],bool), *batch_masks(g),
                     *(m[ix].reshape(-1,16) for m in group_masks)]
            if k == 1 and seed == 0:
                example = (pi, g[0], masks[1][0])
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
        results.append(dict(gain=s[:,:,5],variance=v,bias2=b,drop=s[:,:,6],
                            cancellation=s[:,:,7]/s[:,:,8],cosine=s[:,:,9]/s[:,:,10]))
    return {key:np.stack([r[key] for r in results]) for key in results[0]}, example


def run(out):
    data = out/"dtv_data"
    data.mkdir(parents=True,exist_ok=True)
    with (data/"batch_rank.csv").open("w", newline="") as f:
        writer=csv.writer(f)
        for p in (20,50,80):
            d, example = experiment(p)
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


def plot(out, d, example):
    def draw(ax, key):
        if key == "geometry":
            charts.fig.draw_geometry(ax,False,example)
        elif key == "sweep":
            charts.sweep(ax,d,False,batch=True)
        else:
            charts.tradeoff(ax,d,False,batch=True)
        charts.panel_layout(ax, key, combined=len(parts) > 1, batch=True)
    keys = ["geometry","sweep","tradeoff"]
    for suffix, parts in [("method",keys)]+[(key,[key]) for key in keys]:
        st._save(out/f"Rank_batch_p50_{suffix}.png",parts,draw,len(parts))


def main():
    # Reuse the matching Gaussian figures from the standard Method runner.
    if not (PLOTS/"Gaussian_method.png").is_file():
        raise FileNotFoundError("Run controlled_verification/run_method.sh first.")
    d,example = run(PLOTS)
    single_group_scan(PLOTS)
    plot(PLOTS,d,example)
    with ZipFile(PLOTS/"DTV_Batch_PNG.zip","w",compression=ZIP_DEFLATED) as z:
        for name in ("Gaussian","Rank_batch_p50"):
            for part in ("method","geometry","sweep","tradeoff"):
                file = PLOTS/f"{name}_{part}.png"
                z.write(file, file.name)


if __name__ == "__main__":
    main()
