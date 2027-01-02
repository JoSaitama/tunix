"""Show measured clean gains alongside gradient variability for DTV and DTV-Loo."""
import csv
from zipfile import ZipFile, ZIP_DEFLATED

import numpy as np

if __package__:
    from . import geometry_figures as fig
else:
    import geometry_figures as fig

st, ga = fig.st, fig.ga
OUT = fig.OUT / "tradeoff"
METHODS = ("Vanilla", "DTV", "DTV-Loo")
Q = np.flatnonzero(np.isclose(st.RATES, .2)).item()
METRICS = ("variance", "bias2", "mse", "gain", "cancellation", "drop", "zero")


def data(gaussian):
    assert tuple(st.STYLES)[:3] == METHODS
    if gaussian:
        d = st.read_curves(ga.OUT / "seed_metrics.csv", "seed", range(ga.SEEDS), METRICS)
    else:
        d = fig.rank_only(50)
    np.testing.assert_allclose(d["variance"] + d["bias2"], d["mse"], atol=1e-12)
    return d


def gaussian_gap(d):
    """Compare gain at each seed's mean update to the mean of actual gains."""
    rows = []
    for seed in range(ga.SEEDS):
        rng = np.random.default_rng(seed)
        original = (2 + ga.SIGMA * rng.normal(size=(ga.N // ga.B, ga.B, 2))) / 2
        draws = rng.random(original.shape[:2])
        for q in (0, Q):
            u = original * np.where(draws < st.RATES[q], -1., 1.)[..., None]
            total = u.sum(axis=1, keepdims=True)
            masks = (np.ones_like(draws, dtype=bool),
                     (u * total).sum(-1) >= 0, (u * (total - u)).sum(-1) >= 0)
            for m, mask in enumerate(masks):
                v = (u * mask[..., None]).sum(1) / np.maximum(1, mask.sum(1))[:, None]
                avg = v.mean(0)
                mean_gain = np.log(2) - ga.loss(ga.ETA * avg)
                observed = np.log(2) - ga.loss(ga.ETA * v).mean()
                np.testing.assert_allclose([observed, v.var(0).sum(), ((avg-ga.REF)**2).sum()],
                                           [d[k][seed, q, m] for k in ("gain","variance","bias2")],
                                           rtol=0, atol=1e-12)
                assert mean_gain >= observed - 1e-12
                rows.append(dict(seed=seed, noise=st.RATES[q], method=METHODS[m],
                                 gain_at_mean=mean_gain, mean_gain=observed, gap=mean_gain-observed))
    with (OUT / "gaussian_gap.csv").open("w", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=rows[0].keys())
        writer.writeheader()
        writer.writerows(rows)
    for q in (0, Q):
        for method in METHODS:
            subset = [r for r in rows if r["method"] == method and r["noise"] == st.RATES[q]]
            print(st.RATES[q], method, {k:round(np.mean([r[k] for r in subset]),7)
                                        for k in ("gain_at_mean", "mean_gain", "gap")})


def sweep(ax, d, gaussian, batch=False, *, group=False, critical=2.04523):
    ax.axhline(0, color=st.BLUE, lw=1.9, ls=(0,(6,3)), label="Vanilla")
    ax.axvline(20, ymin=0 if batch else .13, color=st.GRAY, ls=":", lw=1,
               alpha=st.GRPO_GRID["alpha"] if batch else 1.)
    x = 100 * st.RATES
    for m, marker in [(1,"o"), (2,"s")]:
        c = st.STYLES[METHODS[m]][0]
        delta = d["gain"][:, :, m] - d["gain"][:, :, 0]
        y = delta.mean(0)
        if gaussian or batch:
            half = critical * delta.std(0, ddof=1) / np.sqrt(len(delta))
            ax.fill_between(x, y-half, y+half, color=c, alpha=.23, lw=0)
        ax.plot(x, y, color=c, label=METHODS[m], lw=1.9, ls="-" if m==1 else "--",
                markevery=[Q], marker=marker, mec="white", mew=.65, ms=8)
        if batch:
            # Keep the full-height guide clear of both numeric labels.
            offset, align = ((-6, 10), "right") if m == 2 else ((6, -21), "left")
        else:
            offset = (0, 13) if m == 2 else ((12, -25) if gaussian else (0, -27))
            align = "center"
        if group and m == 1:
            offset, align = (-6, -22), "right"
        if group and m == 2 and len(delta) >= 1000:
            offset = (-6, 15)
        ax.annotate(f"{y[Q]:+.4f}", (20,y[Q]), xytext=offset,
                    ha=align, textcoords="offset points", fontsize=15)
    ax.set(xlim=(0,50), xticks=range(0,51,10),
           ylim=(-.061,.089) if gaussian else (-.035,.17) if batch else (-.123,.04))
    ax.set_yticks(np.arange(-.06,.081,.02) if gaussian else
                  np.arange(0,.16,.05) if batch else np.arange(-.12,.041,.04))
    if batch:
        ax.set_xlabel("Rank reversal probability (%)", fontsize=18)
        ax.set_ylabel("Gain over Vanilla", fontsize=17)
    else:
        ax.set_xlabel("Label noise (%)" if gaussian else "Rank reversal (%)",fontsize=20)
        ax.set_ylabel("Extra loss decrease" if gaussian else "Extra return (pp)",fontsize=19)
    # Reserve the lower strip for the legend so it cannot cover the falling tail.
    # Put the 20% guide in the gap between Vanilla and DTV.
    layout = dict(mode="expand", bbox_to_anchor=(.08, 0, .92, 1)) if batch else {}
    ax.legend(loc="lower right", ncol=3, fontsize=14, frameon=False, handlelength=1.5,
              handletextpad=.35, columnspacing=.85, borderpad=.2, borderaxespad=.4, **layout)


def tradeoff(ax, d, gaussian, batch=False, *, group_axes=None):
    ax.grid(True, axis="x", lw=.7, alpha=.18)
    ax.set_xlabel("Gradient variance", fontsize=20, labelpad=6)
    ax.set_ylabel("Clean loss decrease" if gaussian else "Return gain (pp)", fontsize=19)
    if group_axes:
        limits, offsets = group_axes
        ax.set_ylabel("One-step gain", fontsize=18)
        ax.set(**limits)
    elif gaussian:
        ax.set(xlim=(.2,.84), ylim=(.088,.196), xticks=np.arange(.2,.81,.1),
               yticks=np.arange(.10,.19,.02))
        offsets = [(14, 0), (-22,-31), (-18,31)]
    elif batch:
        ax.set_ylabel("One-step gain", fontsize=18)
        ax.set(xlim=(.032,.078), ylim=(.552,.761), xticks=np.arange(.04,.08,.01),
               yticks=np.arange(.56,.76,.04))
        offsets = [(14,0), (-16,-24), (-12,22)]
    else:
        ax.set(xlim=(.149,.192), ylim=(.532,.612), xticks=np.arange(.15,.191,.01),
               yticks=np.arange(.54,.611,.02))
        offsets = [(14,-21), (-12,0), (14,21)]
    for m, method in enumerate(METHODS):
        color = st.STYLES[method][0]
        x, y = (d[k][:,Q,m] for k in ("variance","gain"))
        a,b = x.mean(), y.mean()
        for values, limits in ((x, ax.get_xlim()), (y, ax.get_ylim())):
            assert limits[0] < values.min() and values.max() < limits[1]
        if gaussian or batch:
            ax.scatter(x, y, s=7, color=color, alpha=.06 if len(x) >= 1000 else .25,
                       linewidths=0, zorder=2)
            ax.errorbar(a,b,xerr=x.std(ddof=1),yerr=y.std(ddof=1),fmt="none",
                        ecolor=color,capsize=4,capthick=1.2,lw=1.5,zorder=3)
        ax.plot(a,b,marker=("o","D","s")[m],ms=5 if gaussian or batch else 8,color=color,zorder=4)
        bias = d["bias2"][:,Q,m].mean()
        dx,dy = offsets[m]
        label = f"{method}   {b:.4f}\n" + r"$\mathrm{Bias}^2$" + f" = {bias:.{4 if gaussian else 5}f}"
        ax.annotate(label, (a,b), xytext=(dx,dy), textcoords="offset points", fontsize=14,
                    ha="left" if dx>0 else "right", va="center",
                    arrowprops=dict(arrowstyle="-", color=color, lw=1., shrinkB=6) if dy else None)


def panel_layout(ax, key, combined, batch=False):
    box = ax.get_position(original=True)
    ax.tick_params(labelsize=17, pad=1)
    ax.grid(False, axis="x")
    if batch:
        ax.grid(True, axis="y", **st.GRPO_GRID)
        # LaTeX supplies the panel labels and captions in the paper.
        ax.set_position([box.x0, .17, box.width, .80])
        ax.tick_params(labelsize=16)
        ax.xaxis.labelpad = 5
        ax.xaxis.label.set_size(18)
        ax.yaxis.label.set_size(18)
        return
    titles = {
        "geometry": ("a", "Update geometry"),
        "sweep": ("b", "Gain vs. Vanilla"),
        "tradeoff": ("c", "Gain and variance at 20%"),
    }
    letter, title = titles[key]
    if combined:
        ax.set_position([box.x0, .237, box.width, .727])
        ax.xaxis.labelpad = 3
        ax.text(box.x0 + box.width / 2, .014, f"({letter}) {title}",
                transform=ax.figure.transFigure, ha="center", va="bottom", fontsize=19)
    else:
        ax.set_position([box.x0, .165, box.width, box.height])
        ax.set_title(title, fontsize=19, pad=7)


def main():
    OUT.mkdir(parents=True,exist_ok=True)
    files = []
    for gaussian, name in [(True, "Gaussian"), (False, "Rank_p50")]:
        d = data(gaussian)
        if gaussian:
            gaussian_gap(d)
        def draw(ax,key):
            if key == "geometry":
                fig.draw_geometry(ax,gaussian)
            elif key == "sweep":
                sweep(ax,d,gaussian)
            else:
                tradeoff(ax,d,gaussian)
            panel_layout(ax, key, combined=len(keys) > 1)
        parts = ["geometry","sweep","tradeoff"]
        for suffix,keys in [("method",parts)] + [(k,[k]) for k in parts]:
            path = OUT / f"{name}_{suffix}.png"
            st._save(path,keys,draw,len(keys))
            files.append(path)
    with ZipFile(OUT/"DTV_Tradeoff_PNG.zip","w",compression=ZIP_DEFLATED) as z:
        for file in files:
            z.write(file,file.name)


if __name__ == "__main__":
    main()
