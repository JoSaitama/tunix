"""Compare the first filtered heterogeneous Toy GRPO batch in each seed."""
import csv
from zipfile import ZipFile, ZIP_DEFLATED

import numpy as np
from PIL import Image

from . import group_rank as group

st, toy, batch = group.st, group.toy, group.batch
ROOT = batch.PLOTS / "dtv_data" / "group_seeds"
N = 6


def samples(seed):
    values, probs = group.SETTINGS["heterogeneous"]
    pi = group.policies(probs)
    target = group.target_gradient(pi)
    table, masks, _ = group.group_table(pi, values)
    ids, order = group.draw_ids(pi, seed)
    weights = batch.mixture(np.array([.2]))[0]
    rates = np.zeros(6)
    for k, weight in enumerate(weights):
        idx = (np.arange(4), ids, (order < k).astype(int))
        g = table[idx].reshape(-1, 16, 4)
        keep = masks[idx].reshape(-1, 16)
        changed = ~keep.all(1)
        kept = np.einsum("bnd,bn->bd", g, keep)
        updates = [g.mean(1), kept / keep.sum(1)[:, None], kept / 16]
        v, d, f = [100*(group.objective(pi, toy.ETA*u)-.5) for u in updates]
        np.testing.assert_allclose(d[~changed], v[~changed], atol=1e-12)
        positive = ((g @ target > 0) & ~keep).sum(1)
        negative = ((g @ target < 0) & ~keep).sum(1)
        np.testing.assert_array_equal(positive+negative, (~keep).sum(1))
        rates += weight*np.array([changed.mean(), (d-v > 1e-10).mean(),
                                  positive.mean(), negative.mean(), (d-v).mean(), (f-v).mean()])
        # Mirror the original illustrative rule, including seed 0. No gain-based sorting.
        if k == 1:
            i = np.flatnonzero(changed)[0]
            example = (pi, g[i], keep[i])
            row = dict(seed=seed, batch_index=int(i), selected_prompt=int(order[i].argmin()+1),
                       positive=int(positive[i]), negative=int(negative[i]),
                       vanilla_pp=v[i], dtv_pp=d[i], delta_pp=d[i]-v[i],
                       fixed_B_delta_pp=f[i]-v[i])
    _, g, keep = example
    for key, subset in (("vanilla", g), ("dtv", g[keep])):
        total = subset.sum(0)
        row[key+"_cosine"] = total @ target/(toy.norm(total)*toy.norm(target))
        row[key+"_cancellation"] = 1-toy.norm(total)/toy.norm(subset).sum()
    row.update(zip(("q20_filter_rate", "q20_win_rate", "q20_pos_per_batch",
                    "q20_neg_per_batch", "q20_delta_pp", "q20_fixed_B_delta_pp"), rates))
    return example, row


def draw(ax, example):
    pi, g, keep = example
    target = group.target_gradient(pi)
    e = target/np.linalg.norm(target)
    r = g.mean(0)-e*(g.mean(0) @ e)
    proj = np.column_stack([e, r/np.linalg.norm(r)])
    xy = toy.ETA*g@proj
    x, y = xy.T
    steps = toy.ETA*np.stack([g.mean(0), g[keep].mean(0), target])@proj
    # Leave space for the inset and legend even when a gray arrow points into a corner.
    xmin = min(-.007, x[~keep].min()-.004)
    w = max(.044, steps[:, 0].max()-xmin+.005, steps[:, 1].max()+.022)
    top = max(.132, y[x < -.025].max(initial=0) + 2*w+.019)
    bottom = min(-.108, y.min()-.020)
    for _ in range(6):
        span = (top-bottom)/.9
        right = max(.142, span*.47)
        left = right-span
        top = max(top, y[x < left+2*w+.026].max(initial=0) + 2*w+.019)
        bottom = min(bottom, y[x > right-.48*span].min(initial=0)-.271*span)
    span = (top-bottom)/.9
    right = max(.142, span*.47)
    left = right-span
    assert x.min()>left and x.max()<right and y.min()>bottom and y.max()<top
    view = dict(target=target, objective=group.objective, bounds=(left,right,bottom,top),
                window=(xmin,-.016,w), low_label=True, label_offsets={})
    group.charts.fig.draw_geometry(ax, False, example, group_view=view)
    ax.set_xticks([-.1, 0, .1])
    ax.set_yticks([-.1, 0, .1, .2] if top > .213 else [-.1, 0, .1])
    ax.child_axes[0].texts[-1].set_fontsize(9)
    group.charts.panel_layout(ax, "geometry", combined=False, batch=True)
    # Label repeated arrows away from the origin in the standalone plots.
    occupied = []
    for item in ax.texts:
        if item.get_text().startswith(r"$\times"):
            xx, yy = item.xy
            item.set_fontsize(11)
            sx = -1 if xx < 0 else 1
            sy = -1 if yy < 0 else 1
            for dx, dy in [(sx*4, sy*6), (sx*4, -sy*8), (-sx*4, sy*9), (sx*8, sy*16)]:
                tx = xx/span*330 + dx + np.sign(dx)*7
                ty = yy/span*330 + dy
                if all(abs(tx-x0)>16 or abs(ty-y0)>10 for x0,y0 in occupied):
                    break
            occupied.append((tx,ty))
            item.set_ha("right" if dx < 0 else "left")
            item.set_va("center")
            item.set_position((dx,dy))


def sheet(path, files, rows):
    """Build a review sheet. Printed metadata stays outside the paper PNGs."""
    fig = st.plt.figure(figsize=(15, 10.2), dpi=160)
    for j, (file, row) in enumerate(zip(files, rows)):
        left, base = (j % 3)/3, .5-(j//3)*.5
        ax = fig.add_axes([left+.004, base+.003, .322, .434])
        ax.imshow(st.plt.imread(file))
        ax.set_axis_off()
        fig.text(left+.023, base+.471, f"Seed {row['seed']:02d}", fontsize=13, weight="bold")
        fig.text(left+.121, base+.471, f"Gain vs. Vanilla  {row['delta_pp']:+.4f} pp",
                 fontsize=12, color=st.BLUE)
        fig.text(left+.023, base+.446,
                 f"Filtered   {row['negative']} left, {row['positive']} right"
                 f"       Fixed B   {row['fixed_B_delta_pp']:+.4f} pp", fontsize=10, color=st.GRAY)
    fig.savefig(path)
    st.plt.close(fig)


def paired_plot(path, rows):
    def plot(ax, _):
        seeds = [r["seed"] for r in rows]
        actual = [r["q20_delta_pp"] for r in rows]
        fixed = [r["q20_fixed_B_delta_pp"] for r in rows]
        ax.vlines(seeds, fixed, actual, color="#DEDEDE", linewidth=.85)
        ax.axhline(0, color=st.BLUE, ls="--", lw=1.4, label="Vanilla")
        ax.scatter(seeds, actual, s=19, color=st.ORANGE, label="DTV", zorder=3)
        ax.scatter(seeds, fixed, s=17, color="#19805F", marker="D",
                   label="DTV, fixed denominator", zorder=3)
        ax.set(xlim=(-1,30), ylim=(-.014,.020), xticks=[0,5,10,15,20,25,29],
               yticks=[-.01,-.005,0,.005,.01,.015],
               xlabel="Simulation seed", ylabel="Gain over Vanilla")
        ax.legend(loc="lower right", fontsize=12, frameon=False, ncol=2,
                  columnspacing=.8, handletextpad=.3, handlelength=1.4)
        group.charts.panel_layout(ax, "seeds", combined=False, batch=True)
        ax.tick_params(axis="y", labelsize=13)
        ax.set_position([.216,.17,.744,.80])
    st._save(path, ["seeds"], plot, 1)


def main():
    ROOT.mkdir(parents=True, exist_ok=True)
    rows, files, sheets = [], [], []
    for seed in range(batch.SEEDS):
        example, row = samples(seed)
        path = ROOT/f"Group_geometry_seed{seed:02d}.png"
        st._save(path, ["geometry"], lambda ax, _: draw(ax, example), 1)
        with Image.open(path) as img:
            assert img.size == (1770, 1560) and round(img.info["dpi"][0]) == 300
            img.verify()
        rows.append(row)
        files.append(path)
    for start in range(0,len(files),N):
        stop = min(start+N, len(files))
        path = ROOT/f"Group_seeds_{start:02d}-{stop-1:02d}.png"
        sheet(path, files[start:stop], rows[start:stop])
        sheets.append(path)
    paired = ROOT/"Group_seeds_q20.png"
    paired_plot(paired, rows)
    sheets.append(paired)
    data = ROOT/"Group_seed_results.csv"
    with data.open("w", newline="") as f:
        out = csv.DictWriter(f, fieldnames=list(rows[0]))
        out.writeheader()
        out.writerows(rows)
    archive = ROOT/"DTV_Group_Seeds.zip"
    with ZipFile(archive, "w", compression=ZIP_DEFLATED) as z:
        for path in files+sheets:
            z.write(path, path.name)
    with ZipFile(archive) as z:
        assert z.testzip() is None and len(z.namelist()) == len(files)+len(sheets)
    print(archive)


if __name__ == "__main__":
    main()
