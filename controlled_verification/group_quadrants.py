"""Search by projected quadrant only, using the first filtered k=1 batch per seed."""
import csv
from zipfile import ZIP_DEFLATED, ZipFile

import numpy as np
from PIL import Image

from . import group_seed_gallery as gallery

group, st, toy = gallery.group, gallery.st, gallery.toy
SEEDS = range(30, 1030)
ROOT = gallery.ROOT
EPS = 1e-12


def project(example):
    pi, g, keep = example
    target = group.target_gradient(pi)
    e = target / toy.norm(target)
    residual = g.mean(0) - e*(g.mean(0) @ e)
    if toy.norm(residual) < EPS:
        return None
    basis = np.column_stack([e, residual / toy.norm(residual)])
    return toy.ETA*g @ basis, toy.ETA*np.stack([g.mean(0), g[keep].mean(0), target]) @ basis


def search():
    values, probs = group.SETTINGS["heterogeneous"]
    pi = group.policies(probs)
    table, masks, _ = group.group_table(pi, values)
    for seed in SEEDS:
        ids, order = group.draw_ids(pi, seed)
        reversed_groups = (order == 0).astype(int)
        keep = masks[np.arange(4), ids, reversed_groups]
        i = np.flatnonzero(~keep.all((1, 2)))[0]
        g = table[np.arange(4), ids[i], reversed_groups[i]].reshape(16, 4)
        m = keep[i].flatten()
        result = project((pi, g, m))
        if result is None:
            continue
        x, y = result[0].T
        q = np.select([(x > EPS) & (y > EPS), (x < -EPS) & (y > EPS),
                       (x < -EPS) & (y < -EPS), (x > EPS) & (y < -EPS)], [1, 2, 3, 4])
        if set(q[m]) == {1, 2, 4} and set(q[~m]) == {3}:
            # Evaluate gains only after the purely visual match.
            example, row = gallery.samples(seed)
            np.testing.assert_array_equal(example[1], g)
            np.testing.assert_array_equal(example[2], m)
            assert row["batch_index"] == i
            row.update(gray_q1=int(sum(q == 1)), gray_q2=int(sum(q == 2)),
                       gray_q4=int(sum(q == 4)), red_q3=int(sum(q == 3)))
            yield example, row


def layout(example):
    xy, steps = project(example)
    x, y = xy.T
    # Reserve the top left for the 2x inset and the bottom left for the legend.
    width = max(.033, steps[:, 0].max()+.009, steps[:, 1].max()+.014)
    for span in np.arange(.164, .401, .002):
        right = max(x.max()+.010, .51*span)
        left = right-span
        if left > min(-.42*span, x.min()-.009):
            continue
        upper = y[x < left+.004+2*width+.007].max(initial=0)
        lower = y[x < left+.004+.42*span].min(initial=0)
        top_min = max(y.max()+.010, upper+2*width+.012)
        bottom_max = min(y.min()-.010, lower-.26*span-.005)
        if top_min-bottom_max <= .9*span:
            top = (top_min+bottom_max+.9*span)/2
            return (left, right, top-.9*span, top), (-.004, -.008, width)
    raise ValueError("Could not place inset and legend without covering an arrow")


def draw(ax, example):
    bounds, window = layout(example)
    view = dict(target=group.target_gradient(example[0]), objective=group.objective,
                bounds=bounds, window=window, low_label=True,
                counts_in_legend=True, legend_loc="lower left")
    group.charts.fig.draw_geometry(ax, False, example, group_view=view)
    group.charts.panel_layout(ax, "geometry", combined=False, batch=True)
    for setter, lo, hi in ((ax.set_xticks, *bounds[:2]), (ax.set_yticks, *bounds[2:])):
        setter([j/20 for j in range(-4, 5) if lo+.004 < j/20 < hi-.004])
    ax.tick_params(labelsize=13, pad=2)
    for label in ax.get_legend().get_texts():
        label.set_fontsize(11)


def main():
    ROOT.mkdir(exist_ok=True, parents=True)
    files, rows = [], []
    for example, row in search():
        file = ROOT / f"Group_geometry_seed{row['seed']}_Q3.png"
        st._save(file, ["geometry"], lambda ax, _: draw(ax, example), 1)
        with Image.open(file) as img:
            assert img.size == (1770, 1560) and round(img.info["dpi"][0]) == 300
            img.verify()
        rows.append(row)
        files.append(file)
    with (ROOT/"Group_Q3_results.csv").open("w", newline="") as f:
        out = csv.DictWriter(f, fieldnames=list(rows[0]))
        out.writeheader()
        out.writerows(rows)
    with ZipFile(ROOT/"Group_Q3_PNG.zip", "w", compression=ZIP_DEFLATED) as z:
        for file in files:
            z.write(file, file.name)
    print(len(files), "matches from", len(SEEDS), "seeds", ROOT)


if __name__ == "__main__":
    main()
