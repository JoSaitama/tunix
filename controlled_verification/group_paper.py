"""Three independent GRPO Method panels. Seed 647 illustrates one filtered batch."""
import csv
from zipfile import ZIP_DEFLATED, ZipFile

import numpy as np
from PIL import Image

from . import group_rank as group, group_quadrants as geometry

charts, st = group.charts, group.st
SEEDS = range(30, 1030)
EXAMPLE = 647
T95 = 1.962341461  # two-sided Student t, 999 degrees of freedom


def write_data(folder, data):
    with (folder / "paper_group_summary.csv").open("w", newline="") as f:
        out = csv.writer(f)
        out.writerow(["rate", "method", "seeds", "delta_pp", "paired_ci95_half_pp",
                      "gain_sd", "variance_sd", *data])
        for i, q in enumerate(st.RATES):
            for j, method in enumerate(group.METHODS):
                delta = data["gain"][:, i, j] - data["gain"][:, i, 0]
                out.writerow([q, method, len(delta), delta.mean(),
                              T95*delta.std(ddof=1)/np.sqrt(len(delta)),
                              *(data[key][:, i, j].std(ddof=1) for key in ("gain", "variance")),
                              *(a[:, i, j].mean() for a in data.values())])


def render(plots, data, example):
    def draw(ax, panel):
        if panel == "geometry":
            geometry.draw(ax, example)
            return
        if panel == "sweep":
            charts.sweep(ax, data, False, batch=True, group=True, critical=T95)
            ax.set(ylim=(-.026, .060), yticks=np.arange(-.01, .051, .01))
        else:
            axes = (dict(xlim=(.044, .066), ylim=(.304, .383),
                         xticks=[.045, .050, .055, .060, .065],
                         yticks=np.arange(.31, .381, .01)),
                    [(26, -3), (-26, 18), (-26, 16)])
            charts.tradeoff(ax, data, False, batch=True, group_axes=axes)
        charts.panel_layout(ax, panel, combined=False, batch=True)
        ax.tick_params(labelsize=13, pad=2)

    with ZipFile(plots / "DTV_Group_Paper_PNG.zip", "w", compression=ZIP_DEFLATED) as z:
        for panel in ("geometry", "sweep", "tradeoff"):
            file = plots / f"Rank_group_paper_{panel}.png"
            st._save(file, [panel], draw, 1)
            with Image.open(file) as image:
                if image.size != (1770, 1560) or round(image.info["dpi"][0]) != 300:
                    raise ValueError(file)
                image.verify()
            z.write(file, file.name)


def main():
    plots = group.batch.PLOTS
    folder = plots / "dtv_data"
    folder.mkdir(exist_ok=True, parents=True)
    print(f"Calculating {len(SEEDS)} seeds, {group.batch.SAMPLES} batches each.")
    data, example, audit = group.experiment("heterogeneous", seed_ids=SEEDS, example_seed=EXAMPLE)
    np.savez_compressed(folder / "paper_group_seeds.npz", seeds=list(SEEDS), rates=st.RATES,
                        example_seed=EXAMPLE, pi=example[0], gradients=example[1],
                        keep=example[2], audit=audit, **data)
    write_data(folder, data)
    render(plots, data, example)
    print("Mean gains at 20% (percentage points)", data["gain"][:, charts.Q].mean(0))


if __name__ == "__main__":
    main()
