"""Fresh CPU calculations and compact Method figures, excluding reward-flip runs."""
import csv
import os
from pathlib import Path
from tempfile import TemporaryDirectory
from zipfile import ZipFile

import numpy as np
from PIL import Image

from . import paper_style as style


def run():
    plots = Path(os.environ["CV_METHOD_OUTPUT"]).resolve()
    plots.mkdir(parents=True, exist_ok=True)
    with TemporaryDirectory(prefix=".render-", dir=plots) as tmp:
        style.OUT = Path(tmp)
        render(plots)


def render(plots):
    # Import after selecting the staging directory. Publish only verified results.
    from . import gaussian_preview as ga, toy_grpo as gr
    from . import geometry_audit, gain_tradeoff as charts

    print("Gaussian: 30 seeds, 16 samples per batch, 21 noise rates")
    curves, _ = ga.simulate()
    settings = [("Gaussian", curves)]
    for p in (20, 50, 80):
        print(f"Toy GRPO: initial success {p}%, exact rank reversal")
        rank = gr.experiment(p, "rank")
        gr.write_exact(p, {"rank": rank})
        settings.append((f"Rank_p{p}", {k: v[None, ...] for k, v in rank.items()}))
    geometry_audit.main()
    charts.main()

    metrics = ("cosine", "cancellation", "gain", "bias2", "variance", "mse", "drop", "zero")
    with (style.OUT / "summary.csv").open("w", newline="") as f:
        writer = csv.writer(f)
        writer.writerow(["setting", "rate", "method", "gain_minus_vanilla", *metrics])
        print("20% gain:          Vanilla       DTV   DTV-Loo")
        for label, data in settings:
            avg = {k: data[k].mean(0) for k in metrics}
            np.testing.assert_allclose(avg["bias2"] + avg["variance"], avg["mse"], atol=1e-12)
            print(f"{label:15}", " ".join(f"{v:9.6f}" for v in avg["gain"][charts.Q,:3]))
            for idx, rate in enumerate(style.RATES):
                for j, method in enumerate(charts.METHODS):
                    writer.writerow([label, rate, method, avg["gain"][idx,j]-avg["gain"][idx,0],
                                     *(avg[k][idx,j] for k in metrics)])

    with ZipFile(charts.OUT / "DTV_Tradeoff_PNG.zip") as z:
        expected = {f"{s}_{part}.png" for s in ("Gaussian","Rank_p50")
                    for part in ("method","geometry","sweep","tradeoff")}
        if set(z.namelist()) != expected or z.testzip() is not None:
            raise ValueError("Incomplete PNG archive")
        for name in expected:
            with z.open(name) as stream, Image.open(stream) as image:
                width = 5310 if name.endswith("_method.png") else 1770
                if image.size != (width, 1560) or round(image.info["dpi"][0]) != 300:
                    raise ValueError(f"Unexpected figure format: {name}")
                image.verify()
    data = plots / "dtv_data"
    data.mkdir(exist_ok=True)
    for name in sorted(expected | {"DTV_Tradeoff_PNG.zip"}):
        (charts.OUT / name).replace(plots / name)
    for path in style.OUT.rglob("*"):
        if path.is_file():
            dest = data / path.relative_to(style.OUT)
            dest.parent.mkdir(exist_ok=True, parents=True)
            path.replace(dest)
    print("Verified 8 PNGs at 300 dpi. Summary:", data / "summary.csv")


if __name__ == "__main__":
    run()
