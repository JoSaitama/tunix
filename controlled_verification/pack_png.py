"""Collect current publication PNGs with unique, descriptive file names."""
from pathlib import Path
from zipfile import ZipFile, ZIP_DEFLATED

from PIL import Image


def pack():
    root = Path(__file__).resolve().parent
    base = root / "results"
    singles, combined = {}, {}
    for folder in [base / "gaussian", *sorted((base / "toy_grpo").glob("p[0-9]*"))]:
        gaussian = folder.name == "gaussian"
        prefix = "Gaussian" if gaussian else f"GRPO_{folder.name}"
        panels = (["geometry", "cosine", "cancellation", "gain", "bias2", "variance"]
                  if gaussian else [f"{m}_{k}" for m in ("flip", "rank")
                                    for k in ("cosine", "cancellation", "gain", "drop", "bias2", "variance")])
        sheets = (["DTV_Gaussian", "DTV_Diagnostics"] if gaussian else
                  [f"GRPO_{folder.name}", f"GRPO_stats_{folder.name}"])
        for key in panels:
            singles[f"{prefix}_{key}.png"] = folder / f"{key}.png"
        for key in sheets:
            combined[f"{key}.png"] = folder / f"{key}.png"

    for group, files in (("Single", singles), ("Combined", combined)):
        for path in files.values():
            with Image.open(path) as img:
                expected = ((1770, 1560) if group == "Single" else
                            (5310, 1560 if path.parent.name == "gaussian" else 3120))
                if img.size != expected or abs(img.info["dpi"][0]-300) > .1:
                    raise ValueError(f"Unexpected dimensions or resolution for {path}")
                img.verify()
        out = root / f"DTV_{group}_PNG.zip"
        with ZipFile(out, "w", compression=ZIP_DEFLATED) as z:
            for name, path in files.items():
                z.write(path, name)
        with ZipFile(out) as z:
            if z.testzip() or set(z.namelist()) != set(files):
                raise ValueError(f"Invalid archive: {out}")
        print(f"{out.name} ({len(files)} PNGs)")


if __name__ == "__main__":
    pack()
