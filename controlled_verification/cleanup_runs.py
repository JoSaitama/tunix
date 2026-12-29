"""Retire completed runs from the previous Method launcher after a verified redraw."""
from filecmp import cmp
from pathlib import Path
import re
import shutil
import subprocess
import sys
from zipfile import ZipFile

PREVIOUS = "f61077c73810458e89baf97c231b974776e31f11"
RUN = re.compile(r"method_[0-9]{8}T[0-9]{6}Z\.[a-zA-Z0-9]{6}")
COPY = re.compile(r"controlled_verification_run\.[a-zA-Z0-9]{6}")


def clean_run(run, plots):
    if not RUN.fullmatch(run.name) or run.is_symlink() or not run.is_dir():
        return
    if not (run / "exit_code").is_file() or (run / "exit_code").read_text().strip() != "0":
        print("Kept incomplete run:", run)
        return
    if not (run / "summary.csv").is_file() or not cmp(
            run / "summary.csv", plots / "dtv_data/summary.csv", shallow=False):
        print("Kept different results:", run)
        return
    # Only delete identical outputs, recognized pip/Matplotlib caches and the
    # now-redundant success flag. Save the original log, retain all unknown files.
    # Skip unverifiable links and avoid traversing package trees.
    children = [child for child in run.iterdir() if child.name not in (".deps", ".mpl", "exit_code")]
    for old in children + [p for d in children if d.is_dir() and not d.is_symlink() for p in d.rglob("*")]:
        rel = old.relative_to(run)
        if old.is_symlink() or not old.is_file():
            continue
        if rel == Path("run.log"):
            target = plots / "dtv_data" / (run.name + ".log")
        elif rel.parent == Path("geometry_audit/tradeoff") and old.suffix in (".png",".zip"):
            target = plots / old.name
        else:
            target = plots / "dtv_data" / rel
        if rel == Path("run.log") and not target.exists():
            shutil.copy2(old, target)
        if target.is_file() and cmp(old, target, shallow=False):
            old.unlink()
        elif old.name == "DTV_Tradeoff_PNG.zip" and target.is_file():
            # ZIP timestamp metadata varies from run to run.
            with ZipFile(old) as a, ZipFile(target) as b:
                if sorted(a.namelist()) == sorted(b.namelist()) and all(
                        a.read(n) == b.read(n) for n in a.namelist()):
                    old.unlink()
    for name, marker in ((".deps", "matplotlib/__init__.py"), (".mpl", "")):
        cache = run / name
        if cache.is_dir() and not cache.is_symlink() and (
                (marker and (cache / marker).is_file()) or
                (not marker and all(f.name.startswith("fontlist-") for f in cache.iterdir()))):
            shutil.rmtree(cache)
    for path in sorted((p for p in run.rglob("*") if p.relative_to(run).parts[0] not in (".deps", ".mpl")), reverse=True):
        if not path.is_symlink() and path.is_dir() and not any(path.iterdir()):
            path.rmdir()
    if set(run.iterdir()) == {run / "exit_code"}:
        (run / "exit_code").unlink()
        run.rmdir()
        print("Removed duplicate results:", run)
    else:
        print("Kept nonidentical files:", run)


def cleanup(root):
    root = root.resolve()
    plots = root / "logs/plots"
    if not (plots / "dtv_data/summary.csv").is_file():
        raise RuntimeError("Missing new results")
    with ZipFile(plots / "DTV_Tradeoff_PNG.zip") as z:
        if len(z.namelist()) != 8 or z.testzip() is not None:
            raise RuntimeError("Invalid new figures")
    for copy in root.glob("controlled_verification_run.*"):
        src = copy / "controlled_verification"
        if (not COPY.fullmatch(copy.name) or copy.is_symlink() or not copy.is_dir()
                or set(copy.iterdir()) != {src} or src.is_symlink() or not src.is_dir()):
            continue
        # Verify the complete exported source tree against the old commit.
        old = subprocess.run(["git", "ls-tree", PREVIOUS + ":controlled_verification"],
                             cwd=root, capture_output=True, text=True)
        files = {line.split("\t")[1]: line.split()[2] for line in old.stdout.splitlines()}
        runs = src / "runs"
        if (old.returncode or not files or set(src.iterdir()) != {src / f for f in files} | {runs}
                or runs.is_symlink() or not runs.is_dir()
                or any((src / f).is_symlink() or not (src / f).is_file() or
                       subprocess.check_output(["git", "hash-object", "--no-filters", f],
                                               cwd=src, text=True).strip() != sha
                       for f, sha in files.items())):
            print("Kept unverified source copy:", copy)
            continue
        for run in list(runs.iterdir()):
            clean_run(run, plots)
        if not any(runs.iterdir()):
            runs.rmdir()
            for name in files:
                (src / name).unlink()
            src.rmdir()
            copy.rmdir()
            print("Removed unmodified source copy:", copy)


if __name__ == "__main__":
    cleanup(Path(sys.argv[1]))
