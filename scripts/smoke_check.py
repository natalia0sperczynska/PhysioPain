"""Smoke check: execute every notebook and build the Sphinx docs on a throwaway copy of the project.

Several notebooks write into ``results/`` (audit, pain table, analysis tables, figures), and those
files are the golden-master snapshots of the tests. This script therefore never runs anything in
the project itself: it copies the tracked files and ``results/`` to a work folder, links the dataset
into the copy (read-only use), executes each notebook there and builds the docs there.

Usage (from the project root)::

    python scripts/smoke_check.py                                  # work folder in the system temp dir
    python scripts/smoke_check.py --work-dir ../smoke --allow-fail Thesis_Figures.ipynb

Exit code 0 when every notebook ran (or failed only if listed in ``--allow-fail``) and Sphinx
built; 1 otherwise. The executed notebooks (``*.executed.ipynb``) and ``report.json`` stay in the
work folder for inspection.
"""

from __future__ import annotations

import argparse
import json
import os
import shutil
import subprocess
import sys
import tempfile
import time
from pathlib import Path

import nbformat
from nbclient import NotebookClient
from nbclient.exceptions import CellExecutionError

PROJECT_ROOT = Path(__file__).resolve().parent.parent
DATASET = "PhysioPainDataset"


def _link_dataset(src: Path, dst: Path) -> None:
    """Directory junction (Windows, no admin rights needed) or symlink to the dataset."""
    if os.name == "nt":
        subprocess.run(["cmd", "/c", "mklink", "/J", str(dst), str(src)], check=True, capture_output=True)
    else:
        dst.symlink_to(src, target_is_directory=True)


def _unlink_dataset(link: Path) -> None:
    """Removes only the link, never the dataset it points to."""
    if os.name == "nt":
        subprocess.run(["cmd", "/c", "rmdir", str(link)], check=True)
    else:
        link.unlink()


def make_copy(src: Path, work: Path) -> Path:
    """Copies the tracked files and results/ of ``src`` to ``work/PhysioPain`` and links the dataset."""
    dst = work / "PhysioPain"
    if dst.exists():
        if (dst / DATASET).exists():
            _unlink_dataset(dst / DATASET)
        shutil.rmtree(dst)
    files = subprocess.run(["git", "-C", str(src), "ls-files"], capture_output=True, text=True, check=True).stdout
    for rel in files.splitlines():
        (dst / rel).parent.mkdir(parents=True, exist_ok=True)
        shutil.copy2(src / rel, dst / rel)
    shutil.copytree(src / "results", dst / "results", dirs_exist_ok=True)
    if (src / DATASET).exists():
        _link_dataset(src / DATASET, dst / DATASET)
    return dst


def run_notebooks(copy: Path, timeout_s: int) -> list[dict[str, object]]:
    """Executes every notebook of the copy with its own folder as working directory."""
    rows: list[dict[str, object]] = []
    for nb_path in sorted((copy / "notebooks").glob("*.ipynb")):
        if nb_path.name.endswith(".executed.ipynb"):
            continue
        nb = nbformat.read(nb_path, as_version=4)
        client = NotebookClient(
            nb, timeout=timeout_s, kernel_name="python3", resources={"metadata": {"path": str(nb_path.parent)}}
        )
        t0 = time.perf_counter()
        error = ""
        try:
            client.execute()
        except CellExecutionError as e:
            lines = [ln for ln in str(e).splitlines() if ln.strip()]
            error = lines[-1][:300] if lines else repr(e)
        except Exception as e:  # noqa: BLE001 - kernel death, timeout, ...: reported like a failing cell
            error = f"{type(e).__name__}: {e}"[:300]
        seconds = time.perf_counter() - t0
        nbformat.write(nb, nb_path.with_suffix(".executed.ipynb"))
        rows.append({"notebook": nb_path.name, "ok": not error, "seconds": round(seconds, 1), "error": error})
        print(f"{'OK  ' if not error else 'FAIL'} {nb_path.name:32s} {seconds:7.1f} s  {error}", flush=True)
    return rows


def build_docs(copy: Path, work: Path) -> dict[str, object]:
    """Builds the Sphinx HTML docs of the copy into ``work/sphinx_html``; warnings go to a log file."""
    out, log = work / "sphinx_html", work / "sphinx_warnings.txt"
    shutil.rmtree(out, ignore_errors=True)
    t0 = time.perf_counter()
    p = subprocess.run(
        [sys.executable, "-m", "sphinx", "-b", "html", "-q", "-w", str(log), str(copy / "docs" / "sphinx"), str(out)],
        capture_output=True,
        text=True,
    )
    warnings = [ln for ln in log.read_text(encoding="utf-8", errors="replace").splitlines() if ln.strip()]
    print(f"Sphinx: exit {p.returncode}, {len(warnings)} warning line(s), {time.perf_counter() - t0:.1f} s")
    for ln in warnings:
        print("   ", ln)
    return {"exit": p.returncode, "warnings": warnings, "stderr": p.stderr[-2000:]}


def main() -> int:
    """Command-line entry point; returns the exit code."""
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--project", type=Path, default=PROJECT_ROOT, help="project root (default: this repository)")
    ap.add_argument("--work-dir", type=Path, default=None, help="where the copy is made (default: a new temp dir)")
    ap.add_argument("--allow-fail", action="append", default=[], metavar="NOTEBOOK", help="known failing notebook")
    ap.add_argument("--timeout", type=int, default=1800, help="per-cell timeout in seconds (default 1800)")
    args = ap.parse_args()

    work = (args.work_dir or Path(tempfile.mkdtemp(prefix="physiopain-smoke-"))).resolve()
    work.mkdir(parents=True, exist_ok=True)
    print(f"Work folder: {work}")
    copy = make_copy(args.project.resolve(), work)
    rows = run_notebooks(copy, args.timeout)
    docs = build_docs(copy, work)
    (work / "report.json").write_text(json.dumps({"notebooks": rows, "docs": docs}, indent=2), encoding="utf-8")

    unexpected = [r["notebook"] for r in rows if not r["ok"] and r["notebook"] not in args.allow_fail]
    if unexpected or docs["exit"] != 0:
        print(f"Unexpected failures: {unexpected or 'none'}; Sphinx exit {docs['exit']}")
        return 1
    return 0


if __name__ == "__main__":
    sys.exit(main())
