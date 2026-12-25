"""Batch-run build_frame_ai.py over a list of sizes."""

from __future__ import annotations

import argparse
import subprocess
import sys
from pathlib import Path

HERE = Path(__file__).with_name("build_frame_ai.py")


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--source", required=True)
    ap.add_argument("--outdir", required=True)
    ap.add_argument("--name-prefix", default="")
    ap.add_argument("--sizes", required=True, help="comma separated, e.g. 60x140,70x70 (cm)")
    a = ap.parse_args()

    outdir = Path(a.outdir)
    outdir.mkdir(parents=True, exist_ok=True)

    for item in [s.strip() for s in a.sizes.split(",") if s.strip()]:
        w, h = (float(v) for v in item.lower().replace("*", "x").split("x"))
        label = f"{w:g}x{h:g}"
        name = (a.name_prefix + " " if a.name_prefix else "") + label + ".ai"
        cmd = [sys.executable, str(HERE), "--source", a.source, "--out", str(outdir / name),
               "--width-mm", str(w * 10), "--height-mm", str(h * 10)]
        r = subprocess.run(cmd, capture_output=True, text=True, encoding="utf-8")
        print(label, "OK" if r.returncode == 0 else "FAIL " + (r.stderr or "")[-160:])


if __name__ == "__main__":
    main()
