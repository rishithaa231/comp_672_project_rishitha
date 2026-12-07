#!/usr/bin/env python
"""Write a tiny synthetic corpus for local smoke tests (NOT real data; never report its numbers).

    python scripts/make_synthetic_data.py --out data_synth/processed
"""
import argparse
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

from sentproj.synthetic import write_synthetic  # noqa: E402

if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", default="data_synth/processed")
    a = ap.parse_args()
    write_synthetic(ROOT / a.out)
    print(f"wrote synthetic train/dev/test to {ROOT / a.out}")
