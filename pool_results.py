"""Combine several runs (e.g. different --seed splits) into one folder for the report.

Usage:  python pool_results.py pooled run_s0 run_s1 run_s2
Then:   python -m rulnet.report --results pooled
"""
import sys
from pathlib import Path

import pandas as pd

out, runs = Path(sys.argv[1]), sys.argv[2:]
if not runs:
    sys.exit("give an output folder followed by one or more run folders")
out.mkdir(exist_ok=True)
for name in ("prediction.csv", "alerts.csv"):
    frames = []
    for i, r in enumerate(runs):
        d = pd.read_csv(Path(r) / name)
        d["split"] = i
        frames.append(d)
    pd.concat(frames).to_csv(out / name, index=False)
print(f"pooled {len(runs)} runs into {out}/ ; now run: python -m rulnet.report --results {out}")
