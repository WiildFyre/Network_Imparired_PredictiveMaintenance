"""Show how the staleness-aware policy was tuned and whether it ever fired.

Usage:  python check_tuning.py test_run
"""
import json
import sys
from pathlib import Path

import pandas as pd

folder = Path(sys.argv[1] if len(sys.argv) > 1 else "results")
tuned = json.loads((folder / "tuned_params.json").read_text())
pd.set_option("display.width", 200)

for key, v in tuned.items():
    p = v["params"]
    print(f"\n=== {key}: chosen A_max={p['A_max']}, k_sigma={p['k_sigma']} ===")
    print("Validation cost for each (A_max, k_sigma); lower is better. 'delta' does not affect cost.")
    t = pd.DataFrame(v["sensitivity"]).groupby(["A_max", "k_sigma"])["val_cost"].min().unstack("k_sigma")
    print(t.round(2).to_string())

a = pd.read_csv(folder / "alerts.csv")
for pol in ("staleness_aware", "staleness_gated"):
    if pol not in set(a.policy):
        continue
    s = a[a.policy == pol].groupby(["model", "impairment"])["stale_frac"].mean().unstack("model")
    print(f"\nShare of cycles (%) in Stale-Inspect for {pol} (0 = the stale state never fired):")
    print((s * 100).round(1).to_string())

c = a.groupby(["impairment", "policy"])["cost"].mean().unstack("policy")
print("\nAverage alert cost per policy (lower is better):")
print(c.round(2).to_string())
