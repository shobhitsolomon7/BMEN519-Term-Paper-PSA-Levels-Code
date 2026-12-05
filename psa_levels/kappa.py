#!/usr/bin/env python3
"""Second line of evidence: agreement between the two independent coders (paper Section VI, remaining plan).

Fill classification_coding.csv (one row per system; each coder fills their own columns without looking
at the other's), then run:  python kappa.py classification_coding.csv
"""
import sys

import pandas as pd

from psa.stats import cohen_kappa

CELLS = ["level", "initiate", "select", "force", "release"]


def main(path):
    df = pd.read_csv(path).fillna("not described")
    print(f"{len(df)} systems")
    for c in CELLS:
        a, b = df[f"{c}_coder1"].astype(str), df[f"{c}_coder2"].astype(str)
        print(f"  kappa[{c:8s}] = {cohen_kappa(a, b):.3f}   raw agreement = {(a == b).mean():.2f}")
    k = cohen_kappa(df.level_coder1.astype(str), df.level_coder2.astype(str))
    print(f"\nPass criterion (kappa on level >= 0.6): {'PASS' if k >= 0.6 else 'FAIL -> revise Q0-Q4 and recode once'}")
    dis = df[df.level_coder1.astype(str) != df.level_coder2.astype(str)]
    if len(dis):
        print("\nDisagreements on level (report each as a finding: unit, boundary or rule problem):")
        print(dis[["system", "level_coder1", "level_coder2"]].to_string(index=False))


if __name__ == "__main__":
    main(sys.argv[1] if len(sys.argv) > 1 else "classification_coding.csv")
