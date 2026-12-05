#!/usr/bin/env python3
"""Final exponent table: central values and the spread over analysis choices.

Central fit: MSD cut |d ln MSD/d ln t - 1| <= 0.15, cells at least e^0.5 from
every regime line (e^1 for regime 1, whose crossover is broad).  The systematic
spread is the largest shift of either exponent over the cuts {0.08, 0.15} x
margins {e^0, e^0.5, e^1} that leave >= 6 cells.  (A log-log slope below 1
does not mean D is unconverged: at small r_c the MSD is linear with a large
positive intercept -- see README.)
"""
from __future__ import annotations
import glob, json, os, sys
import numpy as np
sys.path.insert(0, os.path.dirname(__file__))
from analyse_regimes import load, regime, jfit  # noqa: E402

PRED = {"1": (-1.0, 2.0), "2": (-3 / 13, 6 / 13), "3a": (-3 / 7, 0.0), "3b": (-3 / 7, 3 / 7)}
SETS = {"raw": glob.glob("data/grid*.npz") + glob.glob("data/fill_*.npz") + glob.glob("data/rhoT_raw_*.npz"),
        "averaged": glob.glob("data/avg_[A-Z]*.npz") + glob.glob("data/rhoT_avg_*.npz")}

out = {}
print(f"{'model':>9} {'regime':>6} {'n':>3} | {'a = dlnD/dln tau':>26} | {'b = dlnD/dln r_c':>26} | predicted")
for name, files in SETS.items():
    data = {tol: load(sorted(files), tol) for tol in (0.08, 0.15)}
    for g in ("1", "2", "3a", "3b"):
        central_margin = 1.0 if g == "1" else 0.5
        d = data[0.15]
        f0 = jfit(d, regime(d, central_margin) == g)
        if f0 is None:
            continue
        alts = []
        for tol, dd in data.items():
            for mg in (0.0, 0.5, 1.0):
                f = jfit(dd, regime(dd, mg) == g)
                if f is not None and f[0] >= 6:
                    alts.append(f)
        sa = max(abs(f[1] - f0[1]) for f in alts)
        sb = max(abs(f[3] - f0[3]) for f in alts)
        pa, pb = PRED[g]
        print(f"{name:>9} {g:>6} {f0[0]:3d} | {f0[1]:+.3f} +- {f0[2]:.3f} (sys {sa:.3f}) | "
              f"{f0[3]:+.3f} +- {f0[4]:.3f} (sys {sb:.3f}) | {pa:+.3f} {pb:+.3f}")
        out[f"{name}|{g}"] = dict(n=f0[0], a=f0[1], a_stat=f0[2], a_sys=sa,
                                  b=f0[3], b_stat=f0[4], b_sys=sb, pred=(pa, pb))
json.dump(out, open("data/regime_table.json", "w"), indent=1)
