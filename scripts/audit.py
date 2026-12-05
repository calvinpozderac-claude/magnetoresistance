#!/usr/bin/env python3
r"""Audit of the numerics behind the regime map.

Each check compares D for the same (r_c, tau) computed two ways:

  loop      loop detection on vs off            same seed and random draws
  h         RK4 step 0.125 vs 0.0625             same seed and random draws
  steps     100 vs 400 kicks per walker          same landscape, longer run
  box       L = 200 / 400 / 800                  different realisations
  realis.   landscape seed 5150 vs 7071          different realisations
  orbit     full Lorentz-force orbits vs the walk on raw / averaged contours

The same-seed checks share their random draws, but the trajectories still
decorrelate: a kick that lands near a separatrix sends the two integrations
onto different contours, after which they are independent.  So every check is
judged against the combined error bar, and what matters is that the
differences scatter about zero with no systematic sign.  For the independent
landscapes the scatter beyond the error bars measures realisation-to-
realisation variance, which the per-run errors (walker batches on one
landscape) do not include.

    python scripts/audit.py
"""
from __future__ import annotations

import glob
import json
import os
import sys

import numpy as np

sys.path.insert(0, os.path.join(os.path.dirname(__file__), ".."))

import matplotlib  # noqa: E402
matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402


def cells(path):
    """{(r_c, tau): (D, D_err, loglog)} for one run_grid output."""
    if not os.path.exists(path):
        return {}
    z = np.load(path)
    out = {}
    for a, r in enumerate(z["r_c"]):
        for b, t in enumerate(z["tau"]):
            if z["done"][a, b]:
                out[(round(float(r), 6), round(float(t), 6))] = (
                    float(z["D"][a, b]), float(z["D_err"][a, b]),
                    float(z["loglog"][a, b]))
    return out


def merged(paths):
    out = {}
    for p in paths:
        out.update(cells(p))
    return out


def compare(name, A, B, paired, rows):
    keys = sorted(set(A) & set(B))
    if not keys:
        print(f"  {name}: no overlapping cells yet")
        return
    print(f"  {name}  ({'paired' if paired else 'independent'})")
    for k in keys:
        (d1, e1, l1), (d2, e2, l2) = A[k], B[k]
        rel = d2 / d1 - 1.0
        z = (d2 - d1) / np.hypot(e1, e2)
        print(f"     r_c={k[0]:<5g} tau={k[1]:<7g} D={d1:9.5f}+-{e1:.5f}  vs  "
              f"{d2:9.5f}+-{e2:.5f}   diff {100*rel:+6.2f}%   z={z:+5.2f}")
        rows.append(dict(check=name, r_c=k[0], tau=k[1], D1=d1, e1=e1, D2=d2,
                         e2=e2, rel=rel, z=z, paired=paired))


def main():
    rows = []
    print("NUMERICAL AUDIT\n")
    on = cells("data/chk_loop_on.npz")
    compare("loop detection on -> off", on, cells("data/chk_loop_off.npz"), False, rows)
    compare("RK4 step h -> h/2", on, cells("data/chk_h_half.npz"), False, rows)
    compare("100 -> 400 kicks per walker", on, cells("data/chk_steps400.npz"), False, rows)
    compare("box L=400 -> L=800", on, cells("data/chk_L800.npz"), False, rows)
    compare("box L=400 -> L=200", on, cells("data/chk_L200.npz"), False, rows)
    compare("box L=200 -> L=800 (tau=300)", cells("data/chk_L200.npz"),
            cells("data/chk_L800.npz"), False, rows)
    grid = merged(sorted(glob.glob("data/grid*.npz")))
    rho = merged(sorted(glob.glob("data/rhoT_raw_*.npz")))
    compare("realisation: landscape 5150 -> 7071 (raw)", grid, rho, False, rows)
    avg = merged(sorted(glob.glob("data/avg_[A-Z]*.npz")))
    rhoa = merged(sorted(glob.glob("data/rhoT_avg_*.npz")))
    compare("realisation: landscape 5150 -> 7071 (averaged)", avg, rhoa, False, rows)

    # every check: is there a systematic shift?
    print("\nsummary per check (mean shift should be ~0 within its error):")
    for tag in sorted({x["check"] for x in rows}):
        r = [x for x in rows if x["check"] == tag]
        rel = np.array([x["rel"] for x in r]); z = np.array([x["z"] for x in r])
        if len(r) >= 2:
            print(f"  {tag:<48} n={len(r):2d}  mean shift {100*rel.mean():+5.1f}% "
                  f"+- {100*rel.std(ddof=1)/np.sqrt(len(r)):.1f}%   rms z {np.sqrt((z**2).mean()):.2f}")
    # realisation variance: excess scatter of the independent comparisons
    print("\nrealisation-to-realisation scatter (independent landscapes):")
    for tag in ("realisation: landscape 5150 -> 7071 (raw)",
                "realisation: landscape 5150 -> 7071 (averaged)"):
        r = [x for x in rows if x["check"] == tag]
        if len(r) < 3:
            continue
        z = np.array([x["z"] for x in r])
        rel = np.array([x["rel"] for x in r])
        print(f"  {tag}: n={len(r)}  rms z = {np.sqrt((z**2).mean()):.2f}   "
              f"rms relative difference = {100*np.sqrt((rel**2).mean()):.1f}%   "
              f"mean difference = {100*rel.mean():+.1f}%")

    # full orbit
    if os.path.exists("data/orbit_check.json"):
        oc = json.load(open("data/orbit_check.json"))
        print("\nFULL-ORBIT DYNAMICS vs DRIFT-KICK WALK (physical hop distribution)")
        print(f"  {'r_c':>5} {'tau':>6} {'eps':>6} | {'orbit D':>16} | "
              f"{'walk, raw V':>22} | {'walk, averaged V':>22} | "
              f"{'s_xy/(v_F r_c/2)':>16} | rho_Kubo/rho_strongB")
        for r in oc:
            zr = (r["D_raw"] - r["D_orbit"]) / np.hypot(r["D_raw_err"], r["D_orbit_err"])
            za = (r["D_avg"] - r["D_orbit"]) / np.hypot(r["D_avg_err"], r["D_orbit_err"])
            print(f"  {r['r_c']:5g} {r['tau']:6g} {r['eps']:6g} | "
                  f"{r['D_orbit']:8.4f}+-{r['D_orbit_err']:.4f} | "
                  f"{r['D_raw']:8.4f} ({100*(r['D_raw']/r['D_orbit']-1):+5.1f}%, z={zr:+5.1f}) | "
                  f"{r['D_avg']:8.4f} ({100*(r['D_avg']/r['D_orbit']-1):+5.1f}%, z={za:+5.1f}) | "
                  f"{r['s_xy']/r['s_xy_free']:8.4f}+-{r['s_xy_err']/r['s_xy_free']:.4f} | "
                  f"{r['rho_kubo']/r['rho_strongB']:.4f}")
            rows.append(dict(check="orbit", r_c=r["r_c"], tau=r["tau"], eps=r["eps"],
                             D_orbit=r["D_orbit"], D_raw=r["D_raw"], D_avg=r["D_avg"],
                             zr=zr, za=za))
    json.dump(rows, open("data/audit.json", "w"), indent=1)
    print("\nwrote data/audit.json")


if __name__ == "__main__":
    main()
