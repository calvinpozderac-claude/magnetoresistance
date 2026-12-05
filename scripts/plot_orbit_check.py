#!/usr/bin/env python3
"""Full Lorentz-force orbits vs the drift--kick walk on raw / averaged contours.

Reads data/orbit_check.json (scripts/run_orbit_check.py).  Repeats of the same
cell are combined (inverse-variance mean), and every ratio carries the
combined error of both estimates.
"""
from __future__ import annotations

import json
import os
import sys
from collections import defaultdict

import numpy as np

sys.path.insert(0, os.path.join(os.path.dirname(__file__), ".."))

import matplotlib  # noqa: E402
matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402


def wmean(v, e):
    v, e = np.asarray(v), np.asarray(e)
    w = 1 / e ** 2
    m = (w * v).sum() / w.sum()
    # inflate by the scatter between repeats when it exceeds the error bars
    chi2 = ((v - m) ** 2 * w).sum() / max(v.size - 1, 1) if v.size > 1 else 1.0
    return m, np.sqrt(max(chi2, 1.0) / w.sum())


def main(path="data/orbit_check.json"):
    rows = json.load(open(path))
    rows = [r for r in rows if abs(r.get("energy_drift", 0.0)) < 0.01]
    g = defaultdict(list)
    for r in rows:
        g[(r["r_c"], r["tau"], r["eps"])].append(r)
    cells = []
    for (rc, tau, eps), rs in sorted(g.items()):
        o = wmean([r["D_orbit"] for r in rs], [r["D_orbit_err"] for r in rs])
        a = wmean([r["D_avg"] for r in rs], [r["D_avg_err"] for r in rs])
        w = wmean([r["D_raw"] for r in rs], [r["D_raw_err"] for r in rs])
        h = wmean([r["s_xy"] / r["s_xy_free"] for r in rs],
                  [r["s_xy_err"] / r["s_xy_free"] for r in rs])
        dE = max(abs(r["energy_drift"]) for r in rs)
        cells.append(dict(r_c=rc, tau=tau, eps=eps, n=len(rs), orbit=o, avg=a,
                          raw=w, hall=h, dE=dE))

    print(f"{'r_c':>5} {'tau':>6} {'eps':>6} {'rep':>3} | {'full orbit D':>16} | "
          f"{'avg walk / orbit':>17} | {'raw walk / orbit':>17} | "
          f"{'sigma_xy/(ne/B)':>15} | max|dE|/E_F")
    for c in cells:
        (o, eo), (a, ea), (w, ew), (h, eh) = c["orbit"], c["avg"], c["raw"], c["hall"]
        ra, era = a / o, a / o * np.hypot(ea / a, eo / o)
        rw, erw = w / o, w / o * np.hypot(ew / w, eo / o)
        c.update(ra=ra, era=era, rw=rw, erw=erw)
        print(f"{c['r_c']:5g} {c['tau']:6g} {c['eps']:6g} {c['n']:3d} | {o:8.4f}+-{eo:.4f} | "
              f"{ra:8.3f} +- {era:.3f} | {rw:8.3f} +- {erw:.3f} | {h:7.4f}+-{eh:.4f} | {c['dE']:.4f}")
    big = [c for c in cells if c["r_c"] >= 2]
    if big:
        for key, name in (("ra", "averaged"), ("rw", "raw")):
            m, e = wmean([c[key] for c in big], [c["e" + key] for c in big])
            print(f"  r_c >= 2, all cells: {name:>8} walk / orbit = {m:.3f} +- {e:.3f}")

    fig, ax = plt.subplots(1, 2, figsize=(12.6, 4.8),
                           gridspec_kw=dict(width_ratios=[1.6, 1]))
    xs = np.arange(len(cells))
    for k, (key, col, mk, lab) in enumerate(
            (("ra", "#1f6f8b", "s", "walk on orbit-averaged contours"),
             ("rw", "#c0392b", "o", "walk on raw contours"))):
        ax[0].errorbar(xs + (k - 0.5) * 0.18, [c[key] for c in cells],
                       yerr=[c["e" + key] for c in cells], fmt=mk, color=col,
                       ms=7, capsize=3, label=lab)
    ax[0].axhline(1, color="k", lw=1)
    ax[0].axhspan(0.9, 1.1, color="0.9", zorder=0)
    ax[0].set_xticks(xs)
    ax[0].set_xticklabels([f"$r_c$={c['r_c']:g}\n$\\tau$={c['tau']:g}"
                           + (f"\n$\\epsilon$={c['eps']:g}" if c["eps"] != 0.02 else "")
                           for c in cells], fontsize=8)
    ax[0].set_ylabel("D(walk) / D(full orbit)")
    ax[0].set_title("Which contours do real orbits follow?  Same landscape, "
                    "physical hop distribution", fontsize=10)
    ax[0].legend(fontsize=9)
    ax[1].errorbar(xs, [c["hall"][0] for c in cells], yerr=[c["hall"][1] for c in cells],
                   fmt="D", color="#5b2c6f", capsize=3, label=r"$\sigma_{xy}/(ne/B)$ (Kubo)")
    ax[1].axhline(1, color="k", lw=1)
    ax[1].set_xticks(xs)
    ax[1].set_xticklabels([f"({c['r_c']:g}, {c['tau']:g})"
                           + ("*" if c["eps"] != 0.02 else "") for c in cells],
                          fontsize=8, rotation=45)
    ax[1].set_ylim(0.9, 1.1)
    ax[1].set_xlabel(r"$(r_c,\ \tau)$;   * = $\epsilon=v_0/v_F$ halved to 0.01")
    ax[1].set_title("Hall conductivity from the full orbits\n"
                    r"(so $\rho_{xx}=\sigma_{xx}/\sigma_{xy}^2$ with $\sigma_{xy}=ne/B$)",
                    fontsize=10)
    ax[1].legend(fontsize=9)
    fig.tight_layout()
    fig.savefig("figures/orbit_check.png", dpi=165)
    print("wrote figures/orbit_check.png")
    json.dump(cells, open("data/orbit_check_summary.json", "w"), indent=1,
              default=lambda v: list(v) if isinstance(v, tuple) else v)


if __name__ == "__main__":
    main(*sys.argv[1:])
