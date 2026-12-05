#!/usr/bin/env python3
r"""Resistivity versus temperature at fixed field, from simulation.

Strong field: sigma_xy = n e / B (checked with full orbits, run_orbit_check.py)
and sigma_xx = e^2 g D (Einstein), so rho_xx = sigma_xx/(sigma_xx^2+sigma_xy^2)
~= g B^2 D / n^2.  Temperature enters through the collision time only,
tau = tau_* (T_*/T)^alpha  (alpha = 1: acoustic phonons above Bloch-Grueneisen).

Physical units.  Let B_* be the field at which r_c = xi_0 and T_* the temperature
at which v_0(B_*) tau = xi_0, and b = B/B_*.  Since r_c ~ 1/B and v_0 = |grad V|/B,
a simulation cell (r_c, tau) -- in units xi_0 and xi_0/v_0(B) -- is the point

    b = xi_0 / r_c,      (T/T_*)^alpha = r_c / (v_0 tau),

and its resistivity is  rho_xx / rho_0 = D / r_c  with rho_0 = g B_*^2 v_0(B_*) xi_0 / n^2.
In these units the four regimes are (C's measured on the raw grid):

    1   rho/rho_0 = 0.25 (T/T_*)^alpha                   no magnetoresistance
    2   rho/rho_0 = 0.65 b^(10/13) (T/T_*)^(3 alpha/13)
    3a  rho/rho_0 = 0.89 b^(10/7)  (T/T_*)^(3 alpha/7)
    3b  rho/rho_0 = 0.81 b         (T/T_*)^(3 alpha/7)

with boundaries T_12 = T_* b^(1/alpha) (1|2 and 1|3b), T_23 = T_* b^(-10/(3 alpha))
(2|3a) and b = 1 (3a|3b).  Plotted for alpha = 1; any other alpha multiplies every
temperature exponent by alpha.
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

P = {"1": 1.0, "2": 3 / 13, "3a": 3 / 7, "3b": 3 / 7}
MARGIN = 3.0       # fit windows stay this factor in tau away from any crossover
AMP = {"1": 0.25, "2": 0.65, "3a": 0.89, "3b": 0.81}


def row(path, ll_tol=0.15):
    z = np.load(path)
    t, D, E, L = z["tau"], z["D"][0], z["D_err"][0], z["loglog"][0]
    ok = z["done"][0] & (np.abs(L - 1) <= ll_tol)
    v = float(z["v_eff"][0]) if "v_eff" in z and np.isfinite(z["v_eff"][0]) else 1.0
    xi = float(z["xi_eff"][0]) if "xi_eff" in z and np.isfinite(z["xi_eff"][0]) else 1.0
    avg = bool(z["orbit_average"]) if "orbit_average" in z else False
    return float(z["r_c"][0]), t[ok], D[ok], E[ok], v, xi, avg


def regime_of(rc, tau, v, xi):
    rho, T = rc / xi, v * tau / xi
    if rho > np.sqrt(T):
        return "1"
    if rho * T ** (3 / 7) < 1:
        return "2"
    return "3a" if rho < 1 else "3b"


def law(b, x):
    """Piecewise raw prediction rho/rho_0 at b = B/B_*, x = T/T_* (alpha = 1)."""
    rc, tau = 1.0 / b, (1.0 / b) / x
    g = regime_of(rc, tau, 1.0, 1.0)
    return {"1": AMP["1"] * x, "2": AMP["2"] * b ** (10 / 13) * x ** (3 / 13),
            "3a": AMP["3a"] * b ** (10 / 7) * x ** (3 / 7),
            "3b": AMP["3b"] * b * x ** (3 / 7)}[g]


def local_slope(x, y, e, half=1):
    lx, ly = np.log(x), np.log(y)
    s, se = np.full(x.size, np.nan), np.full(x.size, np.nan)
    for k in range(x.size):
        lo, hi = max(0, k - half), min(x.size, k + half + 1)
        if hi - lo < 3:
            continue
        w = (y[lo:hi] / e[lo:hi]) ** 2
        X = np.c_[lx[lo:hi], np.ones(hi - lo)]
        c = np.linalg.solve(X.T @ (w[:, None] * X), X.T @ (w * ly[lo:hi]))
        s[k] = c[0]
        cov = np.linalg.inv(X.T @ (w[:, None] * X))
        se[k] = np.sqrt(cov[0, 0])
    return s, se


def fit_power(x, y, e):
    lx, ly, w = np.log(x), np.log(y), (y / e) ** 2
    W = w.sum(); mx, my = (w * lx).sum() / W, (w * ly).sum() / W
    sxx = (w * (lx - mx) ** 2).sum()
    b = (w * (lx - mx) * (ly - my)).sum() / sxx
    res = ly - my - b * (lx - mx)
    chi2 = (w * res ** 2).sum() / max(lx.size - 2, 1)
    return b, np.sqrt(max(chi2, 1.0) / sxx)


def avg_boundaries():
    """(b, T/T_*) of the averaged-model boundaries, from the measured landscape."""
    rows = json.load(open("data/avg_landscape.json"))
    r = np.array([x["r_c"] for x in rows]); o = np.argsort(r)
    r = r[o][1:]
    xi = np.array([x["xi_pred"] for x in rows])[o][1:]
    v = np.array([x["v_pred"] for x in rows])[o][1:]
    rr = np.logspace(np.log10(r[0]), np.log10(r[-1]), 400)
    X = np.exp(np.interp(np.log(rr), np.log(r), np.log(xi)))
    Vv = np.exp(np.interp(np.log(rr), np.log(r), np.log(v)))
    t12 = rr ** 2 / (Vv * X)
    t23 = (X / Vv) * (X / rr) ** (7 / 3)
    star = rr[np.argmin(np.abs(rr - X))]
    m23 = rr < star
    return (1 / rr, rr / t12), (1 / rr[m23], rr[m23] / t23[m23]), 1 / star


def main():
    paths = sorted(glob.glob("data/rhoT_*.npz"))
    runs = [row(p) for p in paths]
    runs = [r for r in runs if r[1].size >= 4]
    runs.sort(key=lambda r: (r[6], r[0]))
    col = {(False, 0.1): "#1b6ca8", (False, 0.5): "#2e9c6a", (False, 4.0): "#c0392b",
           (True, 0.5): "#2e9c6a", (True, 4.0): "#c0392b"}

    fig = plt.figure(figsize=(14.5, 9.6))
    gs = fig.add_gridspec(2, 2, width_ratios=[1.25, 1], height_ratios=[1.2, 1])
    a0 = fig.add_subplot(gs[0, 0]); a1 = fig.add_subplot(gs[1, 0], sharex=a0)
    a2 = fig.add_subplot(gs[:, 1])

    report = []
    for rc, tau, D, E, v, xi, avg in runs:
        x = rc / tau                       # T/T_*  (alpha = 1)
        y, ye = D / rc, E / rc             # rho_xx / rho_0
        o = np.argsort(x); x, y, ye, tau, D, E = x[o], y[o], ye[o], tau[o], D[o], E[o]
        c = col.get((avg, rc), "k")
        b = 1.0 / rc
        lab = f"$B={b:g}\\,B_*$ ($r_c={rc:g}\\,\\xi_0$), {'orbit-averaged' if avg else 'raw'}"
        a0.errorbar(x, y, yerr=ye, fmt="s" if avg else "o", color=c, ms=5,
                    mfc="w" if avg else c, lw=0, elinewidth=1, capsize=2,
                    label=lab, zorder=3)
        if not avg:
            # each asymptotic law drawn only inside its own window: the
            # crossovers are broad, so the laws do not meet at the boundaries
            xx = np.logspace(np.log10(x.min()), np.log10(x.max()), 400)
            gg = np.array([regime_of(1 / b, (1 / b) / q, 1.0, 1.0) for q in xx])
            yy = np.array([law(b, q) for q in xx])
            for g in np.unique(gg):
                mm = gg == g
                a0.plot(xx[mm], yy[mm], "-", color=c, lw=1.2, alpha=0.6)
        s, se = local_slope(x, y, ye)
        a1.errorbar(x, s, yerr=se, fmt=("s" if avg else "o") + "-", color=c, ms=5,
                    mfc="w" if avg else c, lw=0.9, capsize=2)
        reg = np.array([regime_of(rc, t, v, xi) for t in tau])
        # keep only points at least a factor MARGIN in tau from every predicted
        # crossover of this sweep: the crossovers are broad
        t12, t23 = rc ** 2 / (v * xi), (xi / v) * (xi / rc) ** (7 / 3)
        bounds = [t12] + ([t23] if rc < xi else [])
        far = np.array([all(abs(np.log(t / tb)) > np.log(MARGIN) for tb in bounds)
                        for t in tau])
        for g in ("1", "2", "3a", "3b"):
            idx = np.flatnonzero((reg == g) & far)
            if idx.size >= 3:
                p, ep = fit_power(x[idx], y[idx], ye[idx])
                report.append((rc, avg, g, idx.size, x[idx].min(), x[idx].max(), p, ep))
        # raw crossovers on the temperature axis
        if not avg:
            for xb, ls in ((b, "--"), (b ** (-10 / 3) if b > 1 else None, ":")):
                if xb is not None and x.min() < xb < x.max():
                    for a in (a0, a1):
                        a.axvline(xb, color=c, ls=ls, lw=1.0, alpha=0.75)

    xx = np.logspace(-0.5, 1.6, 20)
    a0.plot(xx, 0.25 * xx, "k-", lw=0.8, alpha=0.5)
    a0.text(30, 0.25 * 30 * 1.5, "Drude, every field", fontsize=8, ha="right", rotation=27)
    a0.set_xscale("log"); a0.set_yscale("log")
    a0.set_ylabel(r"$\rho_{xx}/\rho_0\ =\ D/r_c$")
    a0.legend(fontsize=8, loc="lower right")
    a0.set_title("(a) resistivity vs temperature at fixed field (points: simulation on an\n"
                 "independent landscape; lines: the four laws with grid-fitted amplitudes)",
                 fontsize=10)
    for g, y in (("1", 1.0), ("3", 3 / 7), ("2", 3 / 13)):
        a1.axhline(y, color="0.3", lw=0.9)
    a1.text(0.0012, 1.0, "1  (regime 1, Drude)", va="bottom", fontsize=8.5)
    a1.text(0.0012, 3 / 7 + 0.005, "3/7  (regimes 3a, 3b)", va="bottom", fontsize=8.5)
    a1.text(0.0012, 3 / 13 - 0.01, "3/13  (regime 2)", va="top", fontsize=8.5)
    a1.set_xscale("log"); a1.set_ylim(-0.05, 1.2)
    a1.set_xlabel(r"$T/T_*$    ($\tau\propto T^{-1}$; for $\tau\propto T^{-\alpha}$ read "
                  r"$(T/T_*)^\alpha$ and multiply exponents by $\alpha$)")
    a1.set_ylabel(r"$d\ln\rho_{xx}/d\ln T$")
    a1.set_title("(b) local temperature exponent   (dashed: predicted 1|2 or 1|3b "
                 "crossover, dotted: 2|3a)", fontsize=10)

    # ---- (c) regime map in the (B, T) plane -------------------------------
    # orbit-averaged = what full orbits follow (run_orbit_check.py): primary
    (b12, T12), (b23, T23), bstar = avg_boundaries()
    oc = "#b03a2e"
    a2.plot(b12, T12, "-", color=oc, lw=2.2, label="orbit-averaged (physical): 1 | 2, 1 | 3b")
    a2.plot(b23, T23, ":", color=oc, lw=2.4, label="orbit-averaged: 2 | 3a")
    a2.plot([bstar, bstar], [1e-6, np.interp(bstar, b12[::-1], T12[::-1])], "-.",
            color=oc, lw=1.8, label=r"orbit-averaged: 3a | 3b at $r_c=1.56\,\xi_0$")
    bb = np.logspace(-1.6, 1.6, 200)
    a2.plot(bb, bb, "-", color="0.55", lw=1.0, label=r"raw model: $T_{12}=T_*B/B_*$, ...")
    m = bb > 1
    a2.plot(bb[m], bb[m] ** (-10 / 3), ":", color="0.55", lw=1.2)
    a2.plot([1, 1], [1e-6, 1], "-.", color="0.55", lw=1.0)
    bl = np.logspace(-1.6, -0.5, 10)
    a2.plot(bl, 0.632 * bl ** 1.5 * 1.0, "--", color=oc, lw=1.0, alpha=0.8)
    a2.text(0.035, 0.632 * 0.035 ** 1.5 * 2.2, r"$T_{13b}\propto B^{3/2}$", color=oc,
            fontsize=8.5, rotation=30)
    for txt, xy in (("1:  $\\rho\\propto T$\n(Drude, no MR)", (0.12, 12)),
                    ("2:  $\\rho\\propto B^{10/13}T^{3/13}$", (3.2, 0.8)),
                    ("3a:  $\\rho\\propto B^{10/7}T^{3/7}$", (4.0, 2e-4)),
                    ("3b:  $\\rho\\propto B^{9/7}T^{3/7}$\n(raw model: $B\\,T^{3/7}$)",
                     (0.04, 1.2e-3))):
        a2.text(*xy, txt, fontsize=9, ha="left")
    for rc in (0.1, 0.5, 4.0):
        a2.axvline(1 / rc, color=col[(False, rc)], lw=3, alpha=0.22)
    a2.set_xscale("log"); a2.set_yscale("log")
    a2.set_xlim(bb[0], bb[-1]); a2.set_ylim(1e-4, 1e2)
    a2.set_xlabel(r"$B/B_*$      ($B_*$: field where $r_c=\xi_0$)")
    a2.set_ylabel(r"$T/T_*$")
    a2.set_title("(c) regimes in the field-temperature plane ($\\alpha=1$)\n"
                 "shaded verticals: the fields swept in (a)", fontsize=10)
    a2.legend(fontsize=7.8, loc="upper left")
    fig.tight_layout()
    os.makedirs("figures", exist_ok=True)
    fig.savefig("figures/resistivity_T.png", dpi=160)
    print("wrote figures/resistivity_T.png\n")

    print(f"rho_xx ~ T^p inside each regime (alpha = 1; points >= x{MARGIN:g} in tau from "
          "every predicted crossover):")
    print(f"  {'B/B_*':>6} {'r_c':>5} {'landscape':>9} {'regime':>6} {'n':>3} "
          f"{'T/T_* range':>19}   {'p measured':>15}   predicted")
    out = []
    for rc, avg, g, n, a, b, p, ep in report:
        print(f"  {1/rc:6g} {rc:5g} {'averaged' if avg else 'raw':>9} {g:>6} {n:3d} "
              f"{a:9.3g}..{b:<9.3g}   {p:+.3f} +- {ep:.3f}   {P[g]:+.3f}")
        out.append(dict(r_c=rc, b=1 / rc, averaged=avg, regime=g, n=n, T_lo=a,
                        T_hi=b, p=p, p_err=ep, predicted=P[g]))
    json.dump(out, open("data/resistivity_fits.json", "w"), indent=1)


if __name__ == "__main__":
    main()
