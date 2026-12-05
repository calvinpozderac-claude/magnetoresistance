#!/usr/bin/env python3
r"""Resistivity versus temperature at fixed magnetic field.

In a strong field the Hall conductivity is fixed by the density,
sigma_xy = n e / B (checked against full orbits, scripts/run_orbit_check.py), and
the dissipative conductivity is the guiding-centre diffusion through the
Einstein relation, sigma_xx = e^2 g D.  Hence

    rho_xx = sigma_xx / (sigma_xx^2 + sigma_xy^2) ~= (g B^2 / n^2) D,

so at fixed B and density rho_xx(T) is D(tau(T)).  Temperature enters only
through the collision time.  For collisions with tau ~ T^(-alpha)
(alpha = 1 for acoustic phonons above Bloch--Grueneisen),

    rho_xx ~ T^(alpha gamma),    gamma = -d ln D / d ln tau,

with gamma = 1, 3/13, 3/7, 3/7 in regimes 1, 2, 3a, 3b.  A temperature sweep at
fixed B is a horizontal line across the (tau, r_c) phase diagram, which is what
the dense tau sweeps at fixed r_c measure.  The x axis below is
t^(-1) = xi_0/(v_0 tau), proportional to T for alpha = 1.

Data: the rhoT_* sweeps (landscape seed 7071, independent of the grid's 5150).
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

GAMMA = {"1": 1.0, "2": 3 / 13, "3a": 3 / 7, "3b": 3 / 7}


def row(path, ll_tol=0.15):
    z = np.load(path)
    t, D, E, L = z["tau"], z["D"][0], z["D_err"][0], z["loglog"][0]
    ok = z["done"][0] & (np.abs(L - 1) <= ll_tol)
    v = float(z["v_eff"][0]) if "v_eff" in z and np.isfinite(z["v_eff"][0]) else 1.0
    xi = float(z["xi_eff"][0]) if "xi_eff" in z and np.isfinite(z["xi_eff"][0]) else 1.0
    return float(z["r_c"][0]), t[ok], D[ok], E[ok], v, xi, bool(z.get("orbit_average", False))


def local_slope(x, y, half=1):
    """d ln y / d ln x by least squares over a +-half window, and its error."""
    lx, ly = np.log(x), np.log(y)
    s, e = np.full(x.size, np.nan), np.full(x.size, np.nan)
    for k in range(x.size):
        lo, hi = max(0, k - half), min(x.size, k + half + 1)
        if hi - lo < 3:
            continue
        A = np.c_[lx[lo:hi], np.ones(hi - lo)]
        c, res, *_ = np.linalg.lstsq(A, ly[lo:hi], rcond=None)
        s[k] = c[0]
        if hi - lo > 2:
            r = ly[lo:hi] - A @ c
            e[k] = np.sqrt((r ** 2).sum() / (hi - lo - 2) / ((lx[lo:hi] - lx[lo:hi].mean()) ** 2).sum())
    return s, e


def boundaries(rc, v, xi):
    """Collision times of the regime boundaries for one field (lab units)."""
    t12 = rc ** 2 / (v * xi)                          # 1 <-> 2 (or 1 <-> 3b)
    t23 = (xi / v) * (xi / rc) ** (7.0 / 3.0)         # 2 <-> 3a (only if rc < xi)
    return t12, (t23 if rc < xi else None)


def regime_of(rc, tau, v, xi):
    rho, T = rc / xi, v * tau / xi
    if rho > np.sqrt(T):
        return "1"
    if rho * T ** (3 / 7) < 1:
        return "2"
    return "3a" if rho < 1 else "3b"


def fit_power(x, y, e):
    lx, ly, w = np.log(x), np.log(y), (y / e) ** 2
    W = w.sum(); mx, my = (w * lx).sum() / W, (w * ly).sum() / W
    sxx = (w * (lx - mx) ** 2).sum()
    b = (w * (lx - mx) * (ly - my)).sum() / sxx
    res = ly - my - b * (lx - mx)
    chi2 = (w * res ** 2).sum() / max(lx.size - 2, 1)
    return b, np.sqrt(max(chi2, 1.0) / sxx)


def main():
    paths = sorted(glob.glob("data/rhoT_*.npz"))
    if not paths:
        print("no rhoT_* data yet"); return
    runs = [row(p) for p in paths]
    runs.sort(key=lambda r: (r[6], r[0]))
    cols = {(False, 0.1): "#1b6ca8", (False, 0.5): "#2e9c6a", (False, 4.0): "#c0392b",
            (True, 0.5): "#7fbf7f", (True, 4.0): "#e8a08f"}

    fig, ax = plt.subplots(2, 1, figsize=(8.6, 9.6), sharex=True,
                           gridspec_kw=dict(height_ratios=[1.25, 1]))
    report = []
    for rc, tau, D, E, v, xi, avg in runs:
        if tau.size < 4:
            continue
        Tt = 1.0 / tau                                # T / T_* for alpha = 1
        o = np.argsort(Tt)
        Tt, D, E, tau = Tt[o], D[o], E[o], tau[o]
        c = cols.get((avg, rc), "k")
        mk = "s" if avg else "o"
        lab = f"$r_c={rc:g}\\,\\xi_0$, {'averaged' if avg else 'raw'}"
        ax[0].errorbar(Tt, D, yerr=E, fmt=mk + "-", color=c, ms=5, lw=1.1,
                       capsize=2, label=lab, mfc="w" if avg else c)
        s, se = local_slope(Tt, D)
        ax[1].errorbar(Tt, s, yerr=se, fmt=mk + "-", color=c, ms=5, lw=1.1,
                       capsize=2, mfc="w" if avg else c)
        t12, t23 = boundaries(rc, v, xi)
        for tb, ls in ((t12, "--"), (t23, ":")):
            if tb is not None and Tt.min() < 1 / tb < Tt.max():
                for a in ax:
                    a.axvline(1 / tb, color=c, ls=ls, lw=1.0, alpha=0.7)
        # exponent per regime: fit only points whose 3-point window sits
        # wholly inside one regime
        reg = np.array([regime_of(rc, t, v, xi) for t in tau])
        for g in ("1", "2", "3a", "3b"):
            m = reg == g
            # drop the outermost point on each side (it straddles a crossover)
            idx = np.flatnonzero(m)
            if idx.size >= 5:
                idx = idx[1:-1]
            if idx.size >= 3:
                b, eb = fit_power(Tt[idx], D[idx], E[idx])
                report.append((rc, avg, g, idx.size, Tt[idx].min(), Tt[idx].max(), b, eb))

    for g, y in GAMMA.items():
        ax[1].axhline(y, color="0.35", lw=0.9, ls="-" if g != "3b" else "-")
    ax[1].text(1.15e1, 1.0, " 1 (Drude)", va="bottom", fontsize=9)
    ax[1].text(1.15e1, 3 / 7, " 3/7  (regimes 3a, 3b)", va="bottom", fontsize=9)
    ax[1].text(1.15e1, 3 / 13, " 3/13 (regime 2)", va="top", fontsize=9)
    ax[0].set_xscale("log"); ax[0].set_yscale("log")
    ax[0].set_ylabel(r"$\rho_{xx}\ \propto\ D$   at fixed $B$   [$v_0\xi_0$]")
    ax[0].legend(fontsize=8.5, loc="upper left")
    ax[0].set_title("Resistivity vs temperature at fixed field, from simulation\n"
                    r"$\tau\propto T^{-1}$ (phonons above $T_{BG}$); general $\tau\propto T^{-\alpha}$"
                    r" multiplies every exponent by $\alpha$", fontsize=10)
    ax[1].set_xscale("log")
    ax[1].set_ylim(-0.05, 1.25)
    ax[1].set_xlabel(r"$T/T_*\ =\ \xi_0/(v_0\tau)$")
    ax[1].set_ylabel(r"local exponent $d\ln\rho_{xx}/d\ln T$")
    ax[1].text(0.01, 0.97, "dashed: predicted 1|2 (or 1|3b) crossover;  "
               "dotted: 2|3a crossover", transform=ax[1].transAxes, fontsize=8,
               va="top")
    fig.tight_layout()
    os.makedirs("figures", exist_ok=True)
    fig.savefig("figures/resistivity_T.png", dpi=165)
    print("wrote figures/resistivity_T.png\n")

    print("rho_xx ~ T^p inside each regime (alpha = 1; interior points only):")
    print(f"  {'r_c':>5} {'landscape':>9} {'regime':>6} {'n':>3} {'T/T_* range':>17}"
          f"   {'p measured':>15}   predicted")
    out = []
    for rc, avg, g, n, a, b, p, ep in report:
        print(f"  {rc:5g} {'averaged' if avg else 'raw':>9} {g:>6} {n:3d} "
              f"{a:8.3g}..{b:<8.3g}   {p:+.3f} +- {ep:.3f}   {GAMMA[g]:+.3f}")
        out.append(dict(r_c=rc, averaged=avg, regime=g, n=n, T_lo=a, T_hi=b,
                        p=p, p_err=ep, predicted=GAMMA[g]))
    json.dump(out, open("data/resistivity_fits.json", "w"), indent=1)


if __name__ == "__main__":
    main()
