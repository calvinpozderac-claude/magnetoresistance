#!/usr/bin/env python3
r"""Full-orbit dynamics vs the drift--kick walk, raw and orbit-averaged.

All three run on the same landscape (seed 5150, L = 400) with the *physical* hop
distribution r_c (n_new - n_old) (``kick="orbit"`` in the walk), so the only
differences left are the ones under test: does the guiding centre follow the
raw contours, the orbit-averaged ones, or neither?

Each cell also gets the full Kubo tensor from the orbits, so
rho_xx = s_xx/(s_xx^2 + s_xy^2) is measured directly and compared with the
strong-field form D / s_xy^2 used to turn D into a resistivity.

eps = v_0/v_F is chosen per cell so that the landscape is a small perturbation
of the kinetic energy, Gamma/E_kin = 2 eps Gamma / r_c <~ 3%.

Results are appended to data/orbit_check.json after every cell.
"""
from __future__ import annotations
import json, os, sys, time
import numpy as np
sys.path.insert(0, os.path.join(os.path.dirname(__file__), ".."))
from mrdiff import PeriodicGaussianField, simulate, simulate_orbit  # noqa: E402

CELLS = [  # r_c, tau, eps, n_kicks
    (4.0, 3.0, 0.02, 100),
    (4.0, 100.0, 0.02, 100),
    (8.0, 300.0, 0.02, 100),
    (2.0, 100.0, 0.02, 100),
    (1.0, 30.0, 0.02, 100),
    (4.0, 100.0, 0.01, 100),     # eps convergence
    (0.25, 10.0, 0.005, 300),
    (0.5, 100.0, 0.01, 100),
]
OUT = "data/orbit_check.json"


def main():
    import argparse
    p = argparse.ArgumentParser()
    p.add_argument("--cells", default=None,
                   help='"r_c,tau,eps,n_kicks;..." (default: the built-in list)')
    p.add_argument("--walkers", type=int, default=192)
    p.add_argument("--seeds", type=int, default=1,
                   help="independent repeats per cell (new walkers, same landscape)")
    p.add_argument("--out", default=OUT)
    args = p.parse_args()
    cells = CELLS
    if args.cells:
        cells = [tuple(float(v) for v in c.split(",")) for c in args.cells.split(";")]
        cells = [(a, b, c, int(d)) for a, b, c, d in cells]
    cells = [c + (s,) for c in cells for s in range(args.seeds)]
    out = args.out
    rows = json.load(open(out)) if os.path.exists(out) else []
    have = {(r["r_c"], r["tau"], r["eps"], r.get("rep", 0)) for r in rows}
    raw = PeriodicGaussianField(xi0=1.0, Gamma=1/np.sqrt(2), L=400.0, dx=0.2, seed=5150)
    avg_cache = {}
    nw = args.walkers
    for k, (rc, tau, eps, nk, rep) in enumerate(cells):
        if (rc, tau, eps, rep) in have:
            continue
        t0 = time.time()
        o = simulate_orbit(raw, r_c=rc, tau=tau, n_kicks=nk, n_walkers=nw,
                           eps=eps, box=400.0, seed=100 + 1000 * rep + k)
        t1 = time.time()
        w = simulate(raw, r_c=rc, tau=tau, n_steps=nk, n_walkers=nw, box=400.0,
                     h=min(0.125, tau / 4), loop_detect=True, collisions="poisson",
                     kick="orbit", seed=200 + 1000 * rep + k)
        if rc not in avg_cache:
            avg_cache.clear()
            avg_cache[rc] = PeriodicGaussianField(xi0=1.0, Gamma=1/np.sqrt(2), L=400.0,
                                                  dx=0.2, seed=5150, ring_average=rc)
        av = avg_cache[rc]
        v_eff = float(np.sqrt((av.Vx**2 + av.Vy**2).mean()))
        a = simulate(av, r_c=rc, tau=tau, n_steps=nk, n_walkers=nw, box=400.0,
                     h=min(0.125 / v_eff, tau / 4), loop_detect=True,
                     collisions="poisson", kick="orbit", seed=300 + 1000 * rep + k)
        rho_kubo = o.D / (o.D ** 2 + o.s_xy ** 2)
        row = dict(r_c=rc, tau=tau, eps=eps, n_kicks=nk, rep=rep, n_walkers=nw,
                   hall_lags=o.hall_lags.tolist(), hall=(o.hall / o.s_xy_free).tolist(),
                   D_orbit=o.D, D_orbit_err=o.D_err, ll_orbit=o.fit_slope_loglog,
                   s_xy=o.s_xy, s_xy_err=o.s_xy_err, s_xy_free=o.s_xy_free,
                   rho_kubo=rho_kubo, rho_strongB=o.D / o.s_xy_free ** 2,
                   D_raw=w.D, D_raw_err=w.D_err, ll_raw=w.fit_slope_loglog,
                   D_avg=a.D, D_avg_err=a.D_err, ll_avg=a.fit_slope_loglog,
                   v_eff=v_eff, orbit_steps=o.n_steps, orbit_dt=o.dt,
                   energy_drift=o.energy_drift,
                   t_orbit=t1 - t0, t_walks=time.time() - t1)
        rows.append(row)
        json.dump(rows, open(out, "w"), indent=1)
        print(f"r_c={rc:5g} tau={tau:6g} eps={eps:5g} | orbit D={o.D:.4f}+-{o.D_err:.4f}"
              f" (ll {o.fit_slope_loglog:.2f}) | raw {w.D:.4f}+-{w.D_err:.4f}"
              f" | avg {a.D:.4f}+-{a.D_err:.4f} | s_xy/free={o.s_xy/o.s_xy_free:.4f}"
              f" | dE/E_F={o.energy_drift:+.4f} | {t1-t0:.0f}s+{time.time()-t1:.0f}s", flush=True)


if __name__ == "__main__":
    main()
