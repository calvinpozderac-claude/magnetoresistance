"""Full Lorentz-force dynamics: the check on the drift--kick model.

The drift--kick walk (:mod:`mrdiff.walk`) is a reduced model.  This module
integrates the actual equations of motion of a charge in the plane, in a
perpendicular field and the same potential,

    m dv/dt = -grad V(r) + e v x B,       e = B = 1,

with collisions at Poisson times of mean ``tau`` that redraw the velocity
direction and keep the speed (elastic, isotropic, large-angle scattering).
Nothing about guiding centres, contours, orbit averaging or kicks is put in by
hand, so the comparison with the walk tests all of them at once.

Units follow the walk: xi_0 = 1 and the rms E x B drift speed v_0 = 1.  The one
new parameter is the ratio of drift to Fermi speed,

    eps = v_0 / v_F,     so  v_F = 1/eps,  m = eps r_c,  omega_c = 1/(eps r_c),

and the guiding-centre picture is the eps -> 0 limit.  The kinetic energy is
m v_F^2 / 2 = r_c / (2 eps), so eps also sets how much the speed (and with it
the local cyclotron radius) breathes as the particle crosses the landscape.

The integrator is the Boris pusher -- half electric kick, exact-in-energy
magnetic rotation with the tan(theta/2) angle, half electric kick -- which
reproduces the E x B drift exactly in a uniform field at any step size.

Measured from the same run:

* the guiding-centre diffusion constant, from R = r + m (v_y, -v_x);
* the Kubo conductivity per unit e^2 g (g the density of states):
      s_xx = lim <dx_i(t)^2> / 2t  (= D),
      s_xy = lim <dx(t) v_y(0)>    (= int_0^inf <v_x(t) v_y(0)> dt),
  so that rho_xx = s_xx / (s_xx^2 + s_xy^2) without assuming s_xx << s_xy.
  For free electrons s_xy = v_F r_c / 2, i.e. sigma_xy = n e / B.
"""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np

from .walk import _fit_D


@dataclass
class OrbitResult:
    r_c: float
    tau: float
    eps: float
    D: float                 # guiding-centre diffusion constant
    D_err: float
    fit_slope_loglog: float
    s_xy: float              # Hall Kubo integral, per e^2 g
    s_xy_err: float
    s_xy_free: float         # v_F r_c / 2, the clean-system value
    n_walkers: int
    n_steps: int
    dt: float
    lags: np.ndarray
    tamsd: np.ndarray
    hall_lags: np.ndarray
    hall: np.ndarray
    energy_drift: float      # <E_end - E_start> / E_F; exact dynamics conserve E


def simulate_orbit(potential, r_c, tau, n_kicks, n_walkers=192, eps=0.02,
                   steps_per_orbit=24, ds=0.05, box=400.0, seed=0,
                   n_snapshots=128, fit_lags=(0.05, 0.5), n_batches=8,
                   hall_max=6.0):
    """Integrate full orbits and measure D and the Kubo Hall integral.

    Parameters
    ----------
    r_c : float
        Cyclotron radius at the Fermi speed.
    tau : float
        Mean time between collisions.
    n_kicks : int
        Run length in units of tau (the walk's ``n_steps``).
    eps : float
        v_0 / v_F.  Smaller is closer to the guiding-centre limit and slower.
    steps_per_orbit : int
        Boris steps per cyclotron period (resolves the gyration).
    ds : float
        Largest distance, in units of xi_0, moved in one step (resolves the
        landscape along the orbit).  Both limits are needed: at large r_c the
        particle is fast, v_F = r_c omega_c, and a step that is fine for the
        gyration can stride across several correlation lengths -- the force it
        samples is then aliased and the Hall integral comes out wrong.
    hall_max : float
        The Hall integral <dx(s) v_y(0)> is tabulated for lags up to
        ``hall_max * tau`` (it has converged after a few tau).
    """
    rng = np.random.default_rng(seed)
    v_F = 1.0 / eps
    m = eps * r_c                      # so that omega_c = 1/m and r_c = m v_F
    period = 2.0 * np.pi * m
    dt = min(period / steps_per_orbit, ds / v_F)
    t_total = n_kicks * tau
    n_steps = int(np.ceil(t_total / dt))
    p_coll = dt / tau                  # Poisson collisions, one test per step
    if p_coll > 0.05:
        raise ValueError(f"dt/tau = {p_coll:.3f} too coarse for Bernoulli "
                         "collisions; raise steps_per_orbit")

    x = rng.random(n_walkers) * box
    y = rng.random(n_walkers) * box
    # microcanonical start at the Fermi energy E_F = m v_F^2 / 2: in 2-D the
    # position density on an energy shell is uniform whatever V is
    E_F = 0.5 * m * v_F ** 2
    V0, _, _ = potential.value_grad(x, y)
    speed = np.sqrt(np.maximum(2.0 * (E_F - V0) / m, 0.0))
    th = rng.random(n_walkers) * 2.0 * np.pi
    vx, vy = speed * np.cos(th), speed * np.sin(th)

    E_start = 0.5 * m * (vx * vx + vy * vy) + V0
    tz = dt / (2.0 * m)                # Boris rotation parameter, B along +z
    sz = 2.0 * tz / (1.0 + tz * tz)
    half = 0.5 * dt / m

    n_snapshots = int(min(n_snapshots, n_steps))
    every = n_steps // n_snapshots
    n_snapshots = n_steps // every
    snapR = np.empty((n_snapshots, 2, n_walkers))
    snapr = np.empty((n_snapshots, 2, n_walkers))
    snapv = np.empty((n_snapshots, 2, n_walkers))

    k = 0
    for step in range(1, n_steps + 1):
        _, gx, gy = potential.value_grad(x, y)
        # half electric kick
        ux = vx - half * gx
        uy = vy - half * gy
        # magnetic rotation (Boris): F = e v x B = (v_y, -v_x) for B = +z
        px = ux + uy * tz
        py = uy - ux * tz
        ux = ux + py * sz
        uy = uy - px * sz
        # half electric kick, same field (leapfrog at fixed x)
        vx = ux - half * gx
        vy = uy - half * gy
        # collisions: redraw the direction, keep the speed
        hit = rng.random(n_walkers) < p_coll
        if hit.any():
            sp = np.hypot(vx[hit], vy[hit])
            a = rng.random(hit.sum()) * 2.0 * np.pi
            vx[hit], vy[hit] = sp * np.cos(a), sp * np.sin(a)
        x = x + vx * dt
        y = y + vy * dt
        if step % every == 0 and k < n_snapshots:
            snapr[k, 0], snapr[k, 1] = x, y
            snapR[k, 0], snapR[k, 1] = x + m * vy, y - m * vx
            snapv[k, 0], snapv[k, 1] = vx, vy
            k += 1

    # total energy m v^2/2 + V is conserved by the motion and by the elastic
    # collisions, so its drift measures the integration error directly
    V1, _, _ = potential.value_grad(x, y)
    energy_drift = float(np.mean(0.5 * m * (vx * vx + vy * vy) + V1 - E_start) / E_F)

    dts = every * dt
    lags = np.arange(1, n_snapshots) * dts
    tam_w = np.empty((lags.size, n_walkers))
    for d in range(1, n_snapshots):
        diff = snapR[d:] - snapR[:-d]
        tam_w[d - 1] = (diff ** 2).sum(axis=1).mean(axis=0)
    tamsd = tam_w.mean(axis=1)
    D, slope_ll, _ = _fit_D(lags, tamsd, fit_lags)
    batch = np.arange(n_walkers) % n_batches
    D_b = np.array([_fit_D(lags, tam_w[:, batch == b].mean(axis=1), fit_lags)[0]
                    for b in range(n_batches)])
    D_err = D_b.std(ddof=1) / np.sqrt(n_batches)

    # Hall Kubo integral, antisymmetrised and averaged over origins:
    #   s_xy(s) = < dx(s) v_y(0) - dy(s) v_x(0) > / 2
    n_h = max(2, min(n_snapshots - 1, int(np.ceil(hall_max * tau / dts))))
    hall_lags = np.arange(1, n_h + 1) * dts
    hall_w = np.empty((n_h, n_walkers))
    for d in range(1, n_h + 1):
        ddx = snapr[d:, 0] - snapr[:-d, 0]
        ddy = snapr[d:, 1] - snapr[:-d, 1]
        hall_w[d - 1] = 0.5 * (ddx * snapv[:-d, 1] - ddy * snapv[:-d, 0]).mean(axis=0)
    hall = hall_w.mean(axis=1)
    # converged value: average over the last third of the tabulated lags
    tail = slice(2 * n_h // 3, n_h)
    s_xy = hall[tail].mean()
    s_b = np.array([hall_w[tail][:, batch == b].mean() for b in range(n_batches)])
    s_err = s_b.std(ddof=1) / np.sqrt(n_batches)

    return OrbitResult(r_c=r_c, tau=tau, eps=eps, D=D, D_err=D_err,
                       fit_slope_loglog=slope_ll, s_xy=s_xy, s_xy_err=s_err,
                       s_xy_free=0.5 * v_F * r_c, n_walkers=n_walkers,
                       n_steps=n_steps, dt=dt, lags=lags, tamsd=tamsd,
                       hall_lags=hall_lags, hall=hall, energy_drift=energy_drift)
