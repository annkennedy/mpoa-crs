"""Next-generation E-I neural-mass (mean-field) engine — the analytic sibling of
`ei_net.py`.

Exact mean-field reduction of all-to-all QIF neurons with a Lorentzian distribution
of excitabilities (Montbrió-Pazó-Roxin 2015), two populations (E, I), exponential
synapses, and spike-frequency adaptation on E (Gast-Solla-Kennedy). State:

    rE, vE, rI, vI, sE, sI, aE        (membrane τ normalised to 1)

    ṙ_E = Δ_E/π + 2 rE vE
    v̇_E = vE² + η_E + J_EE sE - J_EI sI - aE - (π rE)²
    ṙ_I = Δ_I/π + 2 rI vI
    v̇_I = vI² + η_I + J_IE sE - J_II sI - (π rI)²
    ṡ_E = (-sE + rE)/τ_sE ,  ṡ_I = (-sI + rI)/τ_sI
    ȧ_E = (-aE + α rE)/τ_a

Knobs (mapping to the spiking sweeps): drive = η_E, threshold↓ ≡ η_E↑, E–E
coupling = J_EE, inhibition = J_EI (I→E feedback), heterogeneity = Δ_E,
adaptation = α. r is in units of 1/τ_m, so with τ_m≈10 ms a rate r=0.035 ≈ 3.5 Hz.
"""
from __future__ import annotations

import numpy as np
from scipy.optimize import brentq, fsolve

PI = np.pi


def default_mf():
    return dict(
        Delta_E=1.0, Delta_I=1.0,
        eta_E=-5.0, eta_I=-3.0,
        J_EE=8.0, J_IE=12.0, J_EI=14.0, J_II=4.0,
        tau_sE=1.0, tau_sI=2.0,
        tau_a=20.0, alpha=0.0,
    )


def rhs(y, p):
    rE, vE, rI, vI, sE, sI, aE = y
    return np.array([
        p["Delta_E"] / PI + 2 * rE * vE,
        vE * vE + p["eta_E"] + p["J_EE"] * sE - p["J_EI"] * sI - aE - (PI * rE) ** 2,
        p["Delta_I"] / PI + 2 * rI * vI,
        vI * vI + p["eta_I"] + p["J_IE"] * sE - p["J_II"] * sI - (PI * rI) ** 2,
        (-sE + rE) / p["tau_sE"],
        (-sI + rI) / p["tau_sI"],
        (-aE + p["alpha"] * rE) / p["tau_a"],
    ])


def fp_state(rE, rI, p):
    vE = -p["Delta_E"] / (2 * PI * rE)
    vI = -p["Delta_I"] / (2 * PI * rI)
    return np.array([rE, vE, rI, vI, rE, rI, p["alpha"] * rE])


def _fp_resid(x, p):
    rE, rI = x
    if rE <= 1e-9 or rI <= 1e-9:
        return [1e3, 1e3]
    vE = -p["Delta_E"] / (2 * PI * rE)
    vI = -p["Delta_I"] / (2 * PI * rI)
    F1 = vE * vE + p["eta_E"] + (p["J_EE"] - p["alpha"]) * rE - p["J_EI"] * rI - (PI * rE) ** 2
    F2 = vI * vI + p["eta_I"] + p["J_IE"] * rE - p["J_II"] * rI - (PI * rI) ** 2
    return [F1, F2]


def find_fps(p, rcap=1.5):
    seeds = [(re, ri) for re in (0.004, 0.015, 0.04, 0.1, 0.25, 0.5, 0.9)
             for ri in (0.01, 0.04, 0.12, 0.3, 0.6, 1.0)]
    uniq = []
    for s in seeds:
        x, _info, ier, _msg = fsolve(_fp_resid, s, args=(p,), full_output=True)
        rE, rI = x
        if ier == 1 and 1e-4 < rE < rcap and 1e-4 < rI < rcap \
                and max(abs(np.array(_fp_resid(x, p)))) < 1e-8:
            if not any(abs(rE - u[0]) < 1e-3 and abs(rI - u[1]) < 1e-3 for u in uniq):
                uniq.append((rE, rI))
    return sorted(uniq)


def jac(y, p, eps=1e-6):
    n = len(y)
    J = np.empty((n, n))
    for i in range(n):
        h = eps * max(1.0, abs(y[i]))
        dy = np.zeros(n); dy[i] = h
        J[:, i] = (rhs(y + dy, p) - rhs(y - dy, p)) / (2 * h)
    return J


def eigs_fp(rE, rI, p):
    return np.linalg.eigvals(jac(fp_state(rE, rI, p), p))


def fp_info(p, rcap=1.5):
    out = []
    for rE, rI in find_fps(p, rcap):
        ev = eigs_fp(rE, rI, p)
        maxre = ev.real.max()
        out.append(dict(
            rE=rE, rI=rI, ev=ev, maxre=maxre,
            stable=maxre < 1e-6,
            osc=bool(np.any((ev.real > 1e-6) & (np.abs(ev.imag) > 1e-5))),
        ))
    return out


def classify(p, rcap=1.5):
    info = fp_info(p, rcap)
    if not info:
        return dict(regime="runaway", rE=np.nan, info=info)
    stables = [d for d in info if d["stable"]]
    op = min(info, key=lambda d: d["rE"])           # operational (lowest-rate) branch
    if len(stables) >= 2:
        return dict(regime="bistable", rE=min(d["rE"] for d in stables), info=info)
    if not op["stable"] and op["osc"]:
        return dict(regime="oscillatory", rE=op["rE"], info=info)
    if stables:
        return dict(regime="asynchronous", rE=min(d["rE"] for d in stables), info=info)
    return dict(regime="runaway", rE=op["rE"], info=info)


def calibrate_drive(p, target_rE, lo=-14.0, hi=4.0):
    """Set eta_E so the operational fixed point sits at target_rE."""
    def g(eta):
        r = classify(dict(p, eta_E=eta))["rE"]
        return (r if np.isfinite(r) else 1e3) - target_rE
    return brentq(g, lo, hi, xtol=1e-5)


def integrate(p, y0, T=400.0, dt=0.01, keep_last=0.5):
    """RK4 integration; returns time and rE(t) for the last `keep_last` fraction."""
    n = int(T / dt)
    y = np.array(y0, float)
    rec = np.empty(n)
    for i in range(n):
        k1 = rhs(y, p)
        k2 = rhs(y + 0.5 * dt * k1, p)
        k3 = rhs(y + 0.5 * dt * k2, p)
        k4 = rhs(y + dt * k3, p)
        y = y + dt / 6 * (k1 + 2 * k2 + 2 * k3 + k4)
        y[0] = max(y[0], 1e-9); y[2] = max(y[2], 1e-9)   # rates non-negative
        rec[i] = y[0]
    i0 = int(n * (1 - keep_last))
    return np.arange(i0, n) * dt, rec[i0:]


def lc_envelope(p, seed_fp, T=400.0, dt=0.01):
    """Min/max of rE on the attractor (limit-cycle envelope, or the FP value)."""
    y0 = fp_state(seed_fp[0], seed_fp[1], p) + np.array([1e-3, 0, 1e-3, 0, 0, 0, 0])
    _t, r = integrate(p, y0, T=T, dt=dt, keep_last=0.45)
    return float(r.min()), float(r.max())
