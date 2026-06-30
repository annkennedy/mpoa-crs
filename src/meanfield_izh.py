"""Gast–Solla–Kennedy Izhikevich mean-field — the analytic sibling of `ei_net.py`.

Lorentzian-ansatz reduction (Gast, Solla & Kennedy, Phys Rev E 107:024306, 2023;
PNAS 121:e2311885121, 2024) of an all-to-all network of Izhikevich neurons with a
Lorentzian distribution of background currents (HWHM Δ). Unlike the QIF/MPR mean-field
(`meanfield.py`), this keeps the true Izhikevich f–I (compressive) and the slow
adaptation variable u — the two ingredients our data analysis hinges on. Parameters are
the SAME RS (E) / FS (I) values used in the spiking network `ei_net.py`, so the
bifurcation structure transfers to the network we simulated.

Per population X∈{E,I}, with synaptic activation s_X (ṡ_X = -s_X/τ_sX + r_X):

  C ṙ = (k Δ)/(π C) + k r (2v - v_r - v_t)
  C v̇ = k (v - v_r)(v - v_t) - π² r² C²/k - u + η̄ + I_syn
  u̇  = -a u + d r                         (b=0, spike-triggered — matches ei_net)

I_syn^E = g_EE s_E - g_EI s_I ,  I_syn^I = g_IE s_E - g_II s_I.  r is per ms (×1000 → Hz).
Knobs: drive=η̄_E, threshold↓≡η̄_E↑, E–E coupling=g_EE, inhibition=g_EI, heterogeneity=Δ_E,
adaptation=d_E.
"""
from __future__ import annotations

import numpy as np
from scipy.optimize import brentq, fsolve

PI = np.pi

# RS (E) and FS (I) Izhikevich parameters — identical to ei_net.py
E = dict(C=100.0, k=0.7, vr=-60.0, vt=-40.0, a=0.03, d=15.0, tau_s=5.0)
I = dict(C=20.0, k=1.0, vr=-55.0, vt=-40.0, a=0.2, d=0.0, tau_s=8.0)


# Synaptic gain g_XY = W_XY × (in-degree from X). ei_net: K_out=90, N=875 →
# in-degree from E ≈ 90·700/875 = 72, from I ≈ 90·175/875 = 18; W_EE,W_EI,W_IE,W_II
# = 20,22,26,28. So coupling currents match the spiking network.
def default_izh():
    return dict(
        Delta_E=20.0, Delta_I=20.0,        # Lorentzian HWHM of background current (pA)
        eta_E=16.0, eta_I=30.0,            # mean background drive (pA) — set by calibrate_eta
        g_EE=20 * 72, g_EI=22 * 18, g_IE=26 * 72, g_II=28 * 18,
    )


REF_G = dict(g_EE=20 * 72, g_EI=22 * 18, g_IE=26 * 72, g_II=28 * 18)


def baseline(coupling=0.4, rE=0.0035, rI=0.0065):
    """Calibrated ctrl operating point: weak-coupling (sparse network ⇒ effective
    coupling << all-to-all), asynchronous, with margin from the fold. `coupling`
    scales the reference (ei_net-derived) synaptic gains; η set to hit the target rates.
    """
    p = default_izh()
    for g in REF_G:
        p[g] = REF_G[g] * coupling
    p["eta_E"], p["eta_I"] = calibrate_eta(p, rE, rI)
    p["_coupling"] = coupling
    return p


def calibrate_eta(p, target_rE, target_rI):
    """Place the baseline exactly: the FP equations are linear in η, so invert them."""
    rE, rI = target_rE, target_rI
    vE = _vnull(rE, E, p["Delta_E"]); vI = _vnull(rI, I, p["Delta_I"])
    sE, sI = E["tau_s"] * rE, I["tau_s"] * rI
    eta_E = -(E["k"] * (vE - E["vr"]) * (vE - E["vt"]) - PI**2 * rE**2 * E["C"]**2 / E["k"]
              - E["d"] / E["a"] * rE + p["g_EE"] * sE - p["g_EI"] * sI)
    eta_I = -(I["k"] * (vI - I["vr"]) * (vI - I["vt"]) - PI**2 * rI**2 * I["C"]**2 / I["k"]
              + p["g_IE"] * sE - p["g_II"] * sI)
    return eta_E, eta_I


def _vnull(r, pop, Delta):
    """v on the r-nullcline (from ṙ=0):  v = (vr+vt)/2 - Δ/(2π C r)."""
    return 0.5 * (pop["vr"] + pop["vt"]) - Delta / (2 * PI * pop["C"] * r)


def rhs(y, p):
    rE, vE, uE, rI, vI, sE, sI = y
    IsynE = p["g_EE"] * sE - p["g_EI"] * sI
    IsynI = p["g_IE"] * sE - p["g_II"] * sI
    drE = (E["k"] * p["Delta_E"] / (PI * E["C"]) + E["k"] * rE * (2 * vE - E["vr"] - E["vt"])) / E["C"]
    dvE = (E["k"] * (vE - E["vr"]) * (vE - E["vt"]) - PI**2 * rE**2 * E["C"]**2 / E["k"]
           - uE + p["eta_E"] + IsynE) / E["C"]
    duE = -E["a"] * uE + E["d"] * rE
    drI = (I["k"] * p["Delta_I"] / (PI * I["C"]) + I["k"] * rI * (2 * vI - I["vr"] - I["vt"])) / I["C"]
    dvI = (I["k"] * (vI - I["vr"]) * (vI - I["vt"]) - PI**2 * rI**2 * I["C"]**2 / I["k"]
           + p["eta_I"] + IsynI) / I["C"]
    dsE = -sE / E["tau_s"] + rE
    dsI = -sI / I["tau_s"] + rI
    return np.array([drE, dvE, duE, drI, dvI, dsE, dsI])


def fp_state(rE, rI, p):
    vE = _vnull(rE, E, p["Delta_E"]); vI = _vnull(rI, I, p["Delta_I"])
    uE = E["d"] / E["a"] * rE
    return np.array([rE, vE, uE, rI, vI, E["tau_s"] * rE, I["tau_s"] * rI])


def _fp_resid(x, p):
    rE, rI = x
    if rE <= 1e-9 or rI <= 1e-9:
        return [1e6, 1e6]
    vE = _vnull(rE, E, p["Delta_E"]); vI = _vnull(rI, I, p["Delta_I"])
    sE, sI = E["tau_s"] * rE, I["tau_s"] * rI
    FE = (E["k"] * (vE - E["vr"]) * (vE - E["vt"]) - PI**2 * rE**2 * E["C"]**2 / E["k"]
          - E["d"] / E["a"] * rE + p["eta_E"] + p["g_EE"] * sE - p["g_EI"] * sI)
    FI = (I["k"] * (vI - I["vr"]) * (vI - I["vt"]) - PI**2 * rI**2 * I["C"]**2 / I["k"]
          + p["eta_I"] + p["g_IE"] * sE - p["g_II"] * sI)
    return [FE, FI]


def find_fps(p, rcap=0.5):
    seeds = [(re, ri) for re in (2e-4, 1e-3, 4e-3, 1e-2, 3e-2, 8e-2, 2e-1)
             for ri in (5e-4, 3e-3, 1e-2, 3e-2, 1e-1, 3e-1)]
    uniq = []
    for s in seeds:
        x, _i, ier, _m = fsolve(_fp_resid, s, args=(p,), full_output=True)
        rE, rI = x
        if ier == 1 and 1e-5 < rE < rcap and 1e-5 < rI < rcap \
                and max(abs(np.array(_fp_resid(x, p)))) < 1e-6:
            if not any(abs(rE - u[0]) < 5e-5 and abs(rI - u[1]) < 5e-5 for u in uniq):
                uniq.append((rE, rI))
    return sorted(uniq)


def jac(y, p, eps=1e-6):
    n = len(y); J = np.empty((n, n))
    for i in range(n):
        h = eps * max(1.0, abs(y[i]))
        dy = np.zeros(n); dy[i] = h
        J[:, i] = (rhs(y + dy, p) - rhs(y - dy, p)) / (2 * h)
    return J


def eigs_fp(rE, rI, p):
    return np.linalg.eigvals(jac(fp_state(rE, rI, p), p))


def fp_info(p, rcap=0.5):
    out = []
    for rE, rI in find_fps(p, rcap):
        ev = eigs_fp(rE, rI, p); mr = ev.real.max()
        out.append(dict(rE=rE, rI=rI, ev=ev, maxre=mr, stable=mr < 1e-7,
                        osc=bool(np.any((ev.real > 1e-7) & (np.abs(ev.imag) > 1e-6)))))
    return out


def classify(p, rcap=0.5):
    info = fp_info(p, rcap)
    if not info:
        return dict(regime="runaway", rE=np.nan, info=info)
    stables = [d for d in info if d["stable"]]
    op = min(info, key=lambda d: d["rE"])
    if len(stables) >= 2:
        return dict(regime="bistable", rE=min(d["rE"] for d in stables), info=info)
    if not op["stable"] and op["osc"]:
        return dict(regime="oscillatory", rE=op["rE"], info=info)
    if stables:
        return dict(regime="asynchronous", rE=min(d["rE"] for d in stables), info=info)
    return dict(regime="runaway", rE=op["rE"], info=info)


def calibrate(p, key, target_rE, lo, hi):
    def g(val):
        r = classify(dict(p, **{key: val}))["rE"]
        return (r if np.isfinite(r) else 1e3) - target_rE
    return brentq(g, lo, hi, xtol=1e-4)


def integrate(p, y0, T=2000.0, dt=0.05, keep_last=0.5):
    n = int(T / dt); y = np.array(y0, float); rec = np.empty(n)
    for i in range(n):
        k1 = rhs(y, p); k2 = rhs(y + 0.5 * dt * k1, p)
        k3 = rhs(y + 0.5 * dt * k2, p); k4 = rhs(y + dt * k3, p)
        y = y + dt / 6 * (k1 + 2 * k2 + 2 * k3 + k4)
        y[0] = max(y[0], 1e-9); y[3] = max(y[3], 1e-9)
        rec[i] = y[0]
    i0 = int(n * (1 - keep_last))
    return np.arange(i0, n) * dt, rec[i0:]


def lc_envelope(p, seed_fp, T=3000.0, dt=0.05):
    y0 = fp_state(seed_fp[0], seed_fp[1], p) + np.array([2e-4, 0, 0, 2e-4, 0, 0, 0])
    _t, r = integrate(p, y0, T=T, dt=dt, keep_last=0.4)
    return float(r.min()), float(r.max())
