"""23 — Fig-21 redone in the WEAK-coupling regime (g=0.4), where the dispersion floor
        (~0.21) sits below the data's 0.24 so perturbations CAN reach the target.

Recalibrate a data-matched ctrl baseline at coupling g=0.4, then compare how close
BOTH single-parameter routes (tuned to the CRS rate; dispersion is a by-product) and
two-parameter fits (fit to mean AND dispersion) get to the target (13.4 Hz, log-SD 0.24).
Contrast with §21 (default coupling) where nothing reached 0.24.
"""
from __future__ import annotations

import sys
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from scipy import optimize

sys.path.insert(0, str(Path(__file__).resolve().parent.parent / "src"))
import mpoa as M
import ei_net as EI

DUR = (EI.T - EI.TRANS) / 1000.0
G = 0.4
WKEYS = ("W_EE", "W_EI", "W_IE", "W_II")


def cp(p):
    return {k: (v.copy() if isinstance(v, np.ndarray) else v) for k, v in p.items()}


def set_field(p, key, val):
    q = cp(p); q[key] = val; return q


def set_E(p, key, val):
    q = cp(p); q[key] = p[key].copy(); q[key][:EI.NE] = val; return q


def run(p, seed=0):
    rec = EI.simulate(p, seed=seed)
    return EI.measure(rec), rec["spkE"] / DUR


def rateE(p):
    m, _ = run(p)
    return 1e3 if m["runaway"] else m["rateE"]


def boot_se(rate, B=1000, seed=3):
    rng = np.random.RandomState(seed)
    pos = rate[rate > 0]
    inc = np.log10(pos[pos > EI.F0 * pos.mean()])
    return float(np.std([np.std(rng.choice(inc, len(inc), True), ddof=1) for _ in range(B)], ddof=1)) if len(inc) >= 3 else np.nan


def base_g(IeE, Dv, sig):
    p = EI.default_params()
    for k in WKEYS:
        p[k] = p[k] * G
    p["Iext"] = np.r_[np.full(EI.NE, IeE), np.full(EI.NI, 40.0)]
    p["Delta_vt"] = Dv; p["sigma_ext"] = sig
    return p


def main():
    cm = M.cell_metrics()
    t = cm[(cm.tag == "tagged") & (cm.celltype == "vglut2")]
    d_ctrl, d_crs = t[t.condition == "ctrl"].rate_hz.values, t[t.condition == "CRS"].rate_hz.values
    C_M, C_L = d_ctrl.mean(), np.log10(d_ctrl).std(ddof=1)
    S_M, S_L = d_crs.mean(), np.log10(d_crs).std(ddof=1)

    def cres(x):
        m, _ = run(base_g(*x))
        return [9, 9, 9] if m["runaway"] else [m["rateE"] / C_M - 1, (m["logsd"] - C_L) / C_L, (m["cvisi"] - 0.95) / 0.95]
    cs = optimize.least_squares(cres, x0=[58, 3, 1.3], bounds=([30, 0.3, 0.2], [115, 12, 8]),
                                diff_step=0.12, max_nfev=22)
    Ie_c, Dv_c, sig_c = cs.x
    ctrl = base_g(Ie_c, Dv_c, sig_c)
    mb, rb = run(ctrl)
    W0 = ctrl["W_EE"]
    print(f"g={G}: ctrl I_ext={Ie_c:.1f}, Δ={Dv_c:.2f}, σ={sig_c:.2f} -> {mb['rateE']:.2f} Hz, "
          f"logSD {mb['logsd']:.3f}, corr {mb['corrE']:+.3f}")

    def inhib(p, s):
        q = cp(p); q["W_IE"] = ctrl["W_IE"] * s; q["W_II"] = ctrl["W_II"] * s; return q

    # ---- single-parameter routes: tune to the CRS rate ----
    def tune(fn, grid):
        best = None
        for x in grid:
            r = rateE(fn(x))
            if r < 500 and (best is None or abs(r - S_M) < abs(best[1] - S_M)):
                best = (float(x), r)
        return best if best else (float(grid[0]), np.nan)
    Ie_dr, _ = tune(lambda x: set_E(ctrl, "Iext", x), np.linspace(Ie_c, 200, 10))
    vt_th, _ = tune(lambda x: set_E(ctrl, "vt0", x), np.linspace(-41, -58, 10))
    Dv_ht, _ = tune(lambda x: set_field(ctrl, "Delta_vt", x), np.linspace(Dv_c + 1, 45, 10))
    Wc_sc, _ = tune(lambda s: set_field(ctrl, "W_EE", W0 * s), np.linspace(1.05, 2.2, 12))
    d_ad, _ = tune(lambda x: set_E(ctrl, "d", x), np.linspace(0, ctrl["d"][0], 6))

    # ---- two-parameter fits: match mean AND dispersion ----
    def fit2(build, x0, bnds):
        def res(p):
            m, _ = run(build(*p))
            return [9, 9] if m["runaway"] else [m["rateE"] / S_M - 1, (m["logsd"] - S_L) / S_L]
        s = optimize.least_squares(res, x0=x0, bounds=bnds, diff_step=0.1, max_nfev=20)
        return s.x
    p_dD = fit2(lambda x, y: set_field(set_E(ctrl, "Iext", x), "Delta_vt", y), [Ie_dr, Dv_c], ([Ie_c, 0.2], [220, 40]))
    p_dC = fit2(lambda x, y: set_field(set_E(ctrl, "Iext", x), "W_EE", W0 * y), [Ie_dr, 1.0], ([Ie_c, 0.05], [220, 2.0]))
    p_dN = fit2(lambda x, y: set_field(set_E(ctrl, "Iext", x), "sigma_ext", y), [Ie_dr, sig_c], ([Ie_c, 0.3], [220, 12]))
    p_dI = fit2(lambda x, y: inhib(set_E(ctrl, "Iext", x), y), [Ie_dr * 1.4, 1.5], ([Ie_c, 0.6], [320, 3.5]))

    specs = [
        ("DATA ctrl", None, M.COND_COLOR["ctrl"], 3.0),
        ("model ctrl", ctrl, "#4C72B0", 1.0),
        ("DATA CRS", None, M.COND_COLOR["CRS"], 3.0),
        # single-parameter
        ("1p: drive↑", set_E(ctrl, "Iext", Ie_dr), "#DD8452", 1.0),
        ("1p: threshold↓", set_E(ctrl, "vt0", vt_th), "#937860", 1.0),
        ("1p: hetero↑", set_field(ctrl, "Delta_vt", Dv_ht), "#8172B3", 1.0),
        ("1p: coupling↑", set_field(ctrl, "W_EE", W0 * Wc_sc), "#CCB974", 1.0),
        ("1p: adapt↓", set_E(ctrl, "d", d_ad), "#64B5CD", 1.0),
        # two-parameter
        ("2p: drive+Δ", set_field(set_E(ctrl, "Iext", p_dD[0]), "Delta_vt", p_dD[1]), "#55A868", 1.0),
        ("2p: drive+coup", set_field(set_E(ctrl, "Iext", p_dC[0]), "W_EE", W0 * p_dC[1]), "#2ca02c", 1.0),
        ("2p: drive+noise", set_field(set_E(ctrl, "Iext", p_dN[0]), "sigma_ext", p_dN[1]), "#17becf", 1.0),
        ("2p: drive+inhib", inhib(set_E(ctrl, "Iext", p_dI[0]), p_dI[1]), "#9467bd", 1.0),
    ]
    rows = []
    for name, p, col, elw in specs:
        if p is None:
            arr = d_ctrl if name == "DATA ctrl" else d_crs
            mean, lsd = arr.mean(), np.log10(arr).std(ddof=1)
        else:
            m, arr = run(p); mean, lsd = m["rateE"], m["logsd"]
        rows.append(dict(cond=name, mean=mean, logsd=lsd, logsd_se=boot_se(arr), color=col, elw=elw))
    D = pd.DataFrame(rows)
    print("\n" + D[["cond", "mean", "logsd"]].to_string(index=False, float_format=lambda x: f"{x:.3f}"))
    (M.RESDIR / "23_weak_coupling_perturbations.txt").write_text(D.to_string(index=False) + "\n")

    # ---- figure: dispersion, grouped (references | single-param | two-param) ----
    order = list(D.cond)
    xpos, x = [], 0.0
    for i, c in enumerate(order):
        if c.startswith("1p:") and not order[i - 1].startswith("1p:"):
            x += 1
        if c.startswith("2p:") and not order[i - 1].startswith("2p:"):
            x += 1
        xpos.append(x); x += 1
    short = {c: c.replace("1p: ", "").replace("2p: ", "").replace("+", "\n+").replace(" ctrl", "\nctrl").replace(" CRS", "\nCRS") for c in order}
    fig, ax = plt.subplots(figsize=(19, 7))
    for i, (_, r) in enumerate(D.iterrows()):
        ax.bar(xpos[i], r["logsd"], color=r["color"], edgecolor="k", linewidth=r["elw"],
               yerr=r["logsd_se"], capsize=4, error_kw=dict(lw=1.5))
    ax.axhline(S_L, color=M.COND_COLOR["CRS"], ls="--", lw=2.5)   # data CRS
    ax.axhline(C_L, color="k", ls="--", lw=2.5)                  # data ctrl
    ax.text(xpos[-1] - 1.5, S_L + 0.006, "data CRS", color=M.COND_COLOR["CRS"], fontsize=15)
    ax.text(xpos[-1] - 1.5, C_L + 0.006, "data ctrl", color="k", fontsize=15)
    ax.set_xticks(xpos); ax.set_xticklabels([short[c] for c in order], fontsize=12)
    ax.set_ylabel("across-cell\nlog-SD")
    ax.set_title(f"Weak coupling (g={G}): 1- and 2-parameter perturbations vs the CRS "
                 f"dispersion target\n(all tuned to the CRS rate; 2p fits also target log-SD 0.24)",
                 fontsize=16, fontweight="bold")
    fig.tight_layout()
    M.savefig(fig, "23_weak_coupling_perturbations")
    plt.close(fig)


if __name__ == "__main__":
    main()
