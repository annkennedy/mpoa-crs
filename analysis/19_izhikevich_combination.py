"""19 — The fig-10 experiment (single- vs multi-parameter fit) in the IZHIKEVICH model.

Substrate: independent noisy Izhikevich RS neurons (as §13) — the physiological,
fluctuation-driven single-neuron model. Threshold v_t is Gaussian-heterogeneous;
voltage noise makes firing Poisson-like. Calibrate ctrl to the Vglut2 data
(mean 3.5 Hz, across-cell log-SD 0.38), then:

  (1) raise the rate to the CRS level (×3.85) with EACH single parameter —
      external drive I_ext, spike threshold v_t, threshold heterogeneity Δ(v_t),
      adaptation d — and read out the across-cell dispersion (log-SD);
  (2) fit TWO parameters (drive + heterogeneity) to match BOTH the mean shift and
      the dispersion reduction (0.38 → 0.24).
"""
from __future__ import annotations

import sys
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from scipy import optimize, stats

sys.path.insert(0, str(Path(__file__).resolve().parent.parent / "src"))
import mpoa as M

# Izhikevich RS (E) constants
C, KK0, VR, VPEAK, CRESET = 100.0, 0.7, -60.0, 35.0, -50.0
A0, D0 = 0.03, 15.0
DT, T, TRANS = 0.1, 1800.0, 400.0
F0 = 0.14


def sim_pop(I_ext, Delta_vt, sigma, vt0=-40.0, d_adapt=D0, kk=KK0, N=1200, seed=0):
    """Independent noisy Izhikevich neurons -> per-neuron firing rate (Hz)."""
    rng = np.random.default_rng(seed)
    vt = np.clip(vt0 + Delta_vt * rng.standard_normal(N), VR + 5, VPEAK - 8)
    v = VR + 5 * rng.random(N)
    u = np.zeros(N)
    nsteps, t0 = int(T / DT), int(TRANS / DT)
    cnt = np.zeros(N); sq = np.sqrt(DT)
    for step in range(nsteps):
        v += DT / C * (kk * (v - VR) * (v - vt) - u + I_ext) + sigma * sq * rng.standard_normal(N)
        u += DT * A0 * (-u)
        v = np.minimum(v, VPEAK + 5)
        sp = v >= VPEAK
        if sp.any():
            v[sp] = CRESET; u[sp] += d_adapt
            if step >= t0:
                cnt[sp] += 1
    return cnt / ((T - TRANS) / 1000.0)


def dist_stats(rate):
    pos = rate[rate > 0]
    r = pos[pos > F0 * pos.mean()]
    return dict(mean=r.mean(), logsd=np.log10(r).std(ddof=1))


def boot_logsd_se(rate, B=1500, seed=3):
    rng = np.random.RandomState(seed)
    pos = rate[rate > 0]
    inc = np.log10(pos[pos > F0 * pos.mean()])
    if len(inc) < 3:
        return np.nan
    return float(np.std([np.std(rng.choice(inc, len(inc), replace=True), ddof=1)
                         for _ in range(B)], ddof=1))


def logsd_of(**kw):
    return dist_stats(sim_pop(seed=1, **kw))["logsd"]


def mean_of(**kw):
    return dist_stats(sim_pop(seed=1, **kw))["mean"]


def main():
    cm = M.cell_metrics()
    t = cm[(cm.tag == "tagged") & (cm.celltype == "vglut2")]
    d_ctrl, d_crs = t[t.condition == "ctrl"].rate_hz.values, t[t.condition == "CRS"].rate_hz.values
    tgt_c_mean, tgt_c_lsd = d_ctrl.mean(), np.log10(d_ctrl).std(ddof=1)
    tgt_s_mean, tgt_s_lsd = d_crs.mean(), np.log10(d_crs).std(ddof=1)
    print(f"DATA: ctrl {tgt_c_mean:.2f} Hz / logSD {tgt_c_lsd:.3f} ; "
          f"CRS {tgt_s_mean:.2f} Hz / logSD {tgt_s_lsd:.3f}")

    # ---- calibrate ctrl: (I_ext, Δ_vt, σ) -> match mean & dispersion ----
    def resid(p):
        Ie, Dv, sg = p
        s = dist_stats(sim_pop(Ie, Dv, sg, seed=1))
        return [s["mean"] / tgt_c_mean - 1, (s["logsd"] - tgt_c_lsd) / tgt_c_lsd]
    sol = optimize.least_squares(resid, x0=[70.0, 3.0, 2.5],
                                 bounds=([55, 0.5, 0.5], [130, 16, 7]),
                                 diff_step=0.08, max_nfev=40)
    Ie_c, Dv_c, sg_c = sol.x
    sc = dist_stats(sim_pop(Ie_c, Dv_c, sg_c, seed=1))
    print(f"ctrl fit: I_ext={Ie_c:.1f} pA, Δ(v_t)={Dv_c:.2f} mV, σ={sg_c:.2f} "
          f"-> {sc['mean']:.2f} Hz, logSD {sc['logsd']:.3f}")

    R = tgt_s_mean  # CRS target rate

    # ---- (1) single-parameter routes to the CRS rate ----
    Ie_drive = optimize.brentq(lambda x: mean_of(I_ext=x, Delta_vt=Dv_c, sigma=sg_c) - R,
                               Ie_c, 400, xtol=0.5)
    vt_thr = optimize.brentq(lambda x: mean_of(I_ext=Ie_c, Delta_vt=Dv_c, sigma=sg_c, vt0=x) - R,
                             -40, -54, xtol=0.05)
    Dv_het = optimize.brentq(lambda x: mean_of(I_ext=Ie_c, Delta_vt=x, sigma=sg_c) - R,
                             Dv_c, 60, xtol=0.1)
    # adaptation: raising rate means REDUCING d; may not reach the CRS rate
    r_dmin = mean_of(I_ext=Ie_c, Delta_vt=Dv_c, sigma=sg_c, d_adapt=0.0)
    adapt_reaches = r_dmin >= R
    d_fit = (optimize.brentq(lambda x: mean_of(I_ext=Ie_c, Delta_vt=Dv_c, sigma=sg_c, d_adapt=x) - R,
                             0.0, D0, xtol=0.1) if adapt_reaches else 0.0)

    # ---- (2) two-parameter fit: (I_ext, Δ_vt) -> match mean AND dispersion ----
    def jresid(p):
        Ie, Dv = p
        s = dist_stats(sim_pop(Ie, Dv, sg_c, seed=1))
        return [s["mean"] / R - 1, (s["logsd"] - tgt_s_lsd) / tgt_s_lsd]
    jsol = optimize.least_squares(jresid, x0=[Ie_drive * 0.9, Dv_c * 1.8],
                                  bounds=([Ie_c, Dv_c * 0.5], [400, 45]),
                                  diff_step=0.06, max_nfev=32)
    Ie_j, Dv_j = jsol.x

    # ---- assemble conditions ----
    # cohesive seaborn-"deep" palette (the grey/red DATA bars belong to the same family)
    specs = [
        ("DATA ctrl", None, M.COND_COLOR["ctrl"], 3.0),
        ("model ctrl", dict(I_ext=Ie_c, Delta_vt=Dv_c, sigma=sg_c), "#4C72B0", 1.0),
        ("DATA CRS", None, M.COND_COLOR["CRS"], 3.0),
        ("drive ↑", dict(I_ext=Ie_drive, Delta_vt=Dv_c, sigma=sg_c), "#DD8452", 1.0),
        ("threshold ↓", dict(I_ext=Ie_c, Delta_vt=Dv_c, sigma=sg_c, vt0=vt_thr), "#937860", 1.0),
        ("hetero ↑", dict(I_ext=Ie_c, Delta_vt=Dv_het, sigma=sg_c), "#8172B3", 1.0),
        ("adaptation ↓", dict(I_ext=Ie_c, Delta_vt=Dv_c, sigma=sg_c, d_adapt=d_fit), "#64B5CD", 1.0),
        ("JOINT  drive+Δ", dict(I_ext=Ie_j, Delta_vt=Dv_j, sigma=sg_c), "#55A868", 1.0),
    ]
    rows = []
    for name, kw, col, elw in specs:
        if kw is None:
            arr = d_ctrl if name == "DATA ctrl" else d_crs
        else:
            arr = sim_pop(seed=1, **kw)
        s = dist_stats(arr)
        rows.append(dict(cond=name, mean=s["mean"], logsd=s["logsd"],
                         logsd_se=boot_logsd_se(arr), color=col, elw=elw))
    D = pd.DataFrame(rows)
    print("\n" + D[["cond", "mean", "logsd", "logsd_se"]].to_string(
        index=False, float_format=lambda x: f"{x:.3f}"))
    note = (f"single knobs -> CRS rate: drive I_ext {Ie_c:.0f}->{Ie_drive:.0f} pA; "
            f"threshold v_t -40->{vt_thr:.1f} mV; heterogeneity Δ {Dv_c:.1f}->{Dv_het:.1f} mV; "
            f"adaptation d 15->{d_fit:.0f} ({'reaches' if adapt_reaches else f'max {r_dmin:.1f} Hz'}).\n"
            f"JOINT fit: I_ext={Ie_j:.0f} pA + Δ(v_t)={Dv_j:.1f} mV -> "
            f"{D[D.cond.str.startswith('JOINT')].iloc[0]['mean']:.1f} Hz, "
            f"logSD {D[D.cond.str.startswith('JOINT')].iloc[0]['logsd']:.3f} "
            f"(data CRS {tgt_s_mean:.1f} Hz / {tgt_s_lsd:.3f}).")
    print("\n" + note)
    (M.RESDIR / "19_izhikevich_combination.txt").write_text(
        D.to_string(index=False) + "\n\n" + note + "\n")

    # ---- layout: ctrl group | gap | CRS group ----
    order = list(D.cond)
    GAP_AT = 2
    xpos = [i + (1 if i >= GAP_AT else 0) for i in range(len(order))]
    short = {c: c.replace("  ", "\n").replace(" drive+Δ", "\ndrive+Δ").replace(" ↑", "\n↑").replace(" ↓", "\n↓") for c in order}

    def draw_bars(ax, valcol, err=None, ref=None, ctrl_ref=None):
        for i, (_, r) in enumerate(D.iterrows()):
            ax.bar(xpos[i], r[valcol], color=r["color"], edgecolor="k", linewidth=r["elw"],
                   yerr=(r[err] if err else None), capsize=5, error_kw=dict(lw=1.6))
        if ref is not None:              # data CRS (red)
            ax.axhline(ref, color=M.COND_COLOR["CRS"], ls="--", lw=2.5)
        if ctrl_ref is not None:         # data ctrl (black)
            ax.axhline(ctrl_ref, color="k", ls="--", lw=2.5)
        ax.set_xticks(xpos); ax.set_xticklabels([short[c] for c in order], fontsize=13)

    # main: rate + dispersion
    fig, (axR, axD) = plt.subplots(1, 2, figsize=(21, 6.6))
    draw_bars(axR, "mean", ref=tgt_s_mean, ctrl_ref=tgt_c_mean)
    axR.set_ylabel("mean firing\nrate (Hz)")
    draw_bars(axD, "logsd", err="logsd_se", ref=tgt_s_lsd, ctrl_ref=tgt_c_lsd)
    axD.set_ylabel("across-cell\nlog-SD")
    fig.suptitle("Izhikevich: single-parameter routes to the CRS rate vs a two-parameter fit",
                 fontsize=22, fontweight="bold")
    fig.tight_layout(rect=(0, 0, 1, 0.95))
    M.savefig(fig, "19_izhikevich_combination")
    plt.close(fig)

    # standalone dispersion (slide)
    fig, ax = plt.subplots(figsize=(13.5, 6.5))
    draw_bars(ax, "logsd", err="logsd_se", ref=tgt_s_lsd, ctrl_ref=tgt_c_lsd)
    ax.set_ylabel("across-cell\nlog-SD")
    fig.tight_layout()
    M.savefig(fig, "19_dispersion_izhikevich")
    plt.close(fig)


if __name__ == "__main__":
    main()
