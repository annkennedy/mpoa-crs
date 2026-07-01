"""20 — The fig-10 experiment in the COUPLED E-I Izhikevich network (§19 with recurrence).

Unlike §19 (uncoupled), here E-E coupling W_EE is a real parameter. Substrate:
sparse balanced E-I Izhikevich network (src/ei_net.py) with background noise so the
ctrl baseline is mostly-active and fluctuation-driven (matching the data; avoids the
§18 silent-cell artifact where drive spuriously broadens).

Calibrate the E population to Vglut2 ctrl (mean 3.5 Hz, across-cell log-SD 0.38,
CV≈Poisson, asynchronous). Then raise the rate to the CRS level (×3.85) with EACH
single parameter — drive, threshold, heterogeneity, E-E COUPLING, adaptation — and
read out dispersion AND pairwise correlation. Finally fit two parameters to match
both the mean and the dispersion. Expectation: only feedforward drive (± a Δ tweak)
narrows dispersion while staying asynchronous; E-E coupling raises correlations and
approaches a synchronisation/runaway instability.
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
R_TARGET = None   # set from data


def cp(p):
    return {k: (v.copy() if isinstance(v, np.ndarray) else v) for k, v in p.items()}


def set_field(p, key, val):
    q = cp(p); q[key] = val; return q


def set_E(p, key, val):
    q = cp(p); q[key] = p[key].copy(); q[key][:EI.NE] = val; return q


def ctrl_params(IeE, Dv, sig):
    p = EI.default_params()
    p["Iext"] = np.r_[np.full(EI.NE, IeE), np.full(EI.NI, 40.0)]
    p["Delta_vt"] = Dv
    p["sigma_ext"] = sig
    return p


def run(p, seed=0):
    rec = EI.simulate(p, seed=seed)
    m = EI.measure(rec)
    rates = rec["spkE"] / DUR
    return m, rates


def rateE(p):
    m, _ = run(p)
    return 1e3 if m["runaway"] else m["rateE"]


def boot_logsd_se(rate, B=1200, seed=3):
    rng = np.random.RandomState(seed)
    pos = rate[rate > 0]
    inc = np.log10(pos[pos > EI.F0 * pos.mean()])
    if len(inc) < 3:
        return np.nan
    return float(np.std([np.std(rng.choice(inc, len(inc), replace=True), ddof=1)
                         for _ in range(B)], ddof=1))


def main():
    global R_TARGET
    cm = M.cell_metrics()
    t = cm[(cm.tag == "tagged") & (cm.celltype == "vglut2")]
    d_ctrl, d_crs = t[t.condition == "ctrl"].rate_hz.values, t[t.condition == "CRS"].rate_hz.values
    tgt_c_mean, tgt_c_lsd = d_ctrl.mean(), np.log10(d_ctrl).std(ddof=1)
    tgt_s_mean, tgt_s_lsd = d_crs.mean(), np.log10(d_crs).std(ddof=1)
    R_TARGET = tgt_s_mean
    print(f"DATA: ctrl {tgt_c_mean:.2f} Hz / logSD {tgt_c_lsd:.3f} ; "
          f"CRS {tgt_s_mean:.2f} Hz / logSD {tgt_s_lsd:.3f}")

    # ---- calibrate ctrl: (I_ext_E, Δ_vt, σ) -> (mean, dispersion, CV) ----
    def resid(x):
        m, r = run(ctrl_params(*x))
        if m["runaway"]:
            return [9, 9, 9]
        return [m["rateE"] / tgt_c_mean - 1, (m["logsd"] - tgt_c_lsd) / tgt_c_lsd,
                (m["cvisi"] - 0.95) / 0.95]
    sol = optimize.least_squares(resid, x0=[55.0, 2.0, 3.0],
                                 bounds=([38, 0.5, 0.5], [100, 10, 8]),
                                 diff_step=0.1, max_nfev=26)
    Ie_c, Dv_c, sg_c = sol.x
    ctrl = ctrl_params(Ie_c, Dv_c, sg_c)
    mc, rc = run(ctrl)
    print(f"ctrl fit: I_ext_E={Ie_c:.1f} pA, Δ(v_t)={Dv_c:.2f} mV, σ={sg_c:.2f} -> "
          f"rate {mc['rateE']:.2f}, logSD {mc['logsd']:.3f}, CV {mc['cvisi']:.2f}, "
          f"corr {mc['corrE']:+.3f}, frac_active {np.mean(rc > 0.5):.2f}")
    W0 = ctrl["W_EE"]

    # ---- single-parameter routes to the CRS rate (robust grid: closest non-runaway) ----
    def tune(fn, grid):
        best = None
        for x in grid:
            r = rateE(fn(x))
            if r < 500 and (best is None or abs(r - R_TARGET) < abs(best[1] - R_TARGET)):
                best = (float(x), r)
        return best if best else (float(grid[0]), np.nan)
    Ie_drive, r_drive = tune(lambda x: set_E(ctrl, "Iext", x), np.linspace(Ie_c + 5, 175, 11))
    vt_thr, r_thr = tune(lambda x: set_E(ctrl, "vt0", x), np.linspace(-41, -58, 11))
    Dv_het, r_het = tune(lambda x: set_field(ctrl, "Delta_vt", x), np.linspace(Dv_c + 1, 45, 11))
    coup_sc, r_coup = tune(lambda s: set_field(ctrl, "W_EE", W0 * s), np.linspace(1.05, 1.6, 12))
    W_coup = W0 * coup_sc
    d_adapt, r_adapt = tune(lambda x: set_E(ctrl, "d", x), np.linspace(0.0, ctrl["d"][0], 7))
    reach = {"drive": r_drive, "threshold": r_thr, "hetero": r_het,
             "coupling": r_coup, "adaptation": r_adapt}

    # ---- two-parameter fit: (I_ext_E, Δ_vt) -> match mean AND dispersion ----
    # drive preserves dispersion here, so narrowing needs LOWER heterogeneity -> start Δ low.
    def jres(x):
        IeE, Dv = x
        m, _ = run(set_field(set_E(ctrl, "Iext", IeE), "Delta_vt", Dv))
        if m["runaway"]:
            return [9, 9]
        return [m["rateE"] / R_TARGET - 1, (m["logsd"] - tgt_s_lsd) / tgt_s_lsd]
    jsol = optimize.least_squares(jres, x0=[Ie_drive, Dv_c * 0.5],
                                  bounds=([Ie_c, max(0.3, Dv_c * 0.1)], [190, Dv_c * 3]),
                                  diff_step=0.1, max_nfev=30)
    Ie_j, Dv_j = jsol.x

    # ---- assemble conditions (seaborn-deep palette) ----
    specs = [
        ("DATA ctrl", None, M.COND_COLOR["ctrl"], 3.0),
        ("model ctrl", ctrl, "#4C72B0", 1.0),
        ("DATA CRS", None, M.COND_COLOR["CRS"], 3.0),
        ("drive ↑", set_E(ctrl, "Iext", Ie_drive), "#DD8452", 1.0),
        ("threshold ↓", set_E(ctrl, "vt0", vt_thr), "#937860", 1.0),
        ("hetero ↑", set_field(ctrl, "Delta_vt", Dv_het), "#8172B3", 1.0),
        ("E–E coupling ↑", set_field(ctrl, "W_EE", W_coup), "#CCB974", 1.0),
        ("adaptation ↓", set_E(ctrl, "d", d_adapt), "#64B5CD", 1.0),
        ("JOINT  drive+Δ", set_field(set_E(ctrl, "Iext", Ie_j), "Delta_vt", Dv_j), "#55A868", 1.0),
    ]
    rows = []
    for name, p, col, elw in specs:
        if p is None:
            arr = d_ctrl if name == "DATA ctrl" else d_crs
            mean, lsd, corr, osc = arr.mean(), np.log10(arr).std(ddof=1), 0.0, np.nan
        else:
            m, arr = run(p)
            mean, lsd, corr, osc = m["rateE"], m["logsd"], m["corrE"], m["osc"]
        rows.append(dict(cond=name, mean=mean, logsd=lsd, logsd_se=boot_logsd_se(arr),
                         corr=corr, osc=osc, color=col, elw=elw))
    D = pd.DataFrame(rows)
    print("\n" + D[["cond", "mean", "logsd", "logsd_se", "corr", "osc"]].to_string(
        index=False, float_format=lambda x: f"{x:.3f}"))
    note = (f"single knobs -> CRS rate ({R_TARGET:.1f} Hz), achieved rate in []: "
            f"drive I_ext {Ie_c:.0f}->{Ie_drive:.0f} pA [{r_drive:.1f}]; "
            f"threshold v_t -40->{vt_thr:.1f} mV [{r_thr:.1f}]; "
            f"heterogeneity Δ {Dv_c:.1f}->{Dv_het:.1f} mV [{r_het:.1f}]; "
            f"E-E coupling W_EE ×{coup_sc:.2f} [{r_coup:.1f}]; "
            f"adaptation d ->{d_adapt:.0f} [{r_adapt:.1f}].\n"
            f"JOINT: I_ext={Ie_j:.0f} pA + Δ={Dv_j:.1f} mV -> "
            f"{D[D.cond.str.startswith('JOINT')].iloc[0]['mean']:.1f} Hz, "
            f"logSD {D[D.cond.str.startswith('JOINT')].iloc[0]['logsd']:.3f} "
            f"(data CRS {tgt_s_mean:.1f} / {tgt_s_lsd:.3f}).")
    print("\n" + note)
    (M.RESDIR / "20_coupled_izhikevich_combination.txt").write_text(
        D.to_string(index=False) + "\n\n" + note + "\n")

    # ---- layout & figure ----
    order = list(D.cond)
    xpos = [i + (1 if i >= 2 else 0) for i in range(len(order))]
    short = {c: c.replace("  ", "\n").replace(" drive+Δ", "\ndrive+Δ").replace("–E ", "–E\n")
             .replace(" ↑", "\n↑").replace(" ↓", "\n↓") for c in order}

    def draw(ax, valcol, err=None, ref=None, ctrl_ref=None):
        for i, (_, r) in enumerate(D.iterrows()):
            ax.bar(xpos[i], r[valcol], color=r["color"], edgecolor="k", linewidth=r["elw"],
                   yerr=(r[err] if err else None), capsize=5, error_kw=dict(lw=1.6))
        if ref is not None:              # data CRS (red)
            ax.axhline(ref, color=M.COND_COLOR["CRS"], ls="--", lw=2.5)
        if ctrl_ref is not None:         # data ctrl (black)
            ax.axhline(ctrl_ref, color="k", ls="--", lw=2.5)
        ax.set_xticks(xpos); ax.set_xticklabels([short[c] for c in order], fontsize=12)

    fig, axes = plt.subplots(1, 3, figsize=(30, 6.8))
    draw(axes[0], "mean", ref=tgt_s_mean, ctrl_ref=tgt_c_mean); axes[0].set_ylabel("mean firing\nrate (Hz)")
    draw(axes[1], "logsd", err="logsd_se", ref=tgt_s_lsd, ctrl_ref=tgt_c_lsd); axes[1].set_ylabel("across-cell\nlog-SD")
    draw(axes[2], "corr", ref=0.0); axes[2].set_ylabel("mean pairwise\ncorr (E)")
    fig.suptitle("Coupled E–I Izhikevich: single-parameter routes to the CRS rate (incl. E–E coupling) "
                 "vs a two-parameter fit", fontsize=22, fontweight="bold")
    fig.tight_layout(rect=(0, 0, 1, 0.95))
    M.savefig(fig, "20_coupled_izhikevich_combination")
    plt.close(fig)

    fig, ax = plt.subplots(figsize=(15, 6.5))
    draw(ax, "logsd", err="logsd_se", ref=tgt_s_lsd, ctrl_ref=tgt_c_lsd)
    ax.set_ylabel("across-cell\nlog-SD")
    fig.tight_layout()
    M.savefig(fig, "20_dispersion_coupled_izh")
    plt.close(fig)


if __name__ == "__main__":
    main()
