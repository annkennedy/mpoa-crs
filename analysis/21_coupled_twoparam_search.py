"""21 — Which TWO-parameter changes match both the CRS mean and the dispersion drop,
        in the coupled E-I Izhikevich network?

§20 showed drive+heterogeneity floors at log-SD≈0.34 (recurrent fluctuations set a
floor). Here we try other pairs: since the floor is set by recurrence, the pairs
that can reach the data's 0.24 should be the ones that WEAKEN the recurrent
fluctuations (reduce coupling / add noise / rebalance E-I), not just cut
heterogeneity. Each pair is fit to (mean 13.4 Hz, log-SD 0.24); we report the
achieved dispersion, the pairwise correlation, and the DIRECTION each parameter had
to move. Baseline reused from §20's calibration.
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


def cp(p):
    return {k: (v.copy() if isinstance(v, np.ndarray) else v) for k, v in p.items()}


def set_field(p, key, val):
    q = cp(p); q[key] = val; return q


def set_E(p, key, val):
    q = cp(p); q[key] = p[key].copy(); q[key][:EI.NE] = val; return q


def baseline_params(IeE=52.2, Dv=5.63, sig=2.24):   # from §20 calibration
    p = EI.default_params()
    p["Iext"] = np.r_[np.full(EI.NE, IeE), np.full(EI.NI, 40.0)]
    p["Delta_vt"] = Dv
    p["sigma_ext"] = sig
    return p


def run(p, seed=0):
    rec = EI.simulate(p, seed=seed)
    return EI.measure(rec), rec["spkE"] / DUR


def boot_logsd_se(rate, B=1000, seed=3):
    rng = np.random.RandomState(seed)
    pos = rate[rate > 0]
    inc = np.log10(pos[pos > EI.F0 * pos.mean()])
    if len(inc) < 3:
        return np.nan
    return float(np.std([np.std(rng.choice(inc, len(inc), replace=True), ddof=1)
                         for _ in range(B)], ddof=1))


def main():
    cm = M.cell_metrics()
    t = cm[(cm.tag == "tagged") & (cm.celltype == "vglut2")]
    d_ctrl, d_crs = t[t.condition == "ctrl"].rate_hz.values, t[t.condition == "CRS"].rate_hz.values
    TGT_M, TGT_L = d_crs.mean(), np.log10(d_crs).std(ddof=1)
    d_ctrl_l = np.log10(d_ctrl).std(ddof=1)

    base = baseline_params()
    W_EE0, W_IE0, W_II0, sig0, Dv0 = base["W_EE"], base["W_IE"], base["W_II"], base["sigma_ext"], base["Delta_vt"]
    IeE0 = base["Iext"][0]
    mb, rb = run(base)
    print(f"baseline: rate {mb['rateE']:.2f} Hz, logSD {mb['logsd']:.3f}, corr {mb['corrE']:+.3f}")

    # each pair: build(x,y) -> params ; x0 ; bounds ; a describe(x,y) -> direction string
    def inhib(p, s):
        q = cp(p); q["W_IE"] = W_IE0 * s; q["W_II"] = W_II0 * s; return q

    pairs = {
        "drive + Δ↓ (het)":
            (lambda x, y: set_field(set_E(base, "Iext", x), "Delta_vt", y),
             [90, Dv0 * 0.4], ([IeE0, 0.3], [200, Dv0 * 3]),
             lambda x, y: f"I_ext {IeE0:.0f}→{x:.0f}, Δ {Dv0:.1f}→{y:.1f}"),
        "drive + coupling↓ (W_EE)":
            (lambda x, y: set_field(set_E(base, "Iext", x), "W_EE", W_EE0 * y),
             [90, 0.5], ([IeE0, 0.05], [220, 1.3]),
             lambda x, y: f"I_ext {IeE0:.0f}→{x:.0f}, W_EE ×{y:.2f}"),
        "drive + inhibition↑ (W_IE,II)":
            (lambda x, y: inhib(set_E(base, "Iext", x), y),
             [140, 1.6], ([IeE0, 0.6], [320, 3.5]),
             lambda x, y: f"I_ext {IeE0:.0f}→{x:.0f}, inhib ×{y:.2f}"),
        "drive + noise↑ (σ)":
            (lambda x, y: set_field(set_E(base, "Iext", x), "sigma_ext", y),
             [90, sig0 * 2], ([IeE0, sig0], [200, 12]),
             lambda x, y: f"I_ext {IeE0:.0f}→{x:.0f}, σ {sig0:.1f}→{y:.1f}"),
        "coupling↑ + inhibition↑":
            (lambda x, y: inhib(set_field(base, "W_EE", W_EE0 * x), y),
             [1.4, 1.4], ([1.0, 0.8], [2.2, 3.5]),
             lambda x, y: f"W_EE ×{x:.2f}, inhib ×{y:.2f}"),
    }

    rows = [dict(cond="DATA ctrl", logsd=d_ctrl_l, logsd_se=boot_logsd_se(d_ctrl),
                 mean=d_ctrl.mean(), corr=0.0, color=M.COND_COLOR["ctrl"], elw=3.0, note=""),
            dict(cond="DATA CRS", logsd=TGT_L, logsd_se=boot_logsd_se(d_crs),
                 mean=TGT_M, corr=0.0, color=M.COND_COLOR["CRS"], elw=3.0, note=""),
            dict(cond="model ctrl", logsd=mb["logsd"], logsd_se=boot_logsd_se(rb),
                 mean=mb["rateE"], corr=mb["corrE"], color="#4C72B0", elw=1.0, note="")]
    palette = ["#DD8452", "#55A868", "#8172B3", "#64B5CD", "#CCB974"]
    for (name, (build, x0, bnds, desc)), col in zip(pairs.items(), palette):
        def res(p):
            m, _ = run(build(*p))
            return [9, 9] if m["runaway"] else [m["rateE"] / TGT_M - 1, (m["logsd"] - TGT_L) / TGT_L]
        s = optimize.least_squares(res, x0=x0, bounds=bnds, diff_step=0.1, max_nfev=22)
        m, r = run(build(*s.x))
        rows.append(dict(cond=name, logsd=m["logsd"], logsd_se=boot_logsd_se(r),
                         mean=m["rateE"], corr=m["corrE"], color=col, elw=1.0, note=desc(*s.x)))
        print(f"{name:30s} -> {m['rateE']:5.1f} Hz, logSD {m['logsd']:.3f} "
              f"(tgt {TGT_L:.2f}), corr {m['corrE']:+.3f}  [{desc(*s.x)}]")
    D = pd.DataFrame(rows)
    (M.RESDIR / "21_coupled_twoparam_search.txt").write_text(
        D[["cond", "mean", "logsd", "corr", "note"]].to_string(index=False) + "\n")

    # ---- figure: achieved dispersion per two-parameter combination ----
    order = list(D.cond)
    xpos = [i + (1 if i >= 3 else 0) for i in range(len(order))]
    short = {c: c.replace(" + ", "\n+ ").replace(" (", "\n(") for c in order}
    fig, ax = plt.subplots(figsize=(16, 7))
    for i, (_, r) in enumerate(D.iterrows()):
        ax.bar(xpos[i], r["logsd"], color=r["color"], edgecolor="k", linewidth=r["elw"],
               yerr=r["logsd_se"], capsize=5, error_kw=dict(lw=1.6))
    ax.axhline(TGT_L, color=M.COND_COLOR["CRS"], ls="--", lw=2.5)     # data CRS (red)
    ax.axhline(d_ctrl_l, color="k", ls="--", lw=2.5)                  # data ctrl (black)
    ax.set_xticks(xpos); ax.set_xticklabels([short[c] for c in order], fontsize=13)
    ax.set_ylabel("across-cell\nlog-SD")
    ax.set_title("Coupled E–I Izhikevich: which two-parameter change reaches the CRS "
                 "dispersion?\n(all fit to mean 13.4 Hz; bar = achieved log-SD)",
                 fontsize=18, fontweight="bold")
    fig.tight_layout()
    M.savefig(fig, "21_coupled_twoparam_search")
    plt.close(fig)


if __name__ == "__main__":
    main()
