"""18 — Izhikevich version of the 09 perturbation experiment.

09_rate_distributions was a MEAN-FIELD (quenched) calculation with QIF neurons:
each cell's rate = sqrt(eta + J*r*)/pi for a Lorentzian draw of eta. Here we repeat
the same experiment — calibrate a ctrl operating point, then raise the firing rate by
three single perturbations (external drive, E-E coupling, threshold heterogeneity) —
but in the sparse balanced E-I IZHIKEVICH spiking network (src/ei_net.py), which is
fluctuation-driven (physiological rate distributions) and supports coupling natively.

For each perturbation we tune its magnitude toward the CRS mean rate (best fit any
single knob can manage) and read out how it changes the MEAN and the VARIANCE of the
across-cell firing-rate distribution. None is required to match the data exactly.
"""
import sys
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent.parent / "src"))
import mpoa as M
import ei_net as EI

NE = EI.NE
DUR = (EI.T - EI.TRANS) / 1000.0
FLOOR = 0.3   # Hz inclusion floor


def mod(base, **kw):
    p = {k: (v.copy() if isinstance(v, np.ndarray) else v) for k, v in base.items()}
    for k, v in kw.items():
        p[k] = v
    return p


def with_iextE(base, val):
    q = mod(base)
    q["Iext"] = base["Iext"].copy()
    q["Iext"][:NE] = val
    return q


def rates(p, seed=0):
    rec = EI.simulate(p, seed=seed)
    r = rec["spkE"] / DUR
    return r, rec["runaway"]


def summarize(r):
    a = r[r > FLOOR]
    return dict(mean=a.mean(), sd=a.std(ddof=1), logsd=np.log10(a).std(ddof=1),
                frac=len(a) / len(r))


def tune(make_p, grid, target, seed=0):
    """Pick the grid value whose E mean rate is closest to `target` (skip runaways)."""
    best = None
    for g in grid:
        r, ra = rates(make_p(g), seed)
        m = r[r > FLOOR].mean() if not ra else np.inf
        err = abs(m - target) if np.isfinite(m) else 1e9
        print(f"    {g:8.2f} -> {m:6.2f} Hz" + ("  (runaway)" if ra else ""))
        if best is None or err < best[0]:
            best = (err, g, r, ra)
    return best[1], best[2]


def main():
    cm = M.cell_metrics()
    t = cm[(cm.tag == "tagged") & (cm.celltype == "vglut2")]
    d_ctrl = t[t.condition == "ctrl"].rate_hz.values
    d_crs = t[t.condition == "CRS"].rate_hz.values
    tgt_c, tgt_s = d_ctrl.mean(), d_crs.mean()
    tgt_logsd = np.log10(d_ctrl).std(ddof=1)
    base = EI.default_params()

    # calibrate ctrl jointly on mean rate AND across-cell dispersion (so most cells
    # are active, like the data; otherwise drive just switches silent cells on)
    print("calibrate ctrl (Iext_E, Delta_vt) to match data ctrl mean & dispersion:")
    best = None
    for dvt in [0.8, 1.2, 1.6, 2.0]:
        for iE in np.linspace(64, 84, 6):
            p = with_iextE(mod(base, Delta_vt=dvt), iE)
            r, ra = rates(p)
            if ra:
                continue
            s = summarize(r)
            cost = abs(s["mean"] - tgt_c) / tgt_c + abs(s["logsd"] - tgt_logsd) / tgt_logsd
            if best is None or cost < best[0]:
                best = (cost, dvt, iE, r, s)
    _, dvt0, iE0, r_ctrl, s0 = best
    ctrl = with_iextE(mod(base, Delta_vt=dvt0), iE0)
    print(f"  ctrl Delta_vt={dvt0}, Iext_E={iE0:.1f} -> mean {s0['mean']:.2f} Hz "
          f"(data {tgt_c:.2f}), logSD {s0['logsd']:.3f} (data {tgt_logsd:.3f}), "
          f"frac_active {s0['frac']:.2f}")

    # --- three single perturbations, each tuned toward the CRS mean rate ---
    print("drive (Iext_E) toward CRS:")
    iE1, _ = tune(lambda v: with_iextE(ctrl, v), np.linspace(iE0 + 8, iE0 + 70, 7), tgt_s)
    print("E-E coupling (W_EE) toward CRS:")
    wEE, _ = tune(lambda s: mod(ctrl, W_EE=base["W_EE"] * s),
                  np.array([1.1, 1.2, 1.3, 1.4, 1.45, 1.5]), tgt_s)
    print("threshold heterogeneity (Delta_vt) toward CRS:")
    dvt, _ = tune(lambda d: mod(ctrl, Delta_vt=d),
                  np.array([dvt0 + 2, dvt0 + 4, dvt0 + 6, dvt0 + 9, dvt0 + 13, dvt0 + 18]), tgt_s)

    # pool many neurons across seeds (same regime, different draws) for smooth histograms
    N_SEEDS = 8
    finals = [("ctrl (baseline)", ctrl, "#555555"),
              ("drive ↑", with_iextE(ctrl, iE1), M.COND_COLOR["CRS"]),
              ("E-E coupling ↑", mod(ctrl, W_EE=base["W_EE"] * wEE), "#55A868"),
              ("heterogeneity ↑", mod(ctrl, Delta_vt=dvt), "#8888CC")]

    def pooled(p):
        out = [r for sd in range(N_SEEDS) for r, ra in [rates(p, seed=sd)] if not ra]
        return np.concatenate(out)

    conds = [(name, pooled(p), col) for name, p, col in finals]
    print(f"\npooled {N_SEEDS} seeds -> ~{len(conds[0][1])} neurons/condition")

    lines = [f"{'condition':18s}  mean(Hz)   SD(Hz)   logSD   frac_active",
             f"{'DATA ctrl':18s}  {tgt_c:7.2f}  {d_ctrl.std(ddof=1):6.2f}  "
             f"{np.log10(d_ctrl).std(ddof=1):6.3f}",
             f"{'DATA CRS':18s}  {tgt_s:7.2f}  {d_crs.std(ddof=1):6.2f}  "
             f"{np.log10(d_crs).std(ddof=1):6.3f}"]
    stats = {}
    for name, r, _ in conds:
        s = summarize(r); stats[name] = s
        lines.append(f"{name:18s}  {s['mean']:7.2f}  {s['sd']:6.2f}  {s['logsd']:6.3f}  {s['frac']:.2f}")
    txt = "\n".join(lines)
    print("\n" + txt)
    (M.RESDIR / "18_izh_perturbation_distributions.txt").write_text(txt + "\n")

    # ===================== figure =====================
    fig, (axA, axB) = plt.subplots(1, 2, figsize=(20, 7))

    # (A) rate distributions — histogram over the pooled neurons. Rates are dithered
    # by ±half a spike count to remove the finite-window quantisation comb at low rates.
    rng_d = np.random.RandomState(0)
    bins = np.logspace(np.log10(FLOOR), np.log10(80), 40)
    cen = np.sqrt(bins[:-1] * bins[1:])
    hmax = 0.0
    for name, r, col in conds:
        rd = r + (rng_d.rand(len(r)) - 0.5) / DUR
        h, _ = np.histogram(rd[rd > FLOOR], bins=bins)
        h = h / h.sum()
        hmax = max(hmax, h.max())
        axA.step(cen, h, where="mid", color=col, lw=2.5, label=name)
    axA.plot(d_ctrl, np.full(len(d_ctrl), -0.05 * hmax), "o", color=M.COND_COLOR["ctrl"],
             mec="k", ms=10, label="data ctrl", clip_on=False, zorder=5)
    axA.plot(d_crs, np.full(len(d_crs), -0.11 * hmax), "o", color=M.COND_COLOR["CRS"],
             mec="k", ms=10, label="data CRS", clip_on=False, zorder=5)
    axA.axhline(0, color="0.7", lw=0.8)
    axA.set_xscale("log"); axA.set_xlabel("firing rate (Hz)")
    axA.set_xlim(0.2, 160)
    axA.set_ylabel("probability")
    axA.set_ylim(-0.15 * hmax, hmax * 1.5)
    axA.legend(frameon=False, fontsize=16, loc="upper left", ncol=2)

    # (B) mean vs variance trajectory
    for name, r, col in conds:
        s = stats[name]
        axB.scatter(s["mean"], s["sd"], s=220, color=col, edgecolors="k", zorder=4, label=name)
    b = stats["ctrl (baseline)"]
    for name, r, col in conds[1:]:
        s = stats[name]
        axB.annotate("", xy=(s["mean"], s["sd"]), xytext=(b["mean"], b["sd"]),
                     arrowprops=dict(arrowstyle="->", color=col, lw=2.2))
    axB.scatter(tgt_c, d_ctrl.std(ddof=1), marker="X", s=240, color=M.COND_COLOR["ctrl"],
                edgecolors="k", zorder=5, label="data ctrl")
    axB.scatter(tgt_s, d_crs.std(ddof=1), marker="X", s=240, color=M.COND_COLOR["CRS"],
                edgecolors="k", zorder=5, label="data CRS")
    axB.set_xlabel("mean firing rate (Hz)")
    axB.set_ylabel("across-cell SD of rate (Hz)")
    axB.legend(frameon=False, fontsize=15)

    fig.suptitle("Izhikevich E-I network: drive / coupling / heterogeneity move the rate "
                 "distribution's mean and variance differently", fontsize=22, fontweight="bold")
    fig.tight_layout(rect=(0, 0, 1, 0.95))
    M.savefig(fig, "18_izh_perturbation_distributions")
    plt.close(fig)


if __name__ == "__main__":
    main()
