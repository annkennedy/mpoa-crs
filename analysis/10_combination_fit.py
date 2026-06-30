"""10 — Can a COMBINATION of knobs fit the CRS data better than any single one?

Tests the user's hypothesis: increased heterogeneity (Δ↑) combined with a
drive/coupling change. Recall (script 09) that in the mean field J enters as +J·r,
so 'coupling↑' ≡ 'effective drive↑'; the two identifiable axes for these statistics
are EFFECTIVE DRIVE (η̄) and HETEROGENEITY (Δ). We:
  (1) jointly fit (η̄, Δ) to match BOTH the CRS mean rate AND across-cell log-SD;
  (2) evaluate the two named combos (Δ↑+drive↓ ; Δ↑+coupling↑);
  (3) confirm correlations/dimensionality at the joint fit;
and discuss the identifiability/over-fitting caveat (corr & PR are ~flat across all
asynchronous manipulations, so only 2 scalars actually constrain the fit).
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

F0 = 0.14


# --- core model pieces (shared with 09) ------------------------------------
def mft_rate(eta_bar, Delta, J):
    def g(r):
        return (Delta / (2 * np.pi * r)) ** 2 + eta_bar + J * r - (np.pi * r) ** 2
    hi = 50.0
    while g(hi) > 0:
        hi *= 2
    return optimize.brentq(g, 1e-9, hi, xtol=1e-12)


def quenched_rates(eta_bar, Delta, J, N=6000, seed=0):
    rng = np.random.RandomState(seed)
    eta = eta_bar + Delta * np.tan(np.pi * (rng.rand(N) - 0.5))
    rstar = mft_rate(eta_bar, Delta, J) if J != 0 else 0.0
    return np.sqrt(np.clip(eta + J * rstar, 0, None)) / np.pi


def dist_stats(rates_hz):
    pos = rates_hz[rates_hz > 0]
    floor = F0 * pos.mean()
    r = pos[pos > floor]
    return dict(mean=r.mean(), logsd=np.log10(r).std(ddof=1), frac=len(r) / len(rates_hz))


def boot_logsd_se(rates_hz, B=2000, seed=0):
    """Bootstrap SE of the across-cell log-SD (resampling cells)."""
    rng = np.random.RandomState(seed)
    pos = rates_hz[rates_hz > 0]
    if len(pos) < 3:
        return np.nan
    inc = np.log10(pos[pos > F0 * pos.mean()])
    if len(inc) < 3:
        return np.nan
    return float(np.std([np.std(rng.choice(inc, len(inc), replace=True), ddof=1)
                         for _ in range(B)], ddof=1))


def simulate(eta_bar, Delta, J, N=700, T=700.0, dt=0.01, tau_s=1.0,
             transient=150.0, bin_w=2.0, seed=0):
    rng = np.random.RandomState(seed)
    eta = np.clip(eta_bar + Delta * np.tan(np.pi * (rng.rand(N) - 0.5)),
                  eta_bar - 200 * Delta, eta_bar + 200 * Delta)
    theta = 2 * np.pi * rng.rand(N) - np.pi
    s = 0.0
    nsteps, t0 = int(T / dt), int(transient / dt)
    nbins = int((T - transient) / bin_w)
    binned = np.zeros((N, nbins))
    for step in range(nsteps):
        theta += dt * ((1 - np.cos(theta)) + (1 + np.cos(theta)) * (eta + J * s))
        spiked = theta >= np.pi
        theta[spiked] -= 2 * np.pi
        s += dt * (-s + spiked.sum() / (N * dt)) / tau_s
        if step >= t0:
            b = int((step - t0) * dt / bin_w)
            if b < nbins:
                binned[spiked, b] += 1
    return binned


def corr_and_pr(binned, n_sample=20, n_reps=150, seed=0):
    rng = np.random.RandomState(seed)
    active = np.where(binned.std(axis=1) > 0)[0]
    if len(active) < 2:
        return np.nan, np.nan
    cs, prs = [], []
    for _ in range(n_reps):
        idx = rng.choice(active, size=min(n_sample, len(active)), replace=False)
        C = np.corrcoef(binned[idx])
        e = np.linalg.eigvalsh(C); e = e[e > 1e-10]
        prs.append(e.sum() ** 2 / (e ** 2).sum() / len(idx))
        cs.append(C[np.triu_indices_from(C, 1)].mean())
    return float(np.mean(cs)), float(np.mean(prs))


def main() -> None:
    cm = M.cell_metrics()
    t = cm[(cm.tag == "tagged") & (cm.celltype == "vglut2")]
    d_ctrl, d_crs = t[t.condition == "ctrl"].rate_hz.values, t[t.condition == "CRS"].rate_hz.values
    s_dctrl, s_dcrs = dist_stats(d_ctrl), dist_stats(d_crs)
    tgt_mean, tgt_logsd = s_dcrs["mean"], s_dcrs["logsd"]

    # calibrate ctrl exactly as in script 09
    ETA_C = 1.0
    Delta_C = float(optimize.minimize_scalar(
        lambda D: (dist_stats(quenched_rates(ETA_C, D, 0, seed=1))["logsd"] - s_dctrl["logsd"]) ** 2,
        bounds=(0.1, 6.0), method="bounded").x)
    k = s_dctrl["mean"] / dist_stats(quenched_rates(ETA_C, Delta_C, 0, seed=1))["mean"]

    def stats_of(eta, Delta, J=0.0, seed=1):
        s = dist_stats(quenched_rates(eta, Delta, J, seed=seed))
        return s["mean"] * k, s["logsd"], s["frac"]

    # ---- (1) JOINT fit of (eta, Delta) to match (mean, logSD) ---------
    def resid(p):
        eta, Delta = np.exp(p)                       # positivity via log-params
        m, ls, _ = stats_of(eta, Delta)
        return [m / tgt_mean - 1.0, (ls - tgt_logsd) / tgt_logsd]
    sol = optimize.least_squares(resid, x0=np.log([20.0, 8.0]),
                                 bounds=(np.log([0.05, 0.2]), np.log([500, 300])))
    eta_fit, Delta_fit = np.exp(sol.x)

    # single-knob references (from 09's logic)
    eta_drive = optimize.brentq(lambda e: stats_of(e, Delta_C)[0] - tgt_mean, ETA_C, 500, xtol=1e-3)
    Delta_het = optimize.brentq(lambda D: stats_of(ETA_C, D)[0] - tgt_mean, Delta_C, 1e5, xtol=1e-1)
    J_couple = optimize.brentq(lambda J: stats_of(ETA_C, Delta_C, J)[0] - tgt_mean, 0.0, 50.0, xtol=1e-4)

    # ---- (2) the two NAMED combos -------------------------------------
    # (a) Δ↑ + drive↓ (eta below ctrl): can it even reach the rate? find Δ at eta=0.4
    eta_lo = 0.4
    try:
        D_combo_a = optimize.brentq(lambda D: stats_of(eta_lo, D)[0] - tgt_mean, Delta_C, 1e5, xtol=1e-1)
        combo_a = (eta_lo, D_combo_a)
    except ValueError:
        combo_a = (eta_lo, np.nan)
    # (b) Δ↑ + coupling↑  ==  Δ↑ + effective-drive↑  ==  the joint fit
    combo_b = (eta_fit, Delta_fit)

    # ---- assemble conditions & measure corr/PR via sim ----------------
    conds = {
        "model ctrl":          (ETA_C, Delta_C, 0.0),
        "drive only":          (eta_drive, Delta_C, 0.0),
        "hetero only":         (ETA_C, Delta_het, 0.0),
        "coupling only":       (ETA_C, Delta_C, J_couple),
        "Δ↑ + drive↓ (a)":     (combo_a[0], combo_a[1], 0.0),
        "JOINT fit  Δ↑+drive↑":(eta_fit, Delta_fit, 0.0),
    }
    rows = [dict(condition="DATA ctrl", mean_hz=s_dctrl["mean"], logsd=s_dctrl["logsd"],
                 logsd_se=boot_logsd_se(d_ctrl), mean_corr=0.0, pr_norm=0.99, eta=np.nan, Delta=np.nan),
            dict(condition="DATA CRS", mean_hz=s_dcrs["mean"], logsd=s_dcrs["logsd"],
                 logsd_se=boot_logsd_se(d_crs), mean_corr=-0.005, pr_norm=0.93, eta=np.nan, Delta=np.nan)]
    for name, (e, D, J) in conds.items():
        m, ls, fr = stats_of(e, D, J)
        se = boot_logsd_se(quenched_rates(e, D, J, seed=7))
        mc, pr = corr_and_pr(simulate(e, D, J, seed=3))
        rows.append(dict(condition=name, mean_hz=m, logsd=ls, logsd_se=se, mean_corr=mc,
                         pr_norm=pr, eta=e, Delta=D, frac_active=fr))
    R = pd.DataFrame(rows)
    cols = ["condition", "mean_hz", "logsd", "mean_corr", "pr_norm", "eta", "Delta"]
    print(R[cols].to_string(index=False, float_format=lambda x: f"{x:.3f}"))
    R.to_csv(M.RESDIR / "10_combination_fit.csv", index=False)

    note = (
        f"Targets (data CRS): mean {tgt_mean:.2f} Hz, log-SD {tgt_logsd:.3f}.\n"
        f"Calibrated ctrl: eta_bar={ETA_C}, Delta={Delta_C:.2f}.\n"
        f"JOINT fit: eta {ETA_C}->{eta_fit:.1f} (drive/coupling↑) AND Delta {Delta_C:.2f}->{Delta_fit:.2f} "
        f"(heterogeneity↑) -> mean {stats_of(eta_fit,Delta_fit)[0]:.2f} Hz, logSD {stats_of(eta_fit,Delta_fit)[1]:.3f} "
        f"(hits BOTH).\n"
        f"Combo (a) Δ↑+drive↓ (eta={eta_lo}): needs Delta={combo_a[1]:.0f}, logSD="
        f"{stats_of(*combo_a)[1]:.3f} -> too broad vs data {tgt_logsd:.2f}; reducing drive forces huge "
        f"Delta and over-broadens.\n"
        "INTERPRETATION: a combination DOES fit both rate and dispersion better than any single knob "
        "-- specifically effective DRIVE↑ (rate) + a MODEST heterogeneity↑ (restores the dispersion that "
        "pure drive over-narrows). But this is the user's combo (b) (Δ↑ + coupling↑ ≡ Δ↑ + drive↑), NOT "
        "(a): REDUCING drive fights the 4x rate rise and forces an over-broad distribution.\n"
        "CAVEAT: corr & PR/N are ~flat across ALL asynchronous manipulations, so only 2 scalars (rate, "
        "log-SD) constrain the fit; 2 free knobs match 2 scalars trivially. With n=1 animal and a noisy "
        "10-cell log-SD whose ctrl value (0.38) the model can't even reach (ceiling ~0.30), the data do "
        "NOT require a heterogeneity change -- they only require effective drive↑. The combination is "
        "ALLOWED and fits marginally better, not DEMANDED.")
    print("\n" + note)
    (M.RESDIR / "10_combination_fit.txt").write_text(R[cols].to_string(index=False) + "\n\n" + note + "\n")

    # ===== figure: (eta, Delta) fit landscape + scorecard ==============
    fig = plt.figure(figsize=(20.25, 7.02))
    gs = fig.add_gridspec(1, 3, width_ratios=[1.2, 1, 1])

    # (A) contour landscape
    axA = fig.add_subplot(gs[0, 0])
    egrid = np.logspace(np.log10(0.3), np.log10(400), 60)
    dgrid = np.logspace(np.log10(0.3), np.log10(300), 60)
    EE, DD = np.meshgrid(egrid, dgrid)
    Mrate = np.zeros_like(EE); Mls = np.zeros_like(EE)
    for i in range(EE.shape[0]):
        for j in range(EE.shape[1]):
            m, ls, _ = stats_of(EE[i, j], DD[i, j])
            Mrate[i, j], Mls[i, j] = m, ls
    c1 = axA.contour(EE, DD, Mrate, levels=[tgt_mean], colors=M.COND_COLOR["CRS"], linewidths=2)
    c2 = axA.contour(EE, DD, Mls, levels=[tgt_logsd], colors="#1f6fb0", linewidths=2, linestyles="--")
    axA.clabel(c1, fmt=lambda v: f"rate={tgt_mean:.0f}Hz", fontsize=16)
    axA.clabel(c2, fmt=lambda v: f"logSD={tgt_logsd:.2f}", fontsize=16)
    pts = {"ctrl": (ETA_C, Delta_C, "o", "0.2"),
           "drive only": (eta_drive, Delta_C, "s", M.COND_COLOR["CRS"]),
           "hetero only": (ETA_C, Delta_het, "^", "#8888CC"),
           "JOINT fit": (eta_fit, Delta_fit, "*", "#2ca02c")}
    for lab, (e, D, mk, c) in pts.items():
        axA.scatter([e], [D], marker=mk, s=160 if mk == "*" else 80, color=c,
                    edgecolors="k", zorder=5, label=lab)
    axA.set_xscale("log"); axA.set_yscale("log")
    axA.set_xlabel("effective drive  η̄  (drive / coupling)")
    axA.set_ylabel("heterogeneity  Δ")
    axA.set_title("Fit landscape: the joint solution sits where\nrate (red) and log-SD (blue) targets cross",
                  fontweight="bold", fontsize=20)
    axA.legend(frameon=False, fontsize=16, loc="lower right")

    # (B,C) scorecard: log-SD and rate fold
    order = ["DATA ctrl", "model ctrl", "DATA CRS", "drive only", "hetero only", "coupling only",
             "JOINT fit  Δ↑+drive↑"]
    colmap = {"DATA ctrl": M.COND_COLOR["ctrl"], "DATA CRS": M.COND_COLOR["CRS"],
              "model ctrl": "#4C72B0", "drive only": "#DD8452",
              "hetero only": "#8888CC", "coupling only": "#17a2b8",
              "JOINT fit  Δ↑+drive↑": "#2ca02c"}
    short = {c: c.replace("  ", "\n").replace(" + ", "\n+").replace(" only", "\nonly") for c in order}
    GAP_AT = 2   # blank x-slot between the ctrl group (DATA+model) and the CRS bars
    xpos = [i + (1 if i >= GAP_AT else 0) for i in range(len(order))]
    # DATA bars get a thicker edge stroke than the model bars
    edge_lw = {c: (3.0 if c.startswith("DATA") else 1.0) for c in order}
    axB = fig.add_subplot(gs[0, 1])
    for i, c in enumerate(order):
        axB.bar(xpos[i], R[R.condition == c]["logsd"].iloc[0], color=colmap[c], edgecolor="k",
                linewidth=edge_lw[c],
                yerr=R[R.condition == c]["logsd_se"].iloc[0], capsize=4, error_kw=dict(lw=1.5))
    axB.axhline(tgt_logsd, color=M.COND_COLOR["CRS"], ls="--", lw=1.2, label="data CRS")
    axB.set_xticks(xpos); axB.set_xticklabels([short[c] for c in order], fontsize=14)
    axB.set_ylabel("across-cell log-SD"); axB.set_title("Dispersion", fontweight="bold")
    axB.legend(frameon=False, fontsize=16)

    axC = fig.add_subplot(gs[0, 2])
    for i, c in enumerate(order):
        axC.bar(xpos[i], R[R.condition == c]["mean_hz"].iloc[0], color=colmap[c], edgecolor="k",
                linewidth=edge_lw[c])
    axC.axhline(tgt_mean, color=M.COND_COLOR["CRS"], ls="--", lw=1.2, label="data CRS")
    axC.set_xticks(xpos); axC.set_xticklabels([short[c] for c in order], fontsize=14)
    axC.set_ylabel("mean rate (Hz)"); axC.set_title("Rate", fontweight="bold")
    axC.legend(frameon=False, fontsize=16)

    fig.suptitle("Combination fit: effective drive↑ + heterogeneity↑ hits both rate and dispersion",
                 fontsize=24, fontweight="bold")
    fig.tight_layout(rect=(0, 0, 1, 0.95))
    M.savefig(fig, "10_combination_fit")
    plt.close(fig)

    # standalone: middle panel (dispersion) cleaned up for slides
    fig, ax = plt.subplots(figsize=(13, 6.5))
    for i, c in enumerate(order):
        ax.bar(xpos[i], R[R.condition == c]["logsd"].iloc[0], color=colmap[c], edgecolor="k",
               linewidth=edge_lw[c],
               yerr=R[R.condition == c]["logsd_se"].iloc[0], capsize=5, error_kw=dict(lw=1.8))
    ax.axhline(tgt_logsd, color=M.COND_COLOR["CRS"], ls="--", lw=2.5, label="data CRS")
    ax.set_xticks(xpos)
    ax.set_xticklabels([short[c] for c in order], fontsize=14)
    ax.set_ylabel("across-cell\nlog-SD")
    ax.legend(frameon=False, loc="upper right")
    fig.tight_layout()
    M.savefig(fig, "10_dispersion_combination")
    plt.close(fig)


if __name__ == "__main__":
    main()
