"""06 — Is vglut2-CRS bursting real, or just a consequence of higher rate?

Two rate-controls:
  (A) per-cell observed burst fraction vs the Poisson prediction 1-exp(-lambda*theta)
  (B) rate-matched thinning: randomly down-sample every cell to a common rate,
      then recompute burst fraction (no Poisson assumption).
Corroborated by CV(ISI) / LV, which are (approximately) rate-invariant.
"""
from __future__ import annotations

import sys
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
from scipy import stats

sys.path.insert(0, str(Path(__file__).resolve().parent.parent / "src"))
import mpoa as M

THETA = 0.01          # burst threshold, 10 ms
N_THIN = 300          # thinning repeats
SEED = 7


def main() -> None:
    rng = np.random.RandomState(SEED)

    # ---- gather tagged cells with spike times ------------------------
    cells = []
    for ds in M.DATASETS:
        df = M.load(ds)
        for cid, g in df[df.tag == "tagged"].groupby("cell_id"):
            t = np.sort(g.time_s.to_numpy())
            lam = len(t) / M.DURATION_S
            cells.append(dict(group=ds.label, celltype=ds.celltype,
                              condition=ds.condition, cell_id=cid, t=t,
                              rate=lam,
                              obs_bf=M.burst_fraction(t, THETA),
                              exp_bf=1 - np.exp(-lam * THETA),
                              cv=M.cv_isi(t), lv=M.lv(t)))
    import pandas as pd
    C = pd.DataFrame(cells)
    C["excess_bf"] = C.obs_bf - C.exp_bf           # bursting beyond Poisson

    # ============ (A) observed vs Poisson-expected ====================
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(17.55, 7.16))
    lim = 0.16
    ax1.plot([0, lim], [0, lim], "k--", lw=1, label="Poisson (obs = expected)")
    for ct in ["vglut2", "vgat"]:
        for cond in ["ctrl", "CRS"]:
            s = C[(C.celltype == ct) & (C.condition == cond)]
            mk = "o" if ct == "vglut2" else "^"
            ax1.scatter(s.exp_bf, s.obs_bf, marker=mk, s=55,
                        color=M.COND_COLOR[cond], edgecolors="k", linewidths=0.5,
                        alpha=0.9, label=f"{ct} {cond}")
    ax1.set_xlabel("Poisson-expected burst fraction  (1 − e^(−λ·10ms))")
    ax1.set_ylabel("observed burst fraction (ISI < 10 ms)")
    ax1.set_title("Observed vs rate-predicted bursting\n(on the dashed line ⇒ fully explained by rate)",
                  fontweight="bold")
    ax1.legend(frameon=False, fontsize=16)
    ax1.set_xlim(0, lim); ax1.set_ylim(0, lim); ax1.set_aspect("equal")

    # excess (obs - expected) per group
    rng2 = np.random.RandomState(1)
    for i, lbl in enumerate(M.ORDER):
        v = C[C.group == lbl].excess_bf
        jit = (rng2.rand(len(v)) - 0.5) * 0.2
        ax2.scatter(np.full(len(v), i) + jit, v, s=45,
                    marker=M.CELLTYPE_MARKER[lbl.split()[0]],
                    color=M.COND_COLOR[lbl.split()[1]], edgecolors="k", linewidths=0.4)
        ax2.hlines(v.median(), i - 0.2, i + 0.2, color="k", lw=2.2)
    ax2.axhline(0, color="0.5", ls=":", lw=1.2)
    ax2.set_xticks(range(len(M.ORDER)))
    ax2.set_xticklabels([l.replace(" ", "\n") for l in M.ORDER])
    ax2.set_ylabel("excess burst fraction (observed − Poisson)")
    ax2.set_title("Bursting beyond the Poisson rate prediction\n(≈0 ⇒ no genuine bursting)",
                  fontweight="bold")
    fig.tight_layout()
    M.savefig(fig, "06_burst_vs_rate")
    plt.close(fig)

    # ============ (B) rate-matched thinning ===========================
    # thin every cell to the lowest tagged rate so all are comparable
    target = C.rate.min()
    print(f"Rate-matched thinning target = {target:.3f} Hz "
          f"({N_THIN} reps); matches all tagged cells to the quietest cell.\n")
    thinned_bf = []
    for _, row in C.iterrows():
        p = target / row.rate                      # keep-probability (<=1)
        vals = []
        for _ in range(N_THIN):
            keep = rng.rand(len(row.t)) < p
            tt = row.t[keep]
            vals.append(M.burst_fraction(tt, THETA))
        thinned_bf.append(np.nanmean(vals))
    C["thinned_bf"] = thinned_bf

    # ---- report ------------------------------------------------------
    lines = []
    def block(title): lines.append("\n" + title)
    block("Per-group medians (tagged):  rate | obs_bf | exp_bf(Poisson) | excess | thinned_bf | CV | LV")
    for lbl in M.ORDER:
        s = C[C.group == lbl]
        lines.append(f"  {lbl:12s}  {s.rate.median():6.2f} | {s.obs_bf.median():.3f} | "
                     f"{s.exp_bf.median():.3f} | {s.excess_bf.median():+.3f} | "
                     f"{s.thinned_bf.median():.3f} | {s.cv.median():.2f} | {s.lv.median():.2f}")

    block("vglut2 ctrl vs CRS (Mann-Whitney, tagged):")
    for metric, name in [("obs_bf", "observed burst frac"),
                         ("excess_bf", "EXCESS over Poisson"),
                         ("thinned_bf", "rate-MATCHED burst frac"),
                         ("cv", "CV(ISI)"), ("lv", "LV")]:
        a = C[(C.celltype == "vglut2") & (C.condition == "ctrl")][metric]
        b = C[(C.celltype == "vglut2") & (C.condition == "CRS")][metric]
        U, p = stats.mannwhitneyu(a, b, alternative="two-sided")
        lines.append(f"  {name:24s}: ctrl {a.median():.3f}  CRS {b.median():.3f}  p={p:.4f}")

    txt = "\n".join(lines)
    print(txt)
    (M.RESDIR / "06_burst_vs_rate.txt").write_text(txt + "\n")
    C.drop(columns="t").to_csv(M.RESDIR / "06_burst_vs_rate_percell.csv", index=False)

    # ---- thinned burst fraction figure -------------------------------
    fig, ax = plt.subplots(figsize=(9.45, 6.75))
    rng3 = np.random.RandomState(3)
    for i, lbl in enumerate(M.ORDER):
        v = C[C.group == lbl].thinned_bf
        jit = (rng3.rand(len(v)) - 0.5) * 0.2
        ax.scatter(np.full(len(v), i) + jit, v, s=45,
                   marker=M.CELLTYPE_MARKER[lbl.split()[0]],
                   color=M.COND_COLOR[lbl.split()[1]], edgecolors="k", linewidths=0.4)
        ax.hlines(v.median(), i - 0.2, i + 0.2, color="k", lw=2.2)
    ax.set_xticks(range(len(M.ORDER)))
    ax.set_xticklabels([l.replace(" ", "\n") for l in M.ORDER])
    ax.set_ylabel(f"burst fraction after thinning to {target:.1f} Hz")
    ax.set_title("Rate-matched burst fraction\n(differences gone ⇒ bursting was a rate effect)",
                 fontweight="bold")
    fig.tight_layout()
    M.savefig(fig, "06_burst_rate_matched")
    plt.close(fig)


if __name__ == "__main__":
    main()
