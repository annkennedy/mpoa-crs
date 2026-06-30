# Handoff notes — MPOA chronic-restraint-stress spiking analysis

*A self-contained summary for a fresh Claude/analyst session. Full running log is
in `lab_notebook.md`; this file is the executive version.*

---

## 1. The dataset (what's on disk)

Four ~60 s extracellular recordings (in `sample_data/`) from mouse **MPOA**
(medial preoptic area), 16-ch optrode, Open Ephys. A clean **2 × 2 design, one
animal per cell**:

| file | cell type (line) | condition | animal |
|------|------------------|-----------|--------|
| `vglut2_ctrl_GZ047.csv` | Vglut2 (excitatory) | ctrl | GZ047 |
| `vglut2_CRS_GZ112.csv`  | Vglut2 (excitatory) | CRS  | GZ112 |
| `vgat_ctrl_GZ083.csv`   | Vgat (inhibitory)   | ctrl | GZ083 |
| `vgat_CRS_GZ096.csv`    | Vgat (inhibitory)   | CRS  | GZ096 |

- CSV columns: `cell_id, time_s, tag`; one row per spike, `time_s ∈ [0,60]`.
- Each file = **20 units**: 10 `tagged` + 10 `nontagged`.
- **`tagged` = optogenetically identified Cre+ cell** (Ai27/ChR2, 3 ms LED pulse) —
  i.e. the genuine Vglut2+ or Vgat+ neurons. `nontagged` = simultaneously recorded
  neighbours. **The clean cell-type contrast lives in the tagged population.**
- CRS = chronic restraint stress, 3 wk daily 2 h body restraint, applied before
  recording. There is **no stimulus/trial structure** — these are spontaneous,
  roughly stationary 60 s blocks. The LED-pulse times themselves are **not** in the
  CSVs (only the resulting tag label).

### ⚠️ The one caveat that governs everything
**n = 1 animal per group.** The 10–20 cells per file are pseudoreplicates. All
p-values are cell-level → inflated; a "stress effect" cannot be separated from an
"animal effect." Everything below is **exploratory / effect-size**, not population
inference. Top priority for real conclusions: **more animals** + a mixed-effects
model with a random effect of animal.

---

## 2. Headline findings

1. **Stress raises excitatory firing rate ~4×; inhibitory is unchanged.**
   Tagged Vglut2: 3.1 → 12.9 Hz (×4.2, MWU p=0.001). Tagged Vgat: 6.5 → 5.4 Hz
   (n.s.). It's a **cross-over**: under ctrl Vgat > Vglut2; under CRS Vglut2 > Vgat.
   → a stress-induced **shift toward excitation** in MPOA.
2. **The "burstiness" increase is NOT real — it's a rate artifact.** Burst fraction
   (ISI<10 ms) rose 4× in Vglut2, but excess-over-Poisson ≈0 (p=0.57),
   rate-matched-by-thinning difference vanishes (p=0.31), and CV/LV≈1. Trains are
   **Poisson-like**. (An earlier "burst-driven" claim was retracted.)
3. **No population-level change.** Pairwise spike-count correlations ≈0 at both 100
   and 500 ms bins, unchanged by CRS. Participation-ratio dimensionality is
   near-maximal (PR/N ≈ 0.97–0.99 @100 ms) in every group. Units behave as
   **near-independent channels**; there is no low-dimensional shared "stress mode".
4. **The rate increase significantly narrows the across-cell dispersion**
   (log-SD 0.38→0.24; **Levene p=0.010**, bootstrap SD-ratio **0.63, 95% CI
   [0.33, 0.96]** — excludes 1). This is *not* noise: cells move up and off the rate
   floor onto a *compressive* part of the f–I — and (see §3) it is a **second,
   independent signature of weak recurrent coupling**, because only weak coupling
   reproduces the narrowing under a drive increase (tight balance preserves it).

**One-line takeaway:** CRS produces a clean, selective **increase in Vglut2 firing
rate** with no change in spike-timing regularity, synchrony, or dimensionality.

---

## 3. Mechanistic interpretation (mean-field modelling)

Framework: **Gast, Solla & Kennedy** heterogeneous mean-field model — all-to-all
Izhikevich/QIF neurons with a Lorentzian distribution of spike thresholds (width Δ).
Rate set by mean drive *I*, mean threshold *v̄θ*, heterogeneity *Δ*, coupling *J*,
adaptation *κ*. Refs: *Phys Rev E* 107:024306 (2023) / arXiv:2209.03501; *PNAS*
121(3):e2311885121 (2024).

We fit the QIF/θ network to the Vglut2 **ctrl** distribution, then raised the rate
×3.85 by each single knob and compared secondary stats (`analysis/09`):

- **Heterogeneity Δ↑ → RULED OUT**: it *broadens* the across-cell dispersion; the
  data *narrowed*.
- **Drive (I↑ / v̄θ↓) and global coupling J↑ → both fit, and are nearly degenerate**
  because in the mean field J enters as `+J·r` (self-generated drive). So the
  correlation/dimensionality data **cannot separate feedforward drive from *global*
  recurrence** — they only exclude *structured/sparse* recurrence (which would add
  correlations, absent here) and reduced heterogeneity (which would add synchrony).
- Reaching the full ×3.85 gain by coupling alone needs J near a synchronisation/
  saturation instability the data show no sign of.

**Best-supported mechanism:** an increase in **effective excitatory drive** to
Vglut2 cells, **in a weakly-coupled / fluctuation-driven regime** — most
parsimoniously **feedforward input and/or intrinsic-excitability plasticity** (lowered
threshold), both well-precedented chronic-stress effects — rather than recurrent
rewiring, a heterogeneity change, or adaptation. Vgat being unchanged localises it to
the excitatory population. This single account reproduces **every** measured feature at
once: the ×3.85 rate, the **significant** dispersion narrowing (off the compressive
single-neuron f–I, visible only because coupling is weak), flat correlations /
dimensionality / oscillation, and preserved Poisson-like irregularity. Strong recurrent
coupling is now excluded **twice over** — by the flat correlations *and* by the
dispersion narrowing.

This was stress-tested two further ways:
- **E–I Izhikevich parameter sweep (§12):** a full effect table of how 11 parameter
  tweaks move 6 dynamical signatures. The data's *flat* correlations/dimensionality/
  oscillation rule out every synchrony-inducing route (↑coupling, ↓heterogeneity);
  drive/threshold is the only rate-raising knob that leaves them flat. Drive≈threshold
  degeneracy reconfirmed; many routes raise rate but scatter across the other axes
  (so rate alone never pins a mechanism).
- **Izhikevich fit to the data (§13):** the steeper f-I reaches the ctrl across-cell
  dispersion (logSD 0.36; QIF capped 0.31), and a single drive↑ reproduces the CRS
  rate ×3.8 and the dispersion narrowing (0.36→0.19; data 0.38→0.24). Caveat it
  surfaced: pure DC drive *over-regularises* firing (CV↓) while the data stay Poisson
  across the 4× rate rise — so the drive must arrive as **scaled fluctuations**
  (balanced/recurrent input), not a silent DC step, even though pairwise corr stays ~0.
- **Coupled balanced E–I fit + dispersion-as-coupling-readout (§14–15):** fitting the
  *coupled* network resolves the §13 caveat — recurrent/noise-driven fluctuations scale
  with rate, so **drive↑ keeps CV≈0.8** at the CRS rate. Testing every rate-raising knob
  from the §12 table, only **drive↑ / threshold↓** reach the CRS rate in a controlled
  way (the E–E-coupling and disinhibition routes synchronise/run away first; the
  intrinsic routes are too weak). Crucially, the **significant dispersion narrowing pins
  coupling strength**: under drive↑, the SD-ratio falls from **0.84 (tight coupling,
  preserves dispersion) → 0.69 (weak coupling)**, matching the data's **0.63 only in the
  weak-coupling regime**, while the state stays asynchronous (corr/osc flat) and
  irregular (CV≈1). So the narrowing is a **second, independent line of evidence for weak
  recurrent coupling**, converging with the flat pairwise correlations.
- **Bifurcation analysis — GSK Izhikevich mean-field (§17):** built the Gast–Solla–Kennedy
  Izhikevich mean-field (the analytic sibling of `ei_net`, same RS/FS params) and traced
  bifurcations via fixed-point eigenvalues. From the weak-coupling baseline, **drive↑
  raises the rate with no bifurcation** (ctrl→CRS stays asynchronous), while **E–E coupling↑
  crosses a saddle-node into a bistable up-state** — the only nearby bifurcation. Reduced
  heterogeneity *widens* that bistable region (GSK's homogeneity→synchrony result);
  disinhibition shifts its onset earlier. So **recurrent coupling sets the dynamical
  regime and drive is orthogonal to it**: CRS moves the system *along* the drive axis,
  parallel to and away from every bifurcation boundary — the geometric reason a 4× rate
  rise leaves synchrony / dimensionality / oscillation / regularity unchanged.

---

## 4. Repo map & how to run

```
uv-managed env at ~/.venvs/zhang-mpoa-crs  (off-project: /media/storage has no symlinks)
./run.sh python analysis/NN_*.py            # wrapper sets UV_PROJECT_ENVIRONMENT
```

- `src/mpoa.py` — dataset registry, loaders, spike-train metrics, `savefig` (PDF+PNG).
- `analysis/01_overview.py` — QC table, 2×2 raster grid, population-rate strips.
- `analysis/02_firing_rates.py` — per-cell rates, ctrl-vs-CRS & cell-type stats, interaction.
- `analysis/03_spike_train_stats.py` — CV/LV/Fano/burst, ISI distributions (prob/log-bin).
- `analysis/04_population.py` — 100 ms correlations, matrices, population coupling.
- `analysis/06_burst_vs_rate.py` — burst-is-rate-artifact controls (Poisson, thinning).
- `analysis/07_corr500_dimensionality.py` — 500 ms correlations + participation-ratio dim.
- `analysis/08_rate_mechanism.py` — shift-vs-broaden + adaptation-proxy discriminators.
- `analysis/09_meanfield_fit.py` — QIF/θ network fit + single-knob mechanism test.
- `src/ei_net.py` — sparse balanced E–I Izhikevich engine (shared by 12/14/15);
  external-noise option so irregularity is independent of coupling strength.
- `analysis/12_izhikevich_EI_sweep.py` — effect table: 11 tweaks × 6 dynamical signatures.
- `analysis/13_izhikevich_fit.py` — independent noisy-Izhikevich fit (steeper f-I; CV caveat).
- `analysis/14_coupled_fit.py` — coupled E–I fit; tests every rate-raising knob (reachability).
- `analysis/15_dispersion_coupling.py` — the significant SD narrowing pins coupling = weak.
- `analysis/16_model_summary.py` — **summary figures**: `16a` data constraints,
  `16b` 3-gate mechanism screen, `16c` one-panel storyboard of the whole fitting arc.
- `src/meanfield_izh.py` — **GSK Izhikevich mean-field** (Lorentzian-ansatz reduction;
  RS-E/FS-I params matched to `ei_net`). `src/meanfield.py` is the earlier MPR/QIF version
  (kept for reference; superseded — QIF lacks the compressive f–I and adaptation).
- `analysis/17_bifurcation.py` — **bifurcation analysis**: `17a` 1-param diagrams
  (drive = no bifurcation; E–E coupling = saddle-node → bistable), `17b` 2-param regime
  maps (coupling×drive, coupling×heterogeneity, coupling×inhibition), `17c` modulation
  compass. (Regime grids cached in `results/17_grids.npz`; rerun with `--recompute`.)
- Figures (PDF+PNG) in `figures/`; metric tables / stat dumps in `results/`;
  full narrative in `lab_notebook.md`.
- (`05_summary.py` makes the compact 2×2 interaction panels.)

Conventions: filled markers / black = tagged, open / grey = nontagged; blue = ctrl,
red = CRS; orange = vglut2, green = vgat.

---

## 5. Open threads / next steps

- **More animals** → proper mixed model (the binding constraint).
- The near-perfect independence (zero corr, full dimensionality, Poisson) is
  striking — if these are *real* recordings rather than simulated trains, that
  itself is the most surprising feature and worth verifying against raw data.
- Build a **sparse balanced E–I network** to make feedforward-vs-recurrent
  distinguishable (the global mean-field can't).
- Pull the actual **LED-pulse times** to QC optotagging latency/reliability.
- Fine-timescale E→I cross-correlograms (±50 ms) for monosynaptic coupling.
