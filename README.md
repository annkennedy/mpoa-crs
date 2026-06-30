# MPOA spiking under chronic restraint stress

Analysis of single-unit recordings from mouse medial preoptic area (MPOA) under
control and chronic restraint stress (CRS), in genetically identified excitatory
(Vglut2) and inhibitory (Vgat) neurons, with mean-field and spiking-network
models of the result.

## Data

Four ~60 s recordings in `sample_data/`, one per cell of a 2×2 design
(cell type × condition):

| file (in `sample_data/`) | line | condition | animal |
|------|------|-----------|--------|
| `vglut2_ctrl_GZ047.csv` | Vglut2-Cre::Ai27 (excitatory) | ctrl | GZ047 |
| `vglut2_CRS_GZ112.csv`  | Vglut2-Cre::Ai27 (excitatory) | CRS  | GZ112 |
| `vgat_ctrl_GZ083.csv`   | Vgat-Cre::Ai27 (inhibitory)   | ctrl | GZ083 |
| `vgat_CRS_GZ096.csv`    | Vgat-Cre::Ai27 (inhibitory)   | CRS  | GZ096 |

Each CSV has columns `cell_id, time_s, tag`, one row per spike. Each file holds
20 units: 10 `tagged` (optogenetically identified Cre+ cells, i.e. the actual
Vglut2+ or Vgat+ neurons, found with a 3 ms LED pulse) and 10 `nontagged`
neighbours recorded at the same time. The recordings are spontaneous activity
with no stimulus or trial structure. Per-file metadata is in the matching
`*_metadata.json`.

n = 1 animal per group. Cells within a file are pseudoreplicates, so all
statistics are cell-level and exploratory; they cannot separate a stress effect
from an animal effect.

## Findings

- CRS raises Vglut2 (excitatory) firing rate about 4× (3.1 → 12.9 Hz, p=0.001).
  Vgat (inhibitory) rate is unchanged. The cell-type ordering flips between
  conditions (Vgat > Vglut2 in ctrl; Vglut2 > Vgat in CRS).
- The accompanying rise in short-ISI "burst fraction" is a consequence of the
  higher rate, not extra bursting: the excess over a rate-matched Poisson process
  is ~0, and the difference disappears after thinning to a common rate.
- Pairwise spike-count correlations are ~0 and dimensionality (participation
  ratio) is near-maximal in every group. Neither changes with CRS.
- The across-cell rate distribution narrows (log-SD 0.38 → 0.24; Levene p=0.01;
  bootstrap SD-ratio 0.63, 95% CI [0.33, 0.96]).
- Modelling (QIF and Izhikevich mean-field, a sparse E-I spiking network, and a
  bifurcation analysis) reproduces the result with an increase in excitatory
  drive to Vglut2 cells in a weakly-coupled, fluctuation-driven regime. A
  heterogeneity change and strong recurrent coupling are both ruled out. Drive
  raises the rate without crossing a bifurcation; increasing E-E coupling instead
  crosses into a bistable up-state.

`lab_notebook.md` is the full running log. `HANDOFF.md` is a shorter summary.

## Layout

```
sample_data/         the four recordings (.csv) and per-file metadata (.json)
src/
  mpoa.py            data loaders and spike-train metrics
  ei_net.py          sparse balanced E-I Izhikevich spiking network
  meanfield_izh.py   Gast-Solla-Kennedy Izhikevich mean-field
  meanfield.py       QIF/MPR two-population mean-field (earlier version)
analysis/
  01-05   data: rasters, firing rates, spike statistics, population, summary
  06-08   controls: burst-vs-rate, 500 ms correlations + dimensionality, mechanism tests
  09-11   QIF mean-field fits, combination fits, the dispersion ceiling
  12      E-I network parameter sweep (effect table)
  13-16   Izhikevich fits to the data (single-neuron, coupled, dispersion, summary)
  17      bifurcation analysis
figures/   one .pdf and .png per figure
results/   metric tables and stat dumps
old/       reference plotting code from a prior dataset
```

## Running

Dependencies are managed with [uv](https://docs.astral.sh/uv/). The virtualenv is
placed outside the project because the working filesystem does not support
symlinks; `run.sh` sets its location and the copy link mode.

```bash
export UV_PROJECT_ENVIRONMENT="$HOME/.venvs/zhang-mpoa-crs"
uv sync
./run.sh python analysis/01_overview.py
```

Run the analysis scripts in numeric order. Each writes figures (`.pdf` and
`.png`) to `figures/` and tables to `results/`. Scripts 13-17 reuse cached
outputs from earlier scripts, so run the earlier ones first.
