"""Shared utilities for the MPOA chronic-restraint-stress (CRS) spiking dataset.

Experimental design (2 x 2, one animal per cell):
    cell type (mouse line) :  vglut2 (excitatory)  vs  vgat (inhibitory)
    condition              :  ctrl                 vs  CRS (chronic restraint stress)

Each recording is ~60 s from a 16-ch optrode in the MPOA. Each file holds 20
units: 10 optogenetically "tagged" units (the Cre-defined cell type, identified
by responding to a 3 ms LED pulse) and 10 "nontagged" units (local neighbours
not expressing the Cre driver).
"""

from __future__ import annotations

import json
from dataclasses import dataclass
from pathlib import Path

import matplotlib as mpl
import numpy as np
import pandas as pd

# ---------------------------------------------------------------------------
# Slide-friendly defaults: ~2x fonts, thicker lines/ticks (legible in PowerPoint).
# Scripts also pass explicit fontsize= values, which were scaled up to match.
# ---------------------------------------------------------------------------
mpl.rcParams.update({
    "font.size": 20,
    "axes.titlesize": 22,
    "axes.labelsize": 21,
    "xtick.labelsize": 18,
    "ytick.labelsize": 18,
    "legend.fontsize": 16,
    "figure.titlesize": 26,
    "lines.linewidth": 2.4,
    "lines.markersize": 9,
    "axes.linewidth": 1.5,
    "patch.linewidth": 1.2,
    "xtick.major.size": 7, "ytick.major.size": 7,
    "xtick.major.width": 1.5, "ytick.major.width": 1.5,
    "savefig.dpi": 200,
})

# ---------------------------------------------------------------------------
# Paths & dataset registry
# ---------------------------------------------------------------------------
ROOT = Path(__file__).resolve().parent.parent
DATADIR = ROOT / "sample_data"
FIGDIR = ROOT / "figures"
RESDIR = ROOT / "results"
FIGDIR.mkdir(exist_ok=True)
RESDIR.mkdir(exist_ok=True)

#: nominal recording duration in seconds (all files span ~0 -> ~60 s)
DURATION_S = 60.0


@dataclass(frozen=True)
class Dataset:
    key: str
    celltype: str      # "vglut2" | "vgat"
    condition: str     # "ctrl" | "CRS"
    animal: str
    csv: Path
    meta: dict

    @property
    def label(self) -> str:
        return f"{self.celltype} {self.condition}"


def _discover() -> list[Dataset]:
    out = []
    for csv in sorted(DATADIR.glob("vg*_*.csv")):
        stem = csv.stem                       # e.g. vglut2_CRS_GZ112
        celltype, condition, animal = stem.split("_")
        meta_path = csv.with_name(f"{stem}_metadata.json")
        meta = json.loads(meta_path.read_text()) if meta_path.exists() else {}
        out.append(Dataset(stem, celltype, condition, animal, csv, meta))
    return out


DATASETS: list[Dataset] = _discover()

# canonical plotting order: excitatory then inhibitory, ctrl then CRS
ORDER = ["vglut2 ctrl", "vglut2 CRS", "vgat ctrl", "vgat CRS"]

# ---------------------------------------------------------------------------
# Consistent visual identity
# ---------------------------------------------------------------------------
# Colour encodes CONDITION; texture encodes CELL TYPE.
COND_COLOR = {"ctrl": "#9A9A9A", "CRS": "#C44E52"}          # grey / red
CELLTYPE_HATCH = {"vglut2": "", "vgat": "///"}              # vgat = black crosshatch (bars)
CELLTYPE_LS = {"vglut2": "-", "vgat": "--"}                 # vgat = dashed (line plots)
CELLTYPE_MARKER = {"vglut2": "o", "vgat": "^"}             # circle / triangle (markers)
TAG_COLOR = {"tagged": "#1f1f1f", "nontagged": "#BBBBBB"}    # black / grey (tagged vs nontagged)
# kept for back-compat; cell type is now shown by hatch/linestyle, not colour
CELLTYPE_COLOR = {"vglut2": "#3a3a3a", "vgat": "#3a3a3a"}


def group_color(celltype: str, condition: str) -> str:
    """One colour per condition (grey ctrl / red CRS)."""
    return COND_COLOR[condition]


# ---------------------------------------------------------------------------
# Loading
# ---------------------------------------------------------------------------
def load(ds: Dataset) -> pd.DataFrame:
    """Return spike table with columns: cell_id, time_s, tag, plus group metadata."""
    df = pd.read_csv(ds.csv)
    df["celltype"] = ds.celltype
    df["condition"] = ds.condition
    df["animal"] = ds.animal
    df["group"] = ds.label
    return df


def load_all() -> pd.DataFrame:
    return pd.concat([load(ds) for ds in DATASETS], ignore_index=True)


def spike_times_by_cell(df: pd.DataFrame) -> dict[str, np.ndarray]:
    """Map cell_id -> sorted spike-time array for a single recording's table."""
    return {
        cid: np.sort(g["time_s"].to_numpy())
        for cid, g in df.groupby("cell_id")
    }


# ---------------------------------------------------------------------------
# Spike-train statistics (single cell -> scalar)
# ---------------------------------------------------------------------------
def firing_rate(t: np.ndarray, duration: float = DURATION_S) -> float:
    return len(t) / duration


def isis(t: np.ndarray) -> np.ndarray:
    return np.diff(np.sort(t))


def cv_isi(t: np.ndarray) -> float:
    """Coefficient of variation of inter-spike intervals (1 = Poisson)."""
    iv = isis(t)
    if len(iv) < 2 or iv.mean() == 0:
        return np.nan
    return iv.std(ddof=1) / iv.mean()


def lv(t: np.ndarray) -> float:
    """Shinomoto local variation: robust to slow rate drift (1 = Poisson)."""
    iv = isis(t)
    if len(iv) < 2:
        return np.nan
    a, b = iv[:-1], iv[1:]
    return float(np.mean(3.0 * ((a - b) / (a + b)) ** 2))


def fano(t: np.ndarray, duration: float = DURATION_S, bin_s: float = 1.0) -> float:
    """Fano factor of spike counts in `bin_s` windows (1 = Poisson)."""
    edges = np.arange(0, duration + bin_s, bin_s)
    counts, _ = np.histogram(t, bins=edges)
    if counts.mean() == 0:
        return np.nan
    return counts.var(ddof=1) / counts.mean()


def burst_fraction(t: np.ndarray, thresh_s: float = 0.01) -> float:
    """Fraction of ISIs shorter than `thresh_s` (default 10 ms) -- burstiness."""
    iv = isis(t)
    if len(iv) == 0:
        return np.nan
    return float(np.mean(iv < thresh_s))


def binned_counts(t: np.ndarray, duration: float = DURATION_S,
                  bin_s: float = 0.1) -> np.ndarray:
    edges = np.arange(0, duration + bin_s, bin_s)
    counts, _ = np.histogram(t, bins=edges)
    return counts


# ---------------------------------------------------------------------------
# Per-cell metrics table (used by most analysis scripts)
# ---------------------------------------------------------------------------
def cell_metrics() -> pd.DataFrame:
    rows = []
    for ds in DATASETS:
        df = load(ds)
        for cid, g in df.groupby("cell_id"):
            t = np.sort(g["time_s"].to_numpy())
            rows.append(dict(
                animal=ds.animal,
                celltype=ds.celltype,
                condition=ds.condition,
                group=ds.label,
                cell_id=cid,
                tag=g["tag"].iloc[0],
                n_spikes=len(t),
                rate_hz=firing_rate(t),
                cv_isi=cv_isi(t),
                lv=lv(t),
                fano=fano(t),
                burst_frac=burst_fraction(t),
                mean_isi_ms=1e3 * isis(t).mean() if len(t) > 1 else np.nan,
            ))
    return pd.DataFrame(rows)


def _wrap(text: str, width: int = 11) -> str:
    """Greedily wrap each line of `text` to <= `width` chars, keeping existing breaks."""
    out = []
    for line in text.split("\n"):
        cur = ""
        for word in line.split():
            if cur and len(cur) + 1 + len(word) > width:
                out.append(cur); cur = word
            else:
                cur = f"{cur} {word}".strip()
        out.append(cur)
    return "\n".join(out)


def horizontal_ylabels(fig) -> None:
    """Rotate the y-axis label to horizontal and wrap it narrow, for slide legibility.

    Only for single-panel figures — on multi-panel layouts a horizontal label
    would extend left into the neighbouring panel, so those keep vertical labels.
    """
    data_axes = [a for a in fig.axes if a.get_label() != "<colorbar>"]
    if len(data_axes) != 1:
        return
    ax = data_axes[0]
    lbl = ax.get_ylabel()
    if lbl:
        ax.set_ylabel(_wrap(lbl), rotation=0, ha="right", va="center", labelpad=12)


def strip_titles(fig) -> None:
    """Drop the figure suptitle and single-panel axes title (slides carry their own)."""
    fig.suptitle("")
    data_axes = [a for a in fig.axes if a.get_label() != "<colorbar>"]
    if len(data_axes) == 1:
        data_axes[0].set_title("")


def savefig(fig, name: str) -> None:
    """Save a figure as both PDF and PNG into figures/."""
    strip_titles(fig)
    horizontal_ylabels(fig)
    for ext in ("pdf", "png"):
        fig.savefig(FIGDIR / f"{name}.{ext}", dpi=200, bbox_inches="tight")
    print(f"  saved figures/{name}.pdf and .png")
