#!/usr/bin/env python3
"""
hurst_suvr_spin_correlation.py

Region-wise correlation between group-mean Hurst exponent (H) and group-mean PET
SUVR, with spatial-permutation ("spin") significance testing.

Subjects from both cohorts (adni, bacs) are pooled. For each atlas x SUVR-measure
the pipeline:
    1. Takes session-1 rows (one record per subject) across both cohorts.
    2. Averages across subjects to get one value per region for H and for the SUVR
       measure (group-mean brain maps).
    3. Computes a two-tailed Spearman rho between the H map and the SUVR map.
    4. Builds a null distribution by spatially rotating the H map N_PERM times with
       neuromaps.nulls.alexander_bloch (Alexander-Bloch 2018) and recomputing
       Spearman each time.
    5. Reports the spin p-value:
           p_spin = (1 + #{|rho_null| >= |rho_obs|}) / (1 + n_perm)

The spin preserves the spatial autocorrelation of the H map under the null, so
p_spin is not inflated the way a naive parametric Spearman p-value would be.

Analyses run: pooled x {schaefer400, desikan_killiany} x {suvr, suvr_change}.

Inputs:
    data/compiled_dataset.csv          one row per subject x session
    atlases/{lh,rh}.Schaefer2018_400Parcels_7Networks_order.annot
    atlases/{lh,rh}.aparc.annot        Desikan-Killiany (see DK note below)

Outputs (<grp> = subgroup label, e.g. "all", "dx-CN", "amy-pos", "sex-F"):
    data/spin_correlations/spin_correlation_results_<grp>.csv   one row per analysis
    figures/spin_correlation_pooled_<grp>.png                   all panels, one figure

DK note:
    The spin test operates on the cortical surface, so the Desikan-Killiany
    analysis uses the 68 cortical regions only. It requires fsaverage
    lh.aparc.annot / rh.aparc.annot. If those files are absent the DK atlas is
    skipped (with a message) and Schaefer still runs.
"""

import os
os.environ.setdefault("VTK_DEFAULT_RENDER_WINDOW_BACKEND", "egl")

import io
import math
from pathlib import Path

import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import seaborn as sns
from scipy.stats import spearmanr

from neuromaps import images, nulls

# ── Config ──────────────────────────────────────────────────────────────────

ROOT = Path("/home/jagust/rmorse/Desktop/hurst_exponent")

DATASET   = ROOT / "data" / "compiled_dataset.csv"
ATLAS_DIR = ROOT / "atlases"
OUT_DIR   = ROOT / "data" / "spin_correlations"
FIG_DIR   = ROOT / "figures"

SESSION  = 1          # baseline PET / fMRI timepoint ("tp1")

# Subgroup filters applied to the subjects entering both the Hurst and SUVR
# averages. Set a value (str or list) to restrict to that subgroup, or None to keep
# everyone on that variable. Multiple active filters are combined (AND).
FILTERS = {
    "diagnosis":      None,   # "CN", "MCI", "AD"
    "amyloid_status": None,   # 1 = amyloid positive, 0 = amyloid negative
    "sex":            None,   # "M", "F"
}

N_PERM   = 10000      # spatial permutations
SEED     = 1234       # reproducible spins
DENSITY  = "164k"     # fsaverage density matching the .annot files

# TEMP (testing): the compiled dataset's Hurst columns are not yet populated, so
# the H map is read from the per-subject pre-connectivity-regression CSVs instead.
# Set to False once compiled_dataset.csv carries the final Hurst values.
HURST_FROM_PRECON = True

# SUVR measures to correlate H against (column prefix per atlas set below).
MEASURES = ["suvr", "suvr_change"]

# Per-atlas configuration.
#   hurst_cols / suvr_cols / change_cols are the dataset columns for each atlas.
#   DK Hurst has 82 columns (14 subcortical first, then 68 cortical); we keep the
#   cortical 15..82 to align with the 68-region cortical-only SUVR columns.
ATLASES = {
    "schaefer400": {
        "label":       "Schaefer 400",
        "hurst_cols":  [f"hurst_s400_{i}"        for i in range(1, 401)],
        "suvr_cols":   [f"suvr_s400_{i}"         for i in range(1, 401)],
        "change_cols": [f"suvr_change_s400_{i}"  for i in range(1, 401)],
        "annot": (
            ATLAS_DIR / "lh.Schaefer2018_400Parcels_7Networks_order.annot",
            ATLAS_DIR / "rh.Schaefer2018_400Parcels_7Networks_order.annot",
        ),
        # TEMP (testing) Hurst source — see HURST_FROM_PRECON.
        "precon_dir":  ROOT / "data" / "schaefer400" / "mni_space_preconn" / "hurst_exponent",
        "precon_slice": slice(None),  # all 400 rows are cortical
    },
    "desikan_killiany": {
        "label":       "Desikan-Killiany (cortical)",
        "hurst_cols":  [f"hurst_dk_{i}"          for i in range(15, 83)],  # 68 cortical
        "suvr_cols":   [f"suvr_dk_{i}"           for i in range(1, 69)],
        "change_cols": [f"suvr_change_dk_{i}"    for i in range(1, 69)],
        "annot": (
            ATLAS_DIR / "lh.aparc.annot",
            ATLAS_DIR / "rh.aparc.annot",
        ),
        # TEMP (testing) Hurst source — see HURST_FROM_PRECON.
        # Precon DK files have 82 rows (14 subcortical first); keep cortical 15..82.
        "precon_dir":  ROOT / "data" / "desikan_killiany" / "mni_space_preconn" / "hurst_exponent",
        "precon_slice": slice(14, 82),
    },
}


# ── Parcellation ──────────────────────────────────────────────────────────────

def build_parcellation(atlas_key, cfg):
    """Loads the atlas surface parcellation for spinning.

    Args:
        atlas_key: Atlas identifier key into ATLASES (e.g. "schaefer400").
        cfg:       The ATLASES[atlas_key] config dict (uses its "annot" paths).

    Returns:
        Tuple of (left, right) GIFTI label images for nulls.alexander_bloch, or
        None if the atlas annot files are missing.
    """
    lh, rh = cfg["annot"]
    if not (lh.exists() and rh.exists()):
        print(f"  [{atlas_key}] SKIPPED — missing annot files:\n"
              f"      {lh}\n      {rh}")
        return None
    return images.annot_to_gifti((str(lh), str(rh)))


# ── Group-mean maps ─────────────────────────────────────────────────────────

def group_mean_map(df, cols):
    """Averages the given columns across subjects, ignoring NaNs.

    Args:
        df:   Rows (subjects) to average over.
        cols: Column names defining the region values to average.

    Returns:
        1D numpy array of length len(cols); all-NaN if no data are present.
    """
    sub = df[cols].to_numpy(dtype=float)
    with np.errstate(all="ignore"):
        return np.nanmean(sub, axis=0)


def load_precon_hurst_map(cfg, subject_ids):
    """Averages the per-subject pre-connectivity-regression Hurst CSVs (TEMP test source).

    Reads session-1 per-subject CSVs from the atlas precon directory, restricts to
    the given subjects (so the H average covers the same subjects as the SUVR
    average), keeps the cortical rows (via precon_slice), and averages.

    Args:
        cfg:         The ATLASES[atlas] config dict (uses "precon_dir", "precon_slice").
        subject_ids: Set of subject_id strings to include.

    Returns:
        1D numpy array of mean Hurst per region; all-NaN if no files match.
    """
    rows = []
    for f in sorted(cfg["precon_dir"].glob("*_ses-01_*_hurst_results.csv")):
        subject_id = f.name.split("_ses-")[0]
        if subject_id in subject_ids:
            rows.append(pd.read_csv(f, header=None).values.flatten()[cfg["precon_slice"]])
    if not rows:
        return np.full(len(cfg["suvr_cols"]), np.nan)
    print(f"  averaging precon Hurst across {len(rows)} subjects")
    with np.errstate(all="ignore"):
        return np.nanmean(np.array(rows), axis=0)


# ── Spin test ─────────────────────────────────────────────────────────────────

def spin_correlation(h_map, other_map, null_h):
    """Runs a two-tailed Spearman correlation with a spin-based p-value.

    The H map is spun (null_h) while the other map is held fixed. Correlations use
    only regions where both maps are finite (and, per spin, the spun value too).

    Args:
        h_map:     1D array of group-mean Hurst values, one per region.
        other_map: 1D array of the comparison map (SUVR or SUVR-change).
        null_h:    (n_regions, n_perm) spun H maps from nulls.alexander_bloch.

    Returns:
        Tuple of (rho_obs, p_spin, p_parametric, n_regions_used).
    """
    base = np.isfinite(h_map) & np.isfinite(other_map)
    rho_obs, p_param = spearmanr(h_map[base], other_map[base])

    n_perm = null_h.shape[1]
    null = np.empty(n_perm)
    for i in range(n_perm):
        spun = null_h[:, i]
        m = base & np.isfinite(spun)
        null[i], _ = spearmanr(spun[m], other_map[m])

    # +1 in numerator and denominator: the observed map is itself a valid sample.
    p_spin = (1 + np.sum(np.abs(null) >= np.abs(rho_obs))) / (1 + n_perm)
    return rho_obs, p_spin, p_param, int(base.sum())


# ── Plot ──────────────────────────────────────────────────────────────────────

def _format_p(p_spin):
    """Formats a spin p-value as mathtext, using scientific notation when small.

    Args:
        p_spin: Spin-based p-value.

    Returns:
        Mathtext string, e.g. "1.5\\times10^{-4}" or "0.015".
    """
    if p_spin <= 1.0 / (N_PERM + 1):           # at the resolution floor of the spin
        return f"< 10^{{{int(np.floor(np.log10(1.0 / N_PERM)))}}}"
    if p_spin < 1e-3:
        exp  = int(np.floor(np.log10(p_spin)))
        mant = p_spin / 10 ** exp
        return f"{mant:.1f}\\times10^{{{exp}}}"
    return f"{p_spin:.3f}"


def _joint_panel(h_map, other_map, atlas_label, measure, rho, p_spin):
    """Renders one regression jointplot to an image array.

    The jointplot is a scatter with a linear regression line and confidence band,
    marginal histograms with KDE, and a corner box reporting Spearman rho and
    p_spin. It is drawn off-screen and returned as pixels so several panels can be
    assembled into one figure.

    Args:
        h_map:       1D array of group-mean Hurst values.
        other_map:   1D array of the comparison map.
        atlas_label: Human-readable atlas name for the panel title.
        measure:     Comparison measure name ("suvr" or "suvr_change").
        rho:         Observed Spearman correlation.
        p_spin:      Spin-based p-value.

    Returns:
        HxWx4 RGBA float image array of the rendered jointplot.
    """
    base = np.isfinite(h_map) & np.isfinite(other_map)
    measure_label = {"suvr": "SUVR", "suvr_change": "SUVR change"}.get(measure, measure)

    grid = sns.jointplot(
        x=h_map[base], y=other_map[base], kind="reg", height=5,
        marginal_kws=dict(bins=20, kde=True, color="steelblue"),
        scatter_kws=dict(s=12, alpha=0.6, edgecolor="none", color="steelblue"),
        line_kws=dict(color="darkred"),
    )
    grid.set_axis_labels("Hurst exponent (H)", f"Mean {measure_label}", fontsize=11)
    grid.figure.suptitle(f"{atlas_label} — {measure_label}", y=1.02, fontsize=11)
    grid.ax_joint.text(
        0.05, 0.95, rf"$r = {rho:.2f}$; $p_{{spin}} = {_format_p(p_spin)}$",
        transform=grid.ax_joint.transAxes, va="top", ha="left", fontsize=10,
        bbox=dict(boxstyle="round", facecolor="lightsteelblue", edgecolor="none"),
    )

    buf = io.BytesIO()
    grid.savefig(buf, format="png", dpi=200, bbox_inches="tight")
    plt.close(grid.figure)
    buf.seek(0)
    return plt.imread(buf)


def save_panel_figure(panels, out_path, suptitle):
    """Assembles the rendered jointplots into one multi-panel figure (2 columns).

    Args:
        panels:   List of HxWx4 image arrays, one per analysis.
        out_path: Path to write the combined PNG.
        suptitle: Figure-level title (subgroup label and subject count).
    """
    ncols = 2
    nrows = math.ceil(len(panels) / ncols)
    fig, axes = plt.subplots(nrows, ncols, figsize=(ncols * 5.2, nrows * 5.2))
    axes = np.atleast_1d(axes).ravel()
    for ax in axes:
        ax.axis("off")
    for ax, panel, letter in zip(axes, panels, "ABCDEFGH"):
        ax.imshow(panel)
        ax.set_title(letter, loc="left", fontweight="bold", fontsize=16)
    fig.suptitle(suptitle, fontsize=13, y=1.0)
    fig.tight_layout()
    fig.savefig(out_path, dpi=200, bbox_inches="tight")
    plt.close(fig)
    print(f"\nSaved figure -> {out_path}")


# ── Subgroup filters ──────────────────────────────────────────────────────────

# Short, filename-safe tokens for filter values that aren't already readable.
_VALUE_TOKENS = {("amyloid_status", 1): "pos", ("amyloid_status", 0): "neg"}


def apply_filters(df, filters):
    """Restricts the dataframe to the active subgroup filters.

    Args:
        df:      Session-filtered dataframe.
        filters: Mapping of column name -> allowed value(s) or None (keep all).

    Returns:
        The filtered dataframe.
    """
    for col, val in filters.items():
        if val is not None:
            df = df[df[col].isin([val] if not isinstance(val, (list, tuple)) else val)]
    return df


def filter_label(filters):
    """Builds a filename-safe label describing the active subgroup filters.

    Args:
        filters: Mapping of column name -> allowed value(s) or None.

    Returns:
        A label such as "all", "dx-CN", "amy-pos", or "dx-CN_sex-F".
    """
    prefix = {"diagnosis": "dx", "amyloid_status": "amy", "sex": "sex"}
    parts = []
    for col, val in filters.items():
        if val is None:
            continue
        vals = val if isinstance(val, (list, tuple)) else [val]
        toks = [_VALUE_TOKENS.get((col, int(v) if isinstance(v, float) else v), str(v))
                for v in vals]
        parts.append(f"{prefix.get(col, col)}-{'-'.join(toks)}")
    return "_".join(parts) if parts else "all"


# ── Main ──────────────────────────────────────────────────────────────────────

def main():
    OUT_DIR.mkdir(parents=True, exist_ok=True)
    FIG_DIR.mkdir(parents=True, exist_ok=True)

    df = pd.read_csv(DATASET)
    df = df[df["session"] == SESSION]
    df = apply_filters(df, FILTERS)
    subject_ids = set(df["subject_id"])
    label = filter_label(FILTERS)
    print(f"Pooled session-{SESSION} subjects: {len(subject_ids)} (filters={label})")

    results, panels = [], []
    for atlas_key, cfg in ATLASES.items():
        print(f"\n=== {cfg['label']} ===")
        parc = build_parcellation(atlas_key, cfg)
        if parc is None:
            continue

        if HURST_FROM_PRECON:
            h_map = load_precon_hurst_map(cfg, subject_ids)
        else:
            h_map = group_mean_map(df, cfg["hurst_cols"])
        if not np.isfinite(h_map).any():
            print("  Hurst map is empty (no H data yet) — skipping")
            continue

        print(f"  spinning H map {N_PERM}x (Alexander-Bloch)…")
        null_h = nulls.alexander_bloch(h_map, atlas="fsaverage", density=DENSITY,
                                       parcellation=parc, n_perm=N_PERM, seed=SEED)

        for measure in MEASURES:
            cols  = cfg["suvr_cols"] if measure == "suvr" else cfg["change_cols"]
            other = group_mean_map(df, cols)
            if not np.isfinite(other).any():
                print(f"  [{measure}] no data — skipping")
                continue

            rho, p_spin, p_param, n = spin_correlation(h_map, other, null_h)
            print(f"  [{measure}] ρ={rho:+.3f}  p_spin={p_spin:.4f}  "
                  f"p_param={p_param:.4f}  n={n}")

            panels.append(_joint_panel(h_map, other, cfg["label"], measure, rho, p_spin))

            results.append({
                "atlas":        atlas_key,
                "group":        "pooled",
                "measure":      measure,
                "n_subjects":   len(subject_ids),
                "n_regions":    n,
                "spearman_rho": round(rho, 4),
                "p_spin":       round(p_spin, 4),
                "p_parametric": round(p_param, 4),
                "n_perm":       N_PERM,
            })

    if results:
        out = OUT_DIR / f"spin_correlation_results_{label}.csv"
        pd.DataFrame(results).to_csv(out, index=False)
        print(f"\nSaved {len(results)} results -> {out}")
        save_panel_figure(panels, FIG_DIR / f"spin_correlation_pooled_{label}.png",
                          suptitle=f"Pooled — {label} ({len(subject_ids)} subjects)")
    else:
        print("\nNo results produced (Hurst data not populated yet, or atlases skipped).")


if __name__ == "__main__":
    main()
