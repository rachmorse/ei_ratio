#!/usr/bin/env python3
"""Region-wise correlation between group-mean Hurst exponent and group-mean SUVR 
per region, with spatial-permutation (spin) significance testing.

Each cohort (adni, bacs) is analysed separately. For each atlas x SUVR-measure
(e.g., suvr, suvr_change), the pipeline:
    1. Takes session 1 rows, then keeps only subjects that have Hurst values for the
       atlas (so H and SUVR are averaged over the same subjects).
    2. Averages across those subjects to get one value per region for H and for
       SUVR (group-mean brain maps).
    3. Computes a two-tailed Spearman rho between the H map and the SUVR map.
    4. Builds a null distribution by spatially rotating the H map N_PERM times with
       neuromaps.nulls.alexander_bloch (Alexander-Bloch 2018) recomputing
       Spearman each time.
    5. Reports the spin p-value. The spin preserves the spatial autocorrelation of 
       the H map under the null, so p_spin.

Note:
    The spin test operates on the cortical surface, so requires fsaverage
    .annot files. 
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

ROOT = Path("/home/jagust/rmorse/Desktop/hurst_exponent")

DATASET   = ROOT / "data" / "compiled_dataset.csv"
ATLAS_DIR = ROOT / "atlases"
OUT_DIR   = ROOT / "data" / "spin_correlations"
FIG_DIR   = ROOT / "figures"

SESSION  = 1

# Cohorts analysed separately
COHORTS  = ["adni"]

# Subgroup filters applied to the subjects entering both the Hurst and SUVR
# averages. Set a value to restrict to that subgroup, or None to keep
# everyone. Multiple active filters are combined with AND.
FILTERS = {
    "diagnosis":      None,   # "CN", "MCI", "AD"
    "amyloid_status": None,   # 1 = amyloid positive, 0 = amyloid negative
    "sex":            None,   # "M", "F"
}

# Filter value -> label token (used in output names and figure title)
_VALUE_TOKENS = {("amyloid_status", 1): "pos", ("amyloid_status", 0): "neg"}

N_PERM   = 10000      # spatial permutations
SEED     = 1234       # reproducible spins
DENSITY  = "164k"     # fsaverage density matching the .annot files

# SUVR measures to correlate H against 
MEASURES = ["suvr", "suvr_change"]

# Per-atlas configuration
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
    },
}


def build_parcellation(atlas_key: str, cfg: dict) -> tuple | None:
    """Loads the atlas surface parcellation for spinning.

    Args:
        atlas_key (str): Atlas identifier key into ATLASES (e.g. "schaefer400").
        cfg (dict): The ATLASES[atlas_key] config dict (uses its "annot" paths).

    Returns:
        tuple | None: (left, right) GIFTI label images for nulls.alexander_bloch, or
            None if the atlas annot files are missing.
    """
    lh, rh = cfg["annot"]
    if not (lh.exists() and rh.exists()):
        print(f"  [{atlas_key}] SKIPPED — missing annot files:\n"
              f"      {lh}\n      {rh}")
        return None
    return images.annot_to_gifti((str(lh), str(rh)))


def group_mean_map(df: pd.DataFrame, cols: list) -> tuple:
    """Averages the given columns across subjects, ignoring NaNs.

    Args:
        df (pd.DataFrame): Rows (subjects) to average over.
        cols (list): Column names defining the region values to average.

    Returns:
        tuple: (values, n_subjects):
            values:     1D array of length len(cols); all-NaN if no data present.
            n_subjects: subjects contributing ≥1 finite value to the map. This can
                        be < len(df) when a measure is missing for some subjects
                        (e.g. suvr_change needs ≥2 PET sessions).
    """
    sub = df[cols].to_numpy(dtype=float)
    n_subjects = int(np.isfinite(sub).any(axis=1).sum())
    with np.errstate(all="ignore"):
        return np.nanmean(sub, axis=0), n_subjects


def make_spin_null(h_map: np.ndarray, parc: tuple) -> np.ndarray:
    """Builds the spatial-permutation (spin) null distribution for the H map.

    These rotated maps are the null that spin_correlation()
    tests the observed H-vs-SUVR correlation against.

    Args:
        h_map (np.ndarray): 1D array of group-mean Hurst values, one per region.
        parc (tuple): (left, right) GIFTI parcellation from build_parcellation().

    Returns:
        np.ndarray: (n_regions, N_PERM) array of spun H maps.
    """
    print(f"  spinning H map {N_PERM}x (Alexander-Bloch)…")
    return nulls.alexander_bloch(
        h_map, atlas="fsaverage", density=DENSITY,
        parcellation=parc, n_perm=N_PERM, seed=SEED,
    )


def spin_correlation(h_map: np.ndarray, other_map: np.ndarray, null_h: np.ndarray) -> tuple:
    """Runs a two-tailed Spearman correlation with a spin-based p-value.

    Args:
        h_map (np.ndarray): 1D array of group-mean Hurst values, one per region.
        other_map (np.ndarray): 1D array of the comparison map (SUVR or SUVR-change).
        null_h (np.ndarray): (n_regions, n_perm) spun H maps from nulls.alexander_bloch.

    Returns:
        tuple: (rho_obs, p_spin, p_parametric, n_regions_used).
    """
    base = np.isfinite(h_map) & np.isfinite(other_map)
    rho_obs, p_param = spearmanr(h_map[base], other_map[base])

    n_perm = null_h.shape[1]
    null = np.empty(n_perm)
    for i in range(n_perm):
        spun = null_h[:, i]
        m = base & np.isfinite(spun)
        null[i], _ = spearmanr(spun[m], other_map[m])

    # +1 in numerator and denominator
    p_spin = (1 + np.sum(np.abs(null) >= np.abs(rho_obs))) / (1 + n_perm)
    return rho_obs, p_spin, p_param, int(base.sum())


def _format_p(p_spin: float) -> str:
    """Formats a spin p-value as mathtext, using scientific notation when small.

    Args:
        p_spin (float): Spin-based p-value.

    Returns:
        str: Mathtext string, e.g. "1.5\\times10^{-4}" or "0.015".
    """
    if p_spin <= 1.0 / (N_PERM + 1):           # at the resolution floor of the spin
        return f"< 10^{{{int(np.floor(np.log10(1.0 / N_PERM)))}}}"
    if p_spin < 1e-3:
        exp  = int(np.floor(np.log10(p_spin)))
        mant = p_spin / 10 ** exp
        return f"{mant:.1f}\\times10^{{{exp}}}"
    return f"{p_spin:.3f}"


def _joint_panel(h_map: np.ndarray, other_map: np.ndarray, atlas_label: str, measure: str,
                 rho: float, p_spin: float, n_subjects: int) -> np.ndarray:
    """Renders one regression jointplot to an image array.

    Args:
        h_map (np.ndarray): 1D array of group-mean Hurst values.
        other_map (np.ndarray): 1D array of the comparison map.
        atlas_label (str): Readable atlas name for the panel title.
        measure (str): Comparison measure name ("suvr" or "suvr_change").
        rho (float): Observed Spearman correlation.
        p_spin (float): Spin-based p-value.
        n_subjects (int): Number of subjects averaged into the maps (shown in the title).

    Returns:
        np.ndarray: HxWx4 RGBA float image array of the rendered jointplot.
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
    grid.figure.suptitle(f"{atlas_label} — {measure_label} (n={n_subjects})", y=1.02, fontsize=11)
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


def save_panel_figure(panels: list, out_path: Path, suptitle: str) -> None:
    """Assembles the rendered jointplots into one multi-panel figure (2 columns).

    Args:
        panels (list): List of HxWx4 image arrays, one per analysis.
        out_path (Path): Path to write the combined PNG.
        suptitle (str): Figure-level title (subgroup label and subject count).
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


def apply_filters(df: pd.DataFrame, filters: dict) -> pd.DataFrame:
    """Restricts the dataframe to the active subgroup filters.

    Args:
        df (pd.DataFrame): Session-filtered dataframe.
        filters (dict): Mapping of column name -> allowed value(s) or None (keep all).

    Returns:
        pd.DataFrame: The filtered dataframe.
    """
    for col, val in filters.items():
        if val is not None:
            df = df[df[col].isin([val] if not isinstance(val, (list, tuple)) else val)]
    return df


def filter_label(filters: dict) -> str:
    """Builds a filename-safe label describing the active subgroup filters.

    Args:
        filters (dict): Mapping of column name -> allowed value(s) or None.

    Returns:
        str: A label such as "all", "dx-CN", "amy-pos", or "dx-CN_sex-F".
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


def process_group(df_group: pd.DataFrame, group: str, label: str) -> tuple:
    """Runs the atlas x measure spin pipeline for one subject group.

    Args:
        df_group (pd.DataFrame): Session-filtered rows for this group (e.g. one cohort).
        group (str): Group identifier stored in results and filenames (e.g. 'bacs').
        label (str): Subgroup-filter label for panel titles.

    Returns:
        tuple: (results, panels) for this group.
    """
    results, panels = [], []
    for atlas_key, cfg in ATLASES.items():
        print(f"\n=== {cfg['label']} ===")
        parc = build_parcellation(atlas_key, cfg)
        if parc is None:
            continue

        # Keep only subjects that actually have Hurst values for this atlas, so the H
        # and SUVR maps are averaged over the same real subjects (not all session 1 rows)
        dfh = df_group[df_group[cfg["hurst_cols"]].notna().any(axis=1)]
        n_subjects = len(dfh)
        if n_subjects == 0:
            print("  no subjects with Hurst data for this atlas — skipping")
            continue
        print(f"  {n_subjects} subjects with Hurst data")

        h_map, _ = group_mean_map(dfh, cfg["hurst_cols"])

        null_h = make_spin_null(h_map, parc)

        for measure in MEASURES:
            cols  = cfg["suvr_cols"] if measure == "suvr" else cfg["change_cols"]
            other, n_measure = group_mean_map(dfh, cols)
            if not np.isfinite(other).any():
                print(f"  [{measure}] no data — skipping")
                continue

            rho, p_spin, p_param, n = spin_correlation(h_map, other, null_h)
            print(f"  [{measure}] ρ={rho:+.3f}  p_spin={p_spin:.4f}  "
                  f"p_param={p_param:.4f}  n_regions={n}  n_subjects={n_measure}")

            panels.append(_joint_panel(h_map, other, cfg["label"], measure, rho, p_spin, n_measure))

            results.append({
                "atlas":        atlas_key,
                "group":        group,
                "measure":      measure,
                "n_subjects":   n_measure,
                "n_regions":    n,
                "spearman_rho": round(rho, 4),
                "p_spin":       round(p_spin, 4),
                "p_parametric": round(p_param, 4),
                "n_perm":       N_PERM,
            })

    return results, panels


def main() -> None:
    OUT_DIR.mkdir(parents=True, exist_ok=True)
    FIG_DIR.mkdir(parents=True, exist_ok=True)

    df = pd.read_csv(DATASET)
    df = df[df["timepoint"] == SESSION]
    df = apply_filters(df, FILTERS)
    label = filter_label(FILTERS)

    for cohort in COHORTS:
        df_cohort = df[df["cohort"] == cohort]
        print(f"\n########## {cohort.upper()} ##########")
        print(f"Session-{SESSION} rows (cohort={cohort}, filters={label}): {len(df_cohort)} "
              f"(subjects with Hurst counted per atlas below)")

        results, panels = process_group(df_cohort, cohort, label)

        if results:
            out = OUT_DIR / f"spin_correlation_results_{cohort}_{label}.csv"
            pd.DataFrame(results).to_csv(out, index=False)
            print(f"\nSaved {len(results)} results -> {out}")
            save_panel_figure(panels, FIG_DIR / f"spin_correlation_{cohort}_{label}.png",
                              suptitle=f"{cohort} — {label} (per-atlas n in panel titles)")
        else:
            print(f"\nNo results produced for {cohort}.")


if __name__ == "__main__":
    main()
