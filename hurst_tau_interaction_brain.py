#!/usr/bin/env python3
"""Maps the H x baseline-tau interaction predicting annual tau change on the surface.

For every cortical parcel one OLS is fit on the baseline row (one row per subject):

    suvr_change ~ H * baseline_tau + amyloid_centiloids + age_at_fmri + edu
                  + C(diagnosis) + C(sex) + C(cohort)

All continuous terms are z-scored, so the reported H:baseline_tau interaction is a
standardized effect. The analysis is run for both the Desikan-Killiany and the
Schaefer-400 parcellations, and a single stacked figure is written with four panels:

    a  DK        -log10(raw p)   hot colours mark the smallest p-values
    b  DK        interaction beta diverging colours mark the direction of the effect
    c  Schaefer  -log10(raw p)
    d  Schaefer  interaction beta

Panels b/d colour exactly the FDR-surviving regions shown in a/c, so the direction
of every significant interaction can be read directly off the surface.
"""
import os
os.environ["VTK_DEFAULT_RENDER_WINDOW_BACKEND"] = "egl"  # headless VTK rendering

import shutil
import sys
from pathlib import Path

import matplotlib.pyplot as plt
import matplotlib.cm as cm
from matplotlib.colors import Normalize
from matplotlib.image import imread
import numpy as np
import pandas as pd
import statsmodels.formula.api as smf
from statsmodels.stats.multitest import multipletests

sys.path.insert(0, str(Path(__file__).resolve().parent / "fmri_hurst"))
from plot_hurst_brain import (
    ATLAS_YABPLOT, DK_ATLAS_FILE, dk_roi_names, _trim_whitespace, _crop_colorbar,
)
import yabplot as yab


# Configure
DATA_PATH    = "data/compiled_dataset.csv"
PARCELLATIONS = ["dk", "s400"]    # parcellations to map, top to bottom
YAB_ATLAS    = {"s400": "schaefer400", "dk": "desikan_killiany"}
ATLAS_TITLE  = {"s400": "Schaefer-400", "dk": "Desikan-Killiany"}
OUTPUT_DIR   = Path("figures")

MAKE_BRAIN_PLOTS = False    # False: run + print the models only, skip the (slow) surface rendering

TIMEPOINT_COL      = "timepoint"
BASELINE_TIMEPOINT = 1
CONTINUOUS  = ["amyloid_centiloids", "age_at_fmri", "edu"]
CATEGORICAL = ["diagnosis", "sex", "cohort"]

PVAL_CMAP  = "autumn"     # red-to-yellow keeps every survivor visible, yellow = smallest p
BETA_CMAP  = "RdBu_r"     # diverging, centred on 0: red = positive, blue = negative
FDR_METHOD = "fdr_bh"
FDR_ALPHA  = 0.05         # only regions with p_fdr below this are mapped


def zscore(series: pd.Series) -> pd.Series:
    """Standardizes a numeric series to zero mean and unit variance.

    Args:
        series: Numeric values to standardize.

    Returns:
        The standardized series.
    """
    return (series - series.mean()) / series.std(ddof=0)


def resolve_parcels(parcellation: str) -> list:
    """Matches SUVR outcome and Hurst predictor ROIs by anatomical name.

    Args:
        parcellation: Parcellation identifier ("dk" or "s400").

    Returns:
        A list of dicts with keys name, outcome_index and predictor_index (1-based
        column indices) for every ROI present in both maps.
    """
    if parcellation == "dk":
        outcome_names   = dk_roi_names(DK_ATLAS_FILE, include_subcortical=False)  # 68 cortical
        predictor_names = dk_roi_names(DK_ATLAS_FILE, include_subcortical=True)   # 82 incl. subcortical
    else:
        outcome_names = predictor_names = list(
            yab.get_atlas_regions(atlas=YAB_ATLAS[parcellation], category="cortical"))
    pred_idx = {name: i for i, name in enumerate(predictor_names, start=1)}
    return [{"name": name, "outcome_index": i, "predictor_index": pred_idx[name]}
            for i, name in enumerate(outcome_names, start=1) if name in pred_idx]


def fit_interaction(base: pd.DataFrame, parcel: dict, parcellation: str,
                    categorical: list = None) -> dict:
    """Fits the H by baseline-tau OLS for one parcel.

    Args:
        base: Baseline-row data frame (one row per subject).
        parcel: A parcel entry from resolve_parcels.
        parcellation: Parcellation identifier ("dk" or "s400").
        categorical: Categorical covariates to adjust for; defaults to CATEGORICAL.
            The cross-cohort replication passes CATEGORICAL without "cohort", which is
            constant within a single cohort.

    Returns:
        A dict with the parcel name, the standardized H:baseline_tau interaction beta,
        its raw p-value and the number of subjects fit.
    """
    categorical = CATEGORICAL if categorical is None else categorical
    p = parcellation
    src = {
        "y":            f"suvr_change_{p}_{parcel['outcome_index']}",
        "H":            f"hurst_{p}_{parcel['predictor_index']}",
        "baseline_tau": f"suvr_{p}_{parcel['outcome_index']}",
    }
    work = base[list(src.values()) + CONTINUOUS + categorical].dropna().copy()
    work = work.rename(columns={v: k for k, v in src.items()})
    for col in ["y", "H", "baseline_tau"] + CONTINUOUS:
        work[col] = zscore(work[col])

    formula = "y ~ H * baseline_tau + " + " + ".join(CONTINUOUS + [f"C({c})" for c in categorical])
    fit = smf.ols(formula, data=work).fit()
    return {
        "parcel": parcel["name"],
        "beta":   fit.params["H:baseline_tau"],
        "p_raw":  fit.pvalues["H:baseline_tau"],
        "n":      int(work.shape[0]),
    }


def run_analysis(parcellation: str) -> pd.DataFrame:
    """Fits the interaction model for every parcel and adds FDR-corrected p-values.

    Args:
        parcellation: Parcellation identifier ("dk" or "s400").

    Returns:
        A results data frame (parcel, beta, p_raw, n, p_fdr) sorted by raw p-value.
    """
    base = pd.read_csv(DATA_PATH)
    base = base[base[TIMEPOINT_COL] == BASELINE_TIMEPOINT]
    res = pd.DataFrame([fit_interaction(base, pc, parcellation) for pc in resolve_parcels(parcellation)])
    res["p_fdr"] = multipletests(res["p_raw"], method=FDR_METHOD)[1]
    return res.sort_values("p_raw").reset_index(drop=True)


def fit_single(base: pd.DataFrame, parcel: dict, parcellation: str, predictor: str) -> dict:
    """Fits a single-predictor OLS (suvr_change ~ predictor + covariates) for one parcel.

    Companion to fit_interaction: the same covariate adjustment and z-scoring, but with
    just one main predictor and no interaction. Used for the reference models
    tau change ~ baseline_tau and tau change ~ H.

    Args:
        base: Baseline-row data frame (one row per subject).
        parcel: A parcel entry from resolve_parcels.
        parcellation: Parcellation identifier ("dk" or "s400").
        predictor: "baseline_tau" or "H" — the sole main predictor to report.

    Returns:
        A dict with the parcel name, the standardized predictor beta, its raw p-value
        and the number of subjects fit.
    """
    p = parcellation
    col = {
        "y":            f"suvr_change_{p}_{parcel['outcome_index']}",
        "baseline_tau": f"suvr_{p}_{parcel['outcome_index']}",
        "H":            f"hurst_{p}_{parcel['predictor_index']}",
    }
    src = {"y": col["y"], predictor: col[predictor]}
    work = base[list(src.values()) + CONTINUOUS + CATEGORICAL].dropna().copy()
    work = work.rename(columns={v: k for k, v in src.items()})
    for c in ["y", predictor] + CONTINUOUS:
        work[c] = zscore(work[c])

    formula = f"y ~ {predictor} + " + " + ".join(CONTINUOUS + [f"C({c})" for c in CATEGORICAL])
    fit = smf.ols(formula, data=work).fit()
    return {
        "parcel": parcel["name"],
        "beta":   fit.params[predictor],
        "p_raw":  fit.pvalues[predictor],
        "n":      int(work.shape[0]),
    }


def run_single(parcellation: str, predictor: str) -> pd.DataFrame:
    """Fits a single-predictor reference model for every parcel and FDR-corrects.

    Args:
        parcellation: Parcellation identifier ("dk" or "s400").
        predictor: "baseline_tau" or "H" — the main predictor to report.

    Returns:
        A results data frame (parcel, beta, p_raw, n, p_fdr) sorted by raw p-value.
    """
    base = pd.read_csv(DATA_PATH)
    base = base[base[TIMEPOINT_COL] == BASELINE_TIMEPOINT]
    res = pd.DataFrame([fit_single(base, pc, parcellation, predictor) for pc in resolve_parcels(parcellation)])
    res["p_fdr"] = multipletests(res["p_raw"], method=FDR_METHOD)[1]
    return res.sort_values("p_raw").reset_index(drop=True)


def run_replication(parcellation: str) -> None:
    """Fits the H x baseline_tau interaction independently within each cohort and prints
    the top 10 parcels (by raw p) for each.

    Same model as run_analysis but split by cohort, so the interaction can be inspected
    separately in each cohort. The cohort covariate is dropped (constant within a cohort).

    Args:
        parcellation: Parcellation identifier ("dk" or "s400").
    """
    base = pd.read_csv(DATA_PATH)
    base = base[base[TIMEPOINT_COL] == BASELINE_TIMEPOINT]
    parcels = resolve_parcels(parcellation)
    cats = [c for c in CATEGORICAL if c != "cohort"]   # cohort is constant within a cohort

    for cohort in sorted(base["cohort"].dropna().unique()):
        sub = base[base["cohort"] == cohort]
        res = pd.DataFrame([fit_interaction(sub, pc, parcellation, categorical=cats) for pc in parcels])
        res["p_fdr"] = multipletests(res["p_raw"], method=FDR_METHOD)[1]
        res = res.sort_values("p_raw").reset_index(drop=True)
        n_sig = int((res["p_fdr"] < FDR_ALPHA).sum())
        print(f"\n  [{cohort}] n={res['n'].iloc[0]} — {n_sig} / {len(res)} regions "
              f"FDR-sig (q < {FDR_ALPHA})  [top 10 by raw p]")
        with pd.option_context("display.float_format", lambda v: f"{v:.3g}"):
            print(res.head(10).to_string(index=False))


def render_views(roi_values: dict, cortical_atlas: str, colormap, vminmax: list,
                 temp_path: Path, style: str = "matte") -> list:
    """Renders the four cortical views for one map and returns the trimmed images.

    Args:
        roi_values: Mapping of ROI name to the value to colour.
        cortical_atlas: yabplot cortical mesh identifier.
        colormap: Matplotlib colormap object.
        vminmax: [vmin, vmax] colour range.
        temp_path: Scratch directory for the per-view PNGs.
        style: yabplot rendering style.

    Returns:
        A list of four trimmed image arrays (left lateral, left medial, right medial,
        right lateral).
    """
    yab_cortical = list(yab.get_atlas_regions(atlas=cortical_atlas, category="cortical"))
    cortical_data = {r: roi_values[r] for r in yab_cortical if r in roi_values}
    print(f"  Cortical ROIs mapped: {len(cortical_data)} / {len(yab_cortical)}")

    shared = dict(data=cortical_data, atlas=cortical_atlas, vminmax=vminmax,
                  cmap=colormap, bmesh="midthickness", figsize=(6, 6),
                  style=style, display_type="object")
    views = ["left_lateral", "left_medial", "inferior","right_medial", "right_lateral"]
    arrs = []
    for view in views:
        png = temp_path / f"{view}.png"
        plotter = yab.plot_cortical(views=[view], **shared)
        plotter.screenshot(str(png), transparent_background=True, scale=5)
        plotter.close()
        arrs.append(_trim_whitespace(_crop_colorbar(imread(str(png)))))
    return arrs


def build_panel(res: pd.DataFrame, parcellation: str, kind: str, temp_root: Path) -> dict:
    """Renders one panel (a p-value or a beta map) for one parcellation.

    Only FDR-surviving regions are coloured; the beta panel uses the same survivor
    set as the matching p-value panel so the direction of every significant effect
    is visible.

    Args:
        res: Results frame from run_analysis.
        parcellation: Parcellation identifier ("dk" or "s400").
        kind: "pval" for -log10(p) or "beta" for the signed interaction beta.
        temp_root: Scratch directory root for the rendered views.

    Returns:
        A dict with the rendered image arrays, colormap, vmin, vmax and colorbar label.
    """
    survivors = res[res["p_fdr"] < FDR_ALPHA]
    if survivors.empty:
        raise ValueError(f"No regions survive FDR (q < {FDR_ALPHA}) for {parcellation}; nothing to map.")

    if kind == "pval":
        roi_values = {r.parcel: -np.log10(r.p_raw) for r in survivors.itertuples()}
        colormap = plt.colormaps[PVAL_CMAP]
        vals = np.array(list(roi_values.values()), float)
        vmin, vmax = float(vals.min()), float(vals.max())
        label = "-log10(raw p)"
    else:
        roi_values = {r.parcel: r.beta for r in survivors.itertuples()}
        colormap = plt.colormaps[BETA_CMAP]
        vabs = float(np.max(np.abs(list(roi_values.values()))))
        vmin, vmax = -vabs, vabs   # symmetric so white = 0
        label = "interaction β"

    temp_path = temp_root / f"{parcellation}_{kind}"
    temp_path.mkdir(parents=True, exist_ok=True)
    cortical_atlas = ATLAS_YABPLOT[YAB_ATLAS[parcellation]]
    arrs = render_views(roi_values, cortical_atlas, colormap, [vmin, vmax], temp_path)
    return {"arrs": arrs, "cmap": colormap, "vmin": vmin, "vmax": vmax, "label": label}


def assemble_panels(panels: list, out_file: Path) -> Path:
    """Stacks the rendered panels into a single labelled figure.

    Each panel is a row of four brain views followed by its own colorbar, tagged with
    a bold letter and the parcellation name on the left.

    Args:
        panels: Panel dicts from build_panel, each with an added "letter" and "title".
        out_file: Destination PNG path.

    Returns:
        The path to the saved figure.
    """
    ROW_H, GAP, ROW_GAP, LABEL_W, CBAR_W = 3.0, 0.25, 0.4, 0.55, 0.55

    for p in panels:
        scale = ROW_H / max(a.shape[0] for a in p["arrs"])
        p["widths"]  = [a.shape[1] * scale for a in p["arrs"]]
        p["heights"] = [a.shape[0] * scale for a in p["arrs"]]
        p["row_h"]   = max(p["heights"])
        p["content_w"] = LABEL_W + sum(p["widths"]) + GAP * len(p["arrs"]) + CBAR_W

    fig_w = max(p["content_w"] for p in panels)
    fig_h = sum(p["row_h"] for p in panels) + ROW_GAP * (len(panels) - 1)

    fig = plt.figure(figsize=(fig_w, fig_h))
    y_top = fig_h
    for p in panels:
        row_h = p["row_h"]
        row_bottom = y_top - row_h

        fig.text(0.008, (row_bottom + row_h * 0.55) / fig_h, p["letter"],
                 fontsize=17, fontweight="bold", va="center", ha="left")
        fig.text(0.008, (row_bottom + row_h * 0.42) / fig_h, p["title"],
                 fontsize=8, va="center", ha="left", rotation=0)

        x = LABEL_W
        for a, w, h in zip(p["arrs"], p["widths"], p["heights"]):
            ax = fig.add_axes([x / fig_w, (row_bottom + (row_h - h) / 2) / fig_h,
                               w / fig_w, h / fig_h])
            ax.imshow(a)
            ax.axis("off")
            x += w + GAP

        cbar_ax = fig.add_axes([(x + 0.05) / fig_w, (row_bottom + row_h * 0.15) / fig_h,
                                (CBAR_W * 0.22) / fig_w, (row_h * 0.7) / fig_h])
        sm = cm.ScalarMappable(cmap=p["cmap"], norm=Normalize(vmin=p["vmin"], vmax=p["vmax"]))
        sm.set_array([])
        fig.colorbar(sm, cax=cbar_ax).set_label(p["label"], fontsize=9)

        y_top = row_bottom - ROW_GAP

    out_file = Path(out_file)
    out_file.parent.mkdir(parents=True, exist_ok=True)
    plt.savefig(out_file, dpi=300, bbox_inches="tight", pad_inches=0.1)
    plt.close(fig)
    print(f"Saved combined panel figure: {out_file}")
    return out_file


def main() -> None:
    """Runs and prints the interaction and reference models per parcellation, and
    (when MAKE_BRAIN_PLOTS) maps the interaction p-values and betas onto the surface."""
    temp_root = OUTPUT_DIR / "temp_interaction"
    if MAKE_BRAIN_PLOTS:
        temp_root.mkdir(parents=True, exist_ok=True)

    letters = iter("abcdefgh")
    panels = []
    for parcellation in PARCELLATIONS:
        res = run_analysis(parcellation)
        survivors = res[res["p_fdr"] < FDR_ALPHA]
        print(f"\nH x baseline_tau on annual SUVR change ({parcellation}, n={res['n'].iloc[0]}) — "
              f"{len(survivors)} / {len(res)} regions FDR-sig (q < {FDR_ALPHA})  [top 10 by raw p]")
        with pd.option_context("display.float_format", lambda v: f"{v:.3g}"):
            print(res.head(10).to_string(index=False))

        # Reference single-predictor models (printed only, not mapped).
        for predictor, label in [("baseline_tau", "baseline_tau"), ("H", "H")]:
            simple = run_single(parcellation, predictor)
            n_sig = int((simple["p_fdr"] < FDR_ALPHA).sum())
            print(f"\ntau change ~ {label} ({parcellation}, n={simple['n'].iloc[0]}) — "
                  f"{n_sig} / {len(simple)} regions FDR-sig (q < {FDR_ALPHA})  [top 10 by raw p]")
            with pd.option_context("display.float_format", lambda v: f"{v:.3g}"):
                print(simple.head(10).to_string(index=False))

        if MAKE_BRAIN_PLOTS:
            for kind in ("pval", "beta"):
                panel = build_panel(res, parcellation, kind, temp_root)
                panel["letter"] = next(letters)
                panel["title"]  = ATLAS_TITLE[parcellation]
                panels.append(panel)

    if MAKE_BRAIN_PLOTS:
        assemble_panels(panels, OUTPUT_DIR / "hurst_baseline_tau_interaction_panels.png")
        shutil.rmtree(temp_root)

    # H x baseline_tau interaction fit separately within each cohort.
    print("\n" + "=" * 70)
    print("H x baseline_tau split by cohort (fit within each cohort)")
    for parcellation in PARCELLATIONS:
        print(f"\n--- {ATLAS_TITLE[parcellation]} ---")
        run_replication(parcellation)


if __name__ == "__main__":
    main()
