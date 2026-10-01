#!/usr/bin/env python3
"""Adds QC or anti amyloid treatment flags for tau PET scans."""

import sys
from pathlib import Path

import pandas as pd

sys.path.insert(0, str(Path(__file__).parent))
from compile_dataset import AMYLOID_MAX_DAYS, load_amyloid

# Configure
REPO_ROOT = Path(__file__).resolve().parent.parent
DATA_PATH = REPO_ROOT / "data/compiled_dataset.csv"
OUT_FILE  = REPO_ROOT / "tables/pet_qc_flags.csv"

# ADNI record of anti amyloid treatment
ANTIAMY_TX = REPO_ROOT / "data/pet_qc/ANTIAMYTX_30Jul2026.csv"

SQUID = Path("/home/jagust/petcore/squid_data_aggregator")
ADNI_QC = SQUID / "adni/csv_tracer_formatted/TAU/ADNI_TAU_2026-07-30.csv"
BACS_QC = SQUID / "bacs/csv_tracer_formatted/FTP/LONI_BACS_FTP_2026-04-07.csv"

# Vars for the final analysis cohort
SAMPLE_VARS = ["hurst_meta_temporal_hemi", "suvr_meta_temporal"]

# Flag 1 approves only primary ROIs (entorhinal, meta temporal, inferior cerebellum) 
# These subs can keep the meta temporal SUVR but not the whole cortex atlases
QC_LABELS = {2: "pass", 1: "partial pass", 0: "fail",
             -1: "not assessed", -2: "cannot be processed"}

# QC done manually seperately for the scans that had not yet been processed.
# These override the export flag
MANUAL_QC = {
}


def load_qc() -> pd.DataFrame:
    """Loads the pipeline QC flag for every tau PET scan in both cohorts.

    Returns:
        pd.DataFrame: One row per scan holding the subject ID, scan date, and QC flag.
    """
    adni = pd.read_csv(ADNI_QC, low_memory=False)
    adni = adni[adni["TRACER"] == "FTP"].rename(columns={"PTID": "id"})
    bacs = pd.read_csv(BACS_QC, low_memory=False).rename(columns={"LBLID": "id"})

    qc = pd.concat([adni, bacs])[["id", "SCANDATE", "qc_flag"]]
    qc["id"] = qc["id"].str.replace("-", "_", regex=False)
    qc["pet_date"] = pd.to_datetime(qc["SCANDATE"]).dt.strftime("%Y-%m-%d")
    return qc.drop_duplicates(["id", "pet_date"]).drop(columns="SCANDATE")


def load_scans() -> pd.DataFrame:
    """Loads every tau PET timepoint belonging to the analysis sample.

    Returns:
        pd.DataFrame: One row per scan of the subjects who have both analysis variables.
    """
    df = pd.read_csv(DATA_PATH, low_memory=False)
    df["id"] = df["id"].str.replace("-", "_", regex=False)
    base = df[df["timepoint"] == 1].dropna(subset=SAMPLE_VARS)
    keep = ["id", "cohort", "timepoint", "pet_date"]
    return df.loc[df["id"].isin(base["id"]), keep].copy()


def load_treatment(ids: list[str]) -> pd.DataFrame:
    """Loads the date each subject first started anti amyloid treatment.

    Args:
        ids (list[str]): Subject IDs in the analysis sample, written with underscores.

    Returns:
        pd.DataFrame: One row per treated subject holding the ID and start date.
    """
    tx = pd.read_csv(ANTIAMY_TX, low_memory=False)
    tx = tx[tx["TXREC"] == 1].copy()
    tx["id"] = tx["PTID"].str.replace("-", "_", regex=False)
    tx = tx[tx["id"].isin(ids)]

    # Some dates are recorded to the year or month only (e.g. 2023-xx-xx)
    tx["tx_start"] = pd.to_datetime(tx["STARTDATE"], errors="coerce")
    partial = tx[tx["tx_start"].isna()]
    if len(partial):
        print("\nUnreadable start dates, check by hand")
        print(partial[["id", "STARTDATE"]].to_string(index=False))

    # A subject can hold several records, the earliest one starts exposure
    return tx.dropna(subset="tx_start").groupby("id", as_index=False)["tx_start"].min()


def amyloid_gaps() -> tuple[pd.DataFrame, int]:
    """Finds the analysis subjects with no amyloid data and looks at their QC flag
    and days from fMRI.

    Returns:
        tuple[pd.DataFrame, int]: One row per subject with no amyloid, holding the
            gap to their nearest usable scan or NA where none is on record, and
            the number of them that lost an otherwise close enough scan to QC.
    """
    base  = pd.read_csv(DATA_PATH, low_memory=False)
    base  = base[base["timepoint"] == 1].dropna(subset=SAMPLE_VARS)
    usable = load_amyloid()
    every  = load_amyloid(apply_qc=False)

    rows, lost_to_qc = [], 0
    for _, sub in base[base["amyloid_status"].isna()].iterrows():
        fmri = pd.Timestamp(sub["fmri_date"])
        kept = (usable.loc[usable["id"] == sub["id"], "amyloid_date"] - fmri).dt.days.abs()
        all_ = (every.loc[every["id"] == sub["id"], "amyloid_date"] - fmri).dt.days.abs()
        rows.append({"id": sub["id"], "cohort": sub["cohort"],
                     "nearest_scan_days": kept.min() if len(kept) else pd.NA})
        # A scan close enough that only QC kept it out
        lost_to_qc += bool(len(all_) and all_.min() <= AMYLOID_MAX_DAYS)
    return pd.DataFrame(rows), lost_to_qc


def main() -> None:
    """Builds the exclusion table for the analysis sample and saves it."""
    scans = load_scans().merge(load_qc(), on=["id", "pet_date"], how="left")
    hand = scans.set_index(["id", "pet_date"]).index.map(MANUAL_QC)
    scans["qc_flag"] = pd.Series(hand, index=scans.index).fillna(scans["qc_flag"])
    scans["qc_result"] = scans["qc_flag"].map(QC_LABELS).fillna("no QC record")

    scans = scans.merge(load_treatment(scans["id"].unique().tolist()), on="id", how="left")
    scans["treated"] = scans["tx_start"].notna() & (
        pd.to_datetime(scans["pet_date"]) > scans["tx_start"])

    # A partial pass only affects the whole brain atlases, a fail or treatment affects all ROIs.
    # Scans still unreviewed or missing from the export are excluded the same way as a fail
    scans["drop_all"]   = scans["treated"] | ~scans["qc_flag"].isin([2, 1])
    scans["drop_atlas"] = scans["drop_all"] | (scans["qc_flag"] == 1)

    # This filter catches every excluded scan
    flagged = scans[scans["drop_atlas"]].sort_values(["id", "timepoint"])

    print(f"Analysis sample: {scans['id'].nunique()} subjects, {len(scans)} scans")
    print(scans["qc_result"].value_counts().to_string())
    print(f"\nScans taken after treatment started: {int(scans['treated'].sum())}")
    print(f"\nScans to exclude: {len(flagged)}")
    print(flagged.to_string(index=False))

    # Amyloid is a covariate, so a gap here only leaves it NaN, the scan still counts
    gaps, lost_to_qc = amyloid_gaps()
    print(f"\nSubjects whose amyloid was excluded by QC: {lost_to_qc}")
    print(f"\nSubjects with no amyloid within {AMYLOID_MAX_DAYS} days of the fMRI: {len(gaps)}")
    print(gaps.to_string(index=False))

    OUT_FILE.parent.mkdir(parents=True, exist_ok=True)
    flagged.to_csv(OUT_FILE, index=False)
    print(f"\nSaved table: {OUT_FILE}  ({len(flagged)} rows)")


if __name__ == "__main__":
    main()
