"""Adds QC or anti amyloid treatment flags for tau PET scans and reports the subjects with no usable amyloid scan."""

import logging
import sys
from pathlib import Path

import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
from config import (
    ADNI_TAU_QC,
    AMYLOID_MAX_DAYS,
    ANTIAMY_TX,
    BACS_TAU_QC,
    COMPILED_DATASET,
    MANUAL_TAU_QC,
    PET_QC_FLAGS,
    PET_QC_PASS,
    SAMPLE_VARS,
)
from shared.log_utils import run_log_path, setup_logging

# Import functions from compile_dataset.py
sys.path.insert(0, str(Path(__file__).resolve().parent))
from compile_dataset import load_amyloid

# Configure
DEBUG = False  # Show debug messages

# Subjects with baseline H and tau. Amyloid is left out to report the subjects who have none
QC_SAMPLE_VARS = [var for var in SAMPLE_VARS if var != "amyloid_centiloids"]

# Flag 1 approves only primary ROIs (entorhinal, meta temporal, inferior cerebellum)
# These subs can keep the meta temporal SUVR but not the whole cortex atlases
QC_LABELS = {2: "pass", 1: "partial pass", 0: "fail", -1: "not assessed", -2: "cannot be processed"}

logger = logging.getLogger(__name__)


def underscore_ids(ids: pd.Series) -> pd.Series:
    """Writes subject IDs with underscores to match the QC exports (e.g., B00-001 becomes B00_001).

    Args:
        ids: Subject IDs.

    Returns:
        The IDs with every hyphen replaced by an underscore.
    """
    return ids.str.replace("-", "_", regex=False)


def load_qc() -> pd.DataFrame:
    """Loads the pipeline QC flag for every tau PET scan in both cohorts.

    Returns:
        One row per scan holding the subject ID, scan date, and QC flag.
    """
    adni = pd.read_csv(ADNI_TAU_QC, low_memory=False)
    adni = adni[adni["TRACER"] == "FTP"].rename(columns={"PTID": "id"})
    bacs = pd.read_csv(BACS_TAU_QC, low_memory=False).rename(columns={"LBLID": "id"})

    qc = pd.concat([adni, bacs])[["id", "SCANDATE", "qc_flag"]]
    qc["id"] = underscore_ids(qc["id"])
    qc["pet_date"] = pd.to_datetime(qc["SCANDATE"]).dt.strftime("%Y-%m-%d")
    return qc.drop_duplicates(["id", "pet_date"]).drop(columns="SCANDATE")


def load_manual_qc() -> dict[tuple[str, str], int]:
    """Loads the QC done manually separately for the scans that had not yet been processed.

    Returns:
        The QC flag of each scan keyed by subject ID and scan date.
    """
    manual = pd.read_csv(MANUAL_TAU_QC, dtype={"id": str, "pet_date": str})
    return manual.set_index(["id", "pet_date"])["qc_flag"].to_dict()


def load_scans() -> pd.DataFrame:
    """Loads every tau PET timepoint belonging to the analysis sample.

    Returns:
        One row per scan of the subjects who have both analysis variables.
    """
    df = pd.read_csv(COMPILED_DATASET, low_memory=False)
    df["id"] = underscore_ids(df["id"])
    base = df[df["timepoint"] == 1].dropna(subset=QC_SAMPLE_VARS)
    keep = ["id", "cohort", "timepoint", "pet_date"]
    return df.loc[df["id"].isin(base["id"]), keep].copy()


def load_treatment(ids: list[str]) -> pd.DataFrame:
    """Loads the date each subject first started anti amyloid treatment.

    Args:
        ids: Subject IDs in the analysis sample, written with underscores.

    Returns:
        One row per treated subject holding the ID and start date.
    """
    tx = pd.read_csv(ANTIAMY_TX, low_memory=False)
    tx = tx[tx["TXREC"] == 1].copy()
    tx["id"] = underscore_ids(tx["PTID"])
    tx = tx[tx["id"].isin(ids)]

    # Some dates are recorded to the year or month only (e.g., 2023-xx-xx)
    tx["tx_start"] = pd.to_datetime(tx["STARTDATE"], errors="coerce")
    partial = tx[tx["tx_start"].isna()]
    if len(partial):
        logger.warning(f"Unreadable start dates, check by hand:\n{partial[['id', 'STARTDATE']].to_string(index=False)}")

    # A subject can hold several records. The earliest one starts exposure
    return tx.dropna(subset="tx_start").groupby("id", as_index=False)["tx_start"].min()


def amyloid_gaps() -> tuple[pd.DataFrame, int]:
    """Finds the analysis subjects with no amyloid data and looks at their QC flag and days from fMRI.

    Returns:
        One row per subject with no amyloid, holding the gap to their nearest usable scan
        or NA where none is on record, and the number of them that lost an otherwise close
        enough scan to QC.
    """
    base = pd.read_csv(COMPILED_DATASET, low_memory=False)
    base = base[base["timepoint"] == 1].dropna(subset=QC_SAMPLE_VARS)
    usable = load_amyloid()
    every = load_amyloid(apply_qc=False)

    rows, lost_to_qc = [], 0
    for _, sub in base[base["amyloid_status"].isna()].iterrows():
        fmri = pd.Timestamp(sub["fmri_date"])
        kept = (usable.loc[usable["id"] == sub["id"], "amyloid_date"] - fmri).dt.days.abs()
        all_ = (every.loc[every["id"] == sub["id"], "amyloid_date"] - fmri).dt.days.abs()
        rows.append({"id": sub["id"], "cohort": sub["cohort"], "nearest_scan_days": kept.min() if len(kept) else pd.NA})
        # A scan close enough that only QC kept it out
        lost_to_qc += bool(len(all_) and all_.min() <= AMYLOID_MAX_DAYS)
    return pd.DataFrame(rows), lost_to_qc


def main() -> None:
    """Builds the exclusion table for the analysis sample and saves it."""
    setup_logging(run_log_path(__file__, "pet_qc_flags", None), DEBUG)

    scans = load_scans().merge(load_qc(), on=["id", "pet_date"], how="left")
    # The manual QC overrides the export flag
    hand = scans.set_index(["id", "pet_date"]).index.map(load_manual_qc())
    scans["qc_flag"] = pd.Series(hand, index=scans.index).fillna(scans["qc_flag"])
    scans["qc_result"] = scans["qc_flag"].map(QC_LABELS).fillna("no QC record")

    scans = scans.merge(load_treatment(scans["id"].unique().tolist()), on="id", how="left")
    scans["treated"] = scans["tx_start"].notna() & (pd.to_datetime(scans["pet_date"]) > scans["tx_start"])

    # A partial pass only affects the whole brain atlases. A fail or treatment affects all ROIs
    # Scans missing from the export have no QC record and apply_qc_exclusions.py removes them
    scans["drop_all"] = scans["treated"] | ~scans["qc_flag"].isin(PET_QC_PASS)
    scans["drop_atlas"] = scans["drop_all"] | (scans["qc_flag"] == 1)

    # This filter catches every excluded scan
    flagged = scans[scans["drop_atlas"]].sort_values(["id", "timepoint"])

    print(f"Analysis sample: {scans['id'].nunique()} subjects, {len(scans)} scans")
    print(scans["qc_result"].value_counts().to_string())
    print(f"\nScans taken after treatment started: {int(scans['treated'].sum())}")
    print(f"\nScans to exclude: {len(flagged)}")
    print(flagged.to_string(index=False))

    # Amyloid is a covariate. A gap here only leaves it NaN and the scan still counts
    gaps, lost_to_qc = amyloid_gaps()
    print(f"\nSubjects whose amyloid was excluded by QC: {lost_to_qc}")
    print(f"\nSubjects with no amyloid within {AMYLOID_MAX_DAYS} days of the fMRI: {len(gaps)}")
    print(gaps.to_string(index=False))

    PET_QC_FLAGS.parent.mkdir(parents=True, exist_ok=True)
    flagged.to_csv(PET_QC_FLAGS, index=False)
    print(f"\nSaved table: {PET_QC_FLAGS}  ({len(flagged)} rows)")


if __name__ == "__main__":
    main()
