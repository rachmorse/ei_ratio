import os
import re
import subprocess
from multiprocessing import Pool
from pathlib import Path
from typing import Literal

COHORTS:  list[Literal["bbhi", "bbhi senior", "adni", "bacs"]] = ['adni', 'bacs']
ATLASES:  list[Literal["schaefer100", "schaefer400", "desikan_killiany"]] = ['schaefer400', 'desikan_killiany']
SESSIONS: list[Literal["1", "2"]] = ["1"]
MULTI     = True
N_WORKERS = 20

BBHI_ROOT  = "/home/rachel/Desktop/"
OTHER_ROOT = "/home/jagust/rmorse/Desktop/"
ROOT = BBHI_ROOT if os.path.exists(BBHI_ROOT) else OTHER_ROOT

EXPECTED_ROWS = {
    'schaefer100':      100,
    'schaefer400':      400,
    'desikan_killiany': 82,
}

NONFRACTAL_PATH = Path(ROOT) / "hurst_exponent" / "software" / "nonfractal"
WMTSA_PATH      = Path(ROOT) / "hurst_exponent" / "software" / "wmtsa-matlab-0.2.6" / "wmtsa"


def _get_cohort(subj: str) -> str | None:
    """Determine cohort based on subject ID.

    Args:
        subj (str): Subject ID string.

    Returns:
        str | None: Cohort name or None if unknown.
    """
    if "_S_" in subj:
        return "adni"
    if subj.startswith("B"):
        return "bacs"
    m = re.match(r"sub-(\d+)", subj)
    if m:
        return "bbhi" if int(m.group(1)) > 6000 else "bbhi senior"
    return None


def process_subject(csv_file: Path, atlas: str, ses_dir: str, out_file: Path) -> None:
    """Run the MATLAB Hurst exponent estimation for a single subject.

    Args:
        csv_file (Path): Path to the subject's timeseries CSV.
        atlas (str): Atlas name (e.g., 'schaefer400').
        ses_dir (str): Session directory name (e.g., 'ses-01').
        out_file (Path): Path where the hurst results CSV will be written.
    """
    subj = csv_file.name.split(f'_{ses_dir}')[0]

    # Check if output file already exists and has expected number of rows
    if out_file.exists():
        actual_rows = sum(1 for _ in open(out_file))
        if actual_rows >= EXPECTED_ROWS[atlas]:
            print(f'  Skipping {subj} (already done)')
            return
        print(f'  Re-processing {subj} (incomplete: {actual_rows}/{EXPECTED_ROWS[atlas]} rows)')

    print(f'  Processing {subj}...')

    matlab_cmd = (
        f"addpath(genpath('{NONFRACTAL_PATH}')); "
        f"addpath(genpath('{WMTSA_PATH}')); "
        f"X = readmatrix('{csv_file}'); "
        f"[H,~,~] = bfn_mfin_ml(X,'filter','Haar','lb',[-0.5,0],'ub',[1.5,10]); "
        f"writematrix(H', '{out_file}');"
    )

    # In the output:
        # q = ROI #
        # signew3 = variance
        # fval = likelihood score for the fitted d (lower = better fit)
        # Rep. = number of iterations for the optimizer to converge on d
    result = subprocess.run(
        ['matlab', '-nodisplay', '-nosplash', '-batch', matlab_cmd]
    )

    if result.returncode != 0:
        print(f'  ERROR for {subj} (see output above)')


def main():
    for atlas in ATLASES:
        for ses in SESSIONS:
            timeseries_dir  = Path(ROOT + "hurst_exponent/data/{atlas}/native_space/timeseries/".format(atlas=atlas))
            timeseries_file = 'ses-0{ses}/*_ses-0{ses}_{atlas}_timeseries.csv'.format(ses=ses, atlas=atlas)
            output_dir      = Path(ROOT + "hurst_exponent/data/{atlas}/native_space/hurst_exponent/".format(atlas=atlas))

            print(f"\n=== Atlas: {atlas}, Session: {ses} ===")
            print(f"ROOT:       {ROOT}")
            print(f"OUTPUT_DIR: {output_dir}")

            csv_files = sorted(timeseries_dir.glob(timeseries_file))
            print(f"Timeseries files found: {len(csv_files)}")

            output_dir.mkdir(parents=True, exist_ok=True)

            args = []
            for csv_file in csv_files:
                ses_dir = csv_file.parent.name  # e.g. ses-01
                subj = csv_file.name.split(f'_{ses_dir}')[0]

                if COHORTS and _get_cohort(subj) not in COHORTS:
                    continue

                out_file = output_dir / f'{subj}_{ses_dir}_{atlas}_hurst_results.csv'
                args.append((csv_file, atlas, ses_dir, out_file))

            if MULTI:
                with Pool(N_WORKERS) as pool:
                    pool.starmap(process_subject, args)
            else:
                for arg in args:
                    process_subject(*arg)

    print('\nDone processing!')


if __name__ == "__main__":
    main()
