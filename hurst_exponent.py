import os
import subprocess
from pathlib import Path

COHORTS  = ['adni', 'bacs']  # Options: "bbhi", "bbhi senior", "adni", "bacs"
ATLASES  = ['schaefer400']  # Options: "schaefer400", "desikan_killiany"
SESSIONS = ["1"]             # Options: "1", "2"

BBHI_ROOT  = "/home/rachel/Desktop/"
OTHER_ROOT = "/home/jagust/rmorse/Desktop/"
ROOT = BBHI_ROOT if os.path.exists(BBHI_ROOT) else OTHER_ROOT

NONFRACTAL_PATH = Path(ROOT) / "hurst_exponent" / "software" / "nonfractal"
WMTSA_PATH      = Path(ROOT) / "hurst_exponent" / "software" / "wmtsa-matlab-0.2.6" / "wmtsa"

for atlas in ATLASES:
    timeseries_dir  = Path(ROOT + "hurst_exponent/data/{atlas}/timeseries/".format(atlas=atlas))
    timeseries_file = 'ses-0{ses}/*_ses-0{ses}_{atlas}_timeseries.csv'.format(ses=SESSIONS[0], atlas=atlas)
    output_dir      = Path(ROOT + "hurst_exponent/data/{atlas}/hurst_exponent/".format(atlas=atlas))

    print(f"\n=== Atlas: {atlas} ===")
    print(f"ROOT:       {ROOT}")
    print(f"OUTPUT_DIR: {output_dir}")

    csv_files = sorted(timeseries_dir.glob(timeseries_file))
    print(f"Timeseries files found: {len(csv_files)}")

    output_dir.mkdir(parents=True, exist_ok=True)

    for csv_file in csv_files:
        ses = csv_file.parent.name  # e.g. ses-01
        subj = csv_file.name.split(f'_{ses}')[0]
        out_file = output_dir / f'{subj}_{ses}_{atlas}_hurst_results.csv'

        if out_file.exists():
            print(f'  Skipping {subj} (already done)')
            continue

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

print('\nDone processing!')
