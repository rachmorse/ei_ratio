import os
import subprocess
from pathlib import Path

COHORTS  = ['adni', 'bacs']  # Options: "bbhi", "bbhi senior", "adni", "bacs"
ATLAS    = 'schaefer400'     # Options: "schaefer400", "desikan_killiany"
SESSIONS = ["1"]             # Options: "1", "2"

BBHI_ROOT  = "/home/rachel/Desktop/"
OTHER_ROOT = "/home/jagust/rmorse/Desktop/"
ROOT = BBHI_ROOT if os.path.exists(BBHI_ROOT) else OTHER_ROOT

TIMESERIES_DIR  = Path(ROOT + "hurst_exponent/data/{atlas}/timeseries/".format(atlas=ATLAS))
TIMESERIES_FILE = 'ses-0{ses}/*_ses-0{ses}_{atlas}_timeseries.csv'.format(ses=SESSIONS[0], atlas=ATLAS)
OUTPUT_DIR      = Path(ROOT + "hurst_exponent/data/{atlas}/hurst_exponent/".format(atlas=ATLAS))

NONFRACTAL_PATH = Path(ROOT) / "hurst_exponent" / "software" / "nonfractal"
WMTSA_PATH      = Path(ROOT) / "hurst_exponent" / "software" / "wmtsa-matlab-0.2.6" / "wmtsa"

print(f"ROOT:            {ROOT}")
print(f"OUTPUT_DIR:      {OUTPUT_DIR}")
csv_files = sorted(TIMESERIES_DIR.glob(TIMESERIES_FILE))
print(f"\nTimeseries files found: {len(csv_files)}")

OUTPUT_DIR.mkdir(parents=True, exist_ok=True)

for csv_file in csv_files:
    subj = csv_file.name.split('_ses-01')[0]
    out_file = OUTPUT_DIR / f'{subj}_ses-01_hurst_results.csv'

    if out_file.exists():
        print(f'Skipping {subj} (already done)')
        continue

    print(f'Processing {subj}...')

    matlab_cmd = (
        f"addpath(genpath('{NONFRACTAL_PATH}')); "
        f"addpath(genpath('{WMTSA_PATH}')); "
        f"X = readmatrix('{csv_file}'); "
        f"[H,~,~] = bfn_mfin_ml(X,'filter','Haar','lb',[-0.5,0],'ub',[1.5,10]); "
        f"writematrix(H', '{out_file}');"
    )

    # In the output: 
        # q = ROI #
        # signew3 = varience
        # fval = likelihood score for the fitted d (lower = better fit)
        # Rep. = number of iterations for the optimizer to converge on d
    result = subprocess.run(
        ['matlab', '-nodisplay', '-nosplash', '-batch', matlab_cmd]
    )

    if result.returncode != 0:
        print(f'  ERROR for {subj} (see output above)')

print('Done processing!')
