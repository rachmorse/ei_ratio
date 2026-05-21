import subprocess
from pathlib import Path

TIMESERIES_DIR  = Path('/home/rachel/Desktop/schaefer_analysis/timeseries_data/native_space/ses-01')
TIMESERIES_FILE = 'sub-*_ses-01_subcortical_schaefer200_timeseries.csv'
OUTPUT_DIR      = Path('/home/rachel/Desktop/schaefer_analysis/hurst_results/ses-01')
NONFRACTAL_PATH = '/home/rachel/Desktop/hurst_exponent/software/nonfractal'
WMTSA_PATH      = '/home/rachel/Desktop/hurst_exponent/software/wmtsa-matlab-0.2.6/wmtsa'

OUTPUT_DIR.mkdir(parents=True, exist_ok=True)

for csv_file in sorted(TIMESERIES_DIR.glob(TIMESERIES_FILE)):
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
