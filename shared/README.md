# shared

- `dk_atlas.py`: Holds the Desikan-Killiany, including the meta temporal and PFC, labels and region names.
- `fmri_preproc.py`: Holds the SPM file prefix of each cohort and builds each subject's preprocessing file paths.
- `log_utils.py`: Sets up logging, writes each run's log to `logs/<code folder>/`, and builds the summary of failed subjects.
- `roi_extraction.py`: Loads an atlas and image and extracts one value per atlas ROI.
- `surface_utils.py`: Holds the final analysis cohort and the figure layout shared by the brain surface figures.
