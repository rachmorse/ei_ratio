function conn_denoise_subject(jsonfile)
% Run native-space CONN Setup + Denoising for a single subject.
%
% Builds a single-subject CONN project, lets CONN compute scrubbing with 
% its own ART step and applies the denoising. 
%
% The denoising model: White Matter 5 PCs, CSF 5 PCs, realignment 12P
% (6 params plus first derivative), CONN-computed scrubbing, effect of rest
% 2P, linear detrend, RegBP order, high-pass filter at 0.008 Hz.
%
% Args:
%   jsonfile (char): Path to a JSON file with fields:
%       spm_path, conn_path  toolbox paths to add
%       project_file         scratch CONN .mat to create
%       rt                   repetition time in seconds
%       functional           unzipped s8 native smoothed 4D BOLD (.nii)
%       unsmoothed           unzipped native 4D BOLD before smoothing (.nii)
%       structural           native T1 (.nii)
%       grey, white, csf     native tissue maps (.nii)
%       motion               SPM realignment params (rp_*.txt)
%       out_pathfile         text file to write the denoised 4D path into
%       doc_pathfile         (optional) JSON file to write the BIDS documentation
%                            and aCompCor dataset-source verification into

p = jsondecode(fileread(jsonfile));
addpath(p.spm_path);
addpath(p.conn_path);

clear batch;
batch.filename = p.project_file;

% SETUP: define the single subject and run the ART outlier step only. No
% realign, slicetime, normalize, or smooth, because the inputs are already
% preprocessed natively by run_preproc.py and smooth_fmri.py.
batch.Setup.isnew     = 1;
batch.Setup.nsubjects = 1;
batch.Setup.RT        = p.rt;
batch.Setup.functionals{1}{1} = p.functional;
batch.Setup.structurals{1}     = p.structural;

% Register the unsmoothed native 4D as a secondary dataset, so WM/CSF aCompCor
% noise is measured on unsmoothed data. 
batch.Setup.secondarydatasets.functionals_label    = 'unsmoothed volumes';
batch.Setup.secondarydatasets.functionals_type     = 4;          % explicit file
batch.Setup.secondarydatasets.functionals_explicit{1}{1} = p.unsmoothed;

% Subject-specific native tissue maps. CONN resamples them to the functional
% grid before extracting aCompCor noise components. WM/CSF take 16 components
% from the unsmoothed dataset (dataset 1) with covariates regressed out first.
batch.Setup.masks.Grey.files{1}         = p.grey;
batch.Setup.masks.Grey.dimensions       = 1;
batch.Setup.masks.Grey.dataset          = 1;
batch.Setup.masks.White.files{1}        = p.white;
batch.Setup.masks.White.dimensions      = 16;
batch.Setup.masks.White.regresscovariates = 1;
batch.Setup.masks.White.dataset         = 1;
batch.Setup.masks.CSF.files{1}          = p.csf;
batch.Setup.masks.CSF.dimensions        = 16;
batch.Setup.masks.CSF.regresscovariates = 1;
batch.Setup.masks.CSF.dataset           = 1;

% Single resting condition spanning all scans.
batch.Setup.conditions.names        = {'rest'};
batch.Setup.conditions.onsets{1}{1}{1}    = 0;
batch.Setup.conditions.durations{1}{1}{1} = inf;

% Prepare seed-to-voxel only. This keeps the voxel-level denoising that writes
% the denoised 4D file (stores the full voxel-level denoised 4D).
batch.Setup.analyses = 3;
% batch.Setup.analyses = 2;

% Keep the denoised output in native space. voxelresolution 3 means same as
% functionals (native grid and resolution) rather than CONN's default 2 mm
% MNI template, and voxelmask 2 uses a subject-specific implicit mask rather
% than the MNI brainmask.nii.
batch.Setup.voxelresolution = 3;
batch.Setup.voxelmask       = 2;

% Realignment covariate feeds both ART outlier detection and the 12P motion
% confound, so it works regardless of where the functional lives.
batch.Setup.covariates.names        = {'realignment'};
batch.Setup.covariates.files{1}{1}{1} = p.motion;

% ART only. Thresholds [5 0.9] are CONN's intermediate preset (global signal 
% 5 SD, framewise displacement 0.9 mm).
batch.Setup.preprocessing.steps          = {'functional_art'};
batch.Setup.preprocessing.art_thresholds = [5 0.9];

batch.Setup.overwrite = 1;
batch.Setup.done      = 1;

% DENOISING: confound model.
batch.Denoising.confounds.names      = {'White Matter', 'CSF', 'realignment', ...
                                        'scrubbing', 'Effect of rest'};
batch.Denoising.confounds.dimensions = {5, 5, 6, inf, 1};
batch.Denoising.confounds.deriv      = {0, 0, 1, 0, 1};
batch.Denoising.confounds.power      = {1, 1, 1, 1, 1};
batch.Denoising.filter     = [0.008 inf];   % high-pass only, no upper bound
batch.Denoising.detrending = 1;             % linear detrend
batch.Denoising.despiking  = 0;
batch.Denoising.regbp      = 1;             % regression followed by filtering
batch.Denoising.overwrite  = 1;
batch.Denoising.done       = 1;

conn_batch(batch);

% CONN stores the denoised voxel data in its own .mat format, so convert it to
% NIfTI. Our 'rest' condition spans every scan, so its data file Condition001
% holds the full denoised 4D (Condition000 is CONN's whole-session entry).
global CONN_x;
ppdir    = CONN_x.folders.preprocessing;
datafile = fullfile(ppdir, 'DATA_Subject001_Condition001.mat');
if ~exist(datafile, 'file')
    error('conn_denoise_subject:noData', ...
          'Denoised data file not found: %s', datafile);
end
conn_matc2nii(datafile, 0);

% conn_matc2nii names its output after the session, so it writes
% niftiDATA_Subject001_Condition000.nii. Locate it and record its 
% path so to gzip it directly.
nii = dir(fullfile(ppdir, 'niftiDATA_Subject001_Condition000.nii'));
if isempty(nii)
    nii = dir(fullfile(ppdir, 'niftiDATA_Subject001_Condition*.nii'));
end
if isempty(nii)
    error('conn_denoise_subject:noNifti', 'No niftiDATA written in %s', ppdir);
end
niifile = fullfile(nii(1).folder, nii(1).name);
fid = fopen(p.out_pathfile, 'w');
fprintf(fid, '%s', niifile);
fclose(fid);
fprintf('Denoised NIfTI written: %s\n', niifile);

% Read back what CONN actually ran, for the sub's BIDS documentation. 
if isfield(p, 'doc_pathfile')
    try
        doc.conn_version    = CONN_x.ver;
        doc.spm_version     = spm('Ver');
        doc.matlab_version  = version;
        doc.voxelresolution = batch.Setup.voxelresolution;
        doc.voxelmask       = batch.Setup.voxelmask;
        doc.art_thresholds  = batch.Setup.preprocessing.art_thresholds;
        doc.confounds       = batch.Denoising.confounds.names;
        doc.dimensions      = cellfun(@num2str, batch.Denoising.confounds.dimensions, 'uni', 0);
        doc.derivatives     = cell2mat(batch.Denoising.confounds.deriv);
        doc.detrending      = batch.Denoising.detrending;
        doc.regbp           = batch.Denoising.regbp;
        doc.highpass_hz     = batch.Denoising.filter(1);
        doc.roi_names       = CONN_x.Setup.rois.names;
        doc.roi_dataset     = CONN_x.Setup.rois.unsmoothedvolumes;
        doc.primary_functional   = conn_get_functional(1, 1, 0);   % smoothed s8
        doc.secondary_functional = conn_get_functional(1, 1, 1);   % unsmoothed
        fprintf('aCompCor source (dataset 1): %s\n', doc.secondary_functional);
        fid = fopen(p.doc_pathfile, 'w');
        fprintf(fid, '%s', jsonencode(doc));
        fclose(fid);
    catch ME
        fprintf('WARNING: doc capture failed: %s\n', ME.message);
    end
end

end
