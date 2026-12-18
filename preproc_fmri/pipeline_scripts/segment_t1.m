function segment_t1(t1_file, tpm_path)
% Segment the native T1 into native GM/WM/CSF (c1/c2/c3) for CONN aCompCor.
%
% Args:
%   t1_file   char, native T1 (<subject>_rnu.nii)
%   tpm_path  char, SPM TPM.nii tissue priors

[d, ~, ~] = fileparts(t1_file);
if ~isempty(dir(fullfile(d, 'c1*.nii')))
    disp('Segment already done');
    return;
end

matlabbatch{1}.spm.spatial.preproc.channel.vols     = {t1_file};
matlabbatch{1}.spm.spatial.preproc.channel.biasreg  = 0.001;
matlabbatch{1}.spm.spatial.preproc.channel.biasfwhm = 60;
matlabbatch{1}.spm.spatial.preproc.channel.write    = [0 0];

% GM/WM/CSF kept native only (no DARTEL import, native pipeline). Classes 4-6 none
ngaus  = [1 1 2 3 4 2];
native = {[1 0], [1 0], [1 0], [0 0], [0 0], [0 0]};
for k = 1:6
    matlabbatch{1}.spm.spatial.preproc.tissue(k).tpm    = {[tpm_path, ',', num2str(k)]};
    matlabbatch{1}.spm.spatial.preproc.tissue(k).ngaus  = ngaus(k);
    matlabbatch{1}.spm.spatial.preproc.tissue(k).native = native{k};
    matlabbatch{1}.spm.spatial.preproc.tissue(k).warped = [0 0];
end

matlabbatch{1}.spm.spatial.preproc.warp.mrf     = 1;
matlabbatch{1}.spm.spatial.preproc.warp.cleanup = 1;
matlabbatch{1}.spm.spatial.preproc.warp.reg     = [0 0.001 0.5 0.05 0.2];
matlabbatch{1}.spm.spatial.preproc.warp.affreg  = 'mni';
matlabbatch{1}.spm.spatial.preproc.warp.fwhm    = 0;
matlabbatch{1}.spm.spatial.preproc.warp.samp    = 2;
matlabbatch{1}.spm.spatial.preproc.warp.write   = [0 0];

spm_jobman('run', matlabbatch);

end
