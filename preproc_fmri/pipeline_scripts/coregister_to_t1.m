function coregister_to_t1(rest_dir, struct_dir, subject, t1_file, n_epis, in_prefix)
% Coregister realigned EPIs to the native T1 (estimate only), rename
% r<x> -> cr<x>, and write the mean functional into struct_dir.
%
% Args:
%   rest_dir    char, subject rest folder holding the realigned EPIs
%   struct_dir  char, subject struct folder (mean functional output)
%   subject     char, subject ID (used in the mean-functional filename)
%   t1_file     char, native T1 (<subject>_rnu.nii) used as reference
%   n_epis      double, expected EPI count (sanity check)
%   in_prefix   char, realigned EPI prefix ('raf' BACS, 'rADNI' ADNI)

cd(rest_dir);
out_prefix = ['c', in_prefix];

% Skip if already coregistered
[~, ~, done] = dirr(rest_dir, ['\<', out_prefix, '.*.nii\>'], 'name');
if ~isempty(done)
    disp('Coreg already done');
    return;
end

% Check for correct number of realigned EPIs before coregistration
[~, ~, Nifties] = dirr(rest_dir, ['\<', in_prefix, '.*.nii\>'], 'name');
if length(Nifties) ~= n_epis
    error([num2str(length(Nifties)), ': wrong EPI count, expected ', num2str(n_epis)]);
end

% Match the first EPI to the T1, keep all other EPIs in alignment
other = Nifties(2:end);
matlabbatch{1}.spm.spatial.coreg.estimate.ref    = {t1_file};
matlabbatch{1}.spm.spatial.coreg.estimate.source = Nifties(1);
matlabbatch{1}.spm.spatial.coreg.estimate.other  = other(:);
matlabbatch{1}.spm.spatial.coreg.estimate.eoptions.cost_fun = 'nmi';
matlabbatch{1}.spm.spatial.coreg.estimate.eoptions.sep      = [4 2];
matlabbatch{1}.spm.spatial.coreg.estimate.eoptions.tol      = ...
    [0.02 0.02 0.02 0.001 0.001 0.001 0.01 0.01 0.01 0.001 0.001 0.001];
matlabbatch{1}.spm.spatial.coreg.estimate.eoptions.fwhm     = [7 7];
spm_jobman('run', matlabbatch);

% Rename coregistered frames (headers already updated in place)
system(['rename ', in_prefix, ' ', out_prefix, ' *.nii']);

% Mean functional in struct_dir
[~, ~, Coreg] = dirr(rest_dir, ['\<', out_prefix, '.*.nii\>'], 'name');
if length(Coreg) ~= n_epis
    error([num2str(length(Coreg)), ': wrong EPI count after rename, expected ', num2str(n_epis)]);
end
meanFunc = [struct_dir, filesep, out_prefix, subject, '_meanFunc_rest.nii'];
spm_mean_tool(char(Coreg), meanFunc, 'computing mean functional image');

end
