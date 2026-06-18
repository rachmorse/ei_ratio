function realign(rest_dir, n_epis, in_prefix)
% Realign all EPIs to the first EPI (SPM12 "Realign: Estimate & Reslice").
% Writes r<in_prefix>*.nii, the rp_<in_prefix>*.txt motion parameters, and a
% mean image.
%
% Args:
%   rest_dir   char, subject rest folder holding the input EPIs
%   n_epis     double, expected EPI count (sanity check)
%   in_prefix  char, input EPI prefix ('af' BACS, 'ADNI' ADNI)

cd(rest_dir);

% Skip if already realigned
[~, ~, done] = dirr(rest_dir, ['\<r', in_prefix, '.*.nii\>'], 'name');
if ~isempty(done)
    disp('Realign already done');
    return;
end

[~, ~, Nifties] = dirr(rest_dir, ['\<', in_prefix, '.*.nii\>'], 'name');
if length(Nifties) ~= n_epis
    error([num2str(length(Nifties)), ': wrong EPI count, expected ', num2str(n_epis)]);
end

% Column cell of filenames (robust to dirr orientation)
matlabbatch{1}.spm.spatial.realign.estwrite.data = {Nifties(:)};

% ESTIMATE (SPM defaults; register to first)
matlabbatch{1}.spm.spatial.realign.estwrite.eoptions.quality = 0.9;
matlabbatch{1}.spm.spatial.realign.estwrite.eoptions.sep     = 4;
matlabbatch{1}.spm.spatial.realign.estwrite.eoptions.fwhm    = 5;
matlabbatch{1}.spm.spatial.realign.estwrite.eoptions.rtm     = 0;
matlabbatch{1}.spm.spatial.realign.estwrite.eoptions.interp  = 5;
matlabbatch{1}.spm.spatial.realign.estwrite.eoptions.wrap    = [0 0 0];
matlabbatch{1}.spm.spatial.realign.estwrite.eoptions.weight  = '';

% RESLICE (all images + mean image)
matlabbatch{1}.spm.spatial.realign.estwrite.roptions.which  = [2 1];
matlabbatch{1}.spm.spatial.realign.estwrite.roptions.interp = 4;
matlabbatch{1}.spm.spatial.realign.estwrite.roptions.wrap   = [0 0 0];
matlabbatch{1}.spm.spatial.realign.estwrite.roptions.mask   = 1;
matlabbatch{1}.spm.spatial.realign.estwrite.roptions.prefix = 'r';

spm_jobman('run', matlabbatch);

end
