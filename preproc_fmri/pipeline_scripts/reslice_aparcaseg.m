function reslice_aparcaseg(struct_dir, subject, mean_func, aparc_file, lut_path)
% Reslice the native aparc+aseg to the rest resolution (nearest-neighbour).
% Also links the FreeSurfer LUT alongside for CONN label lookups.
%
% Args:
%   struct_dir  char, subject struct folder
%   subject     char, subject ID
%   mean_func   char, mean functional defining the target grid
%   aparc_file  char, native <subject>_raparc+aseg.nii
%   lut_path    char, FreeSurferColorLUT.txt

cd(struct_dir);
if ~isempty(dir('reslicedtorest_*raparc+aseg.nii'))
    disp('Reslice already done');
    return;
end

% LUT alongside for CONN label lookups
run_cmd(['ln -sf ', lut_path, ' ./', subject, '_raparc+aseg.txt']);

matlabbatch{1}.spm.spatial.coreg.write.ref             = {mean_func};
matlabbatch{1}.spm.spatial.coreg.write.source          = {aparc_file};
matlabbatch{1}.spm.spatial.coreg.write.roptions.interp = 0;   % nearest neighbour
matlabbatch{1}.spm.spatial.coreg.write.roptions.wrap   = [0 0 0];
matlabbatch{1}.spm.spatial.coreg.write.roptions.mask   = 0;
matlabbatch{1}.spm.spatial.coreg.write.roptions.prefix = 'reslicedtorest_';

spm_jobman('run', matlabbatch);

end
