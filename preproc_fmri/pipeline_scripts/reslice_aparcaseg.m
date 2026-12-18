function reslice_aparcaseg(struct_dir, mean_func, aparc_file)
% Reslice the native aparc+aseg to the rest resolution (nearest-neighbour).
%
% Args:
%   struct_dir  char, subject struct folder
%   mean_func   char, mean functional defining the target grid
%   aparc_file  char, native <subject>_raparc+aseg.nii

cd(struct_dir);
if ~isempty(dir('reslicedtorest_*raparc+aseg.nii'))
    disp('Reslice already done');
    return;
end

matlabbatch{1}.spm.spatial.coreg.write.ref             = {mean_func};
matlabbatch{1}.spm.spatial.coreg.write.source          = {aparc_file};
matlabbatch{1}.spm.spatial.coreg.write.roptions.interp = 0;   % nearest neighbour
matlabbatch{1}.spm.spatial.coreg.write.roptions.wrap   = [0 0 0];
matlabbatch{1}.spm.spatial.coreg.write.roptions.mask   = 0;
matlabbatch{1}.spm.spatial.coreg.write.roptions.prefix = 'reslicedtorest_';

spm_jobman('run', matlabbatch);

end
