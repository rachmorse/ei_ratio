function make_4d(rest_dir, subject, coreg_prefix, n_epis, raw_prefix)
% Merge native coregistered EPIs into a 4D file, rename the motion params,
% and clean up intermediate files.
%
% Args:
%   rest_dir      char, subject rest folder
%   subject       char, subject ID
%   coreg_prefix  char, coregistered EPI prefix ('craf' / 'crf')
%   n_epis        double, expected EPI count (sanity check)
%   raw_prefix    char, raw EPI prefix ('f'). STC files are ['a' raw_prefix]

cd(rest_dir);
out = ['4D_', coreg_prefix, subject];

if isfile([out, '.nii.gz'])
    disp('4D already done');
    return;
end

% Keep the 4D gz. smooth_fmri.py then unzips to local scratch (because ADNI 2GB /home/jagust/ write fails)
run_cmd(['fslmerge -t ', out, '.nii ', coreg_prefix, '*.nii']);

% Rename the realignment-parameter file to match the 4D
rp = dir(fullfile(rest_dir, 'rp_*.txt'));
if ~isempty(rp)
    movefile(fullfile(rest_dir, rp(1).name), ...
             fullfile(rest_dir, ['rp_4D_', coreg_prefix, subject, '.txt']));
end

% Delete STC files (BACS only. -f makes it a no-op when STC was skipped)
run_cmd(['rm -f a', raw_prefix, subject, '*.nii']);

% Tar the original raw files and delete them
Nifties = list_epis(rest_dir, raw_prefix, n_epis);
tar(fullfile(rest_dir, [raw_prefix, subject, '_all.tgz']), Nifties);
for N = 1:length(Nifties)
    delete(Nifties{N});
end

% Tar the coregistered files and delete them
Coreg = list_epis(rest_dir, coreg_prefix, n_epis);
tar(fullfile(rest_dir, [coreg_prefix, subject, '_all.tgz']), Coreg);
for N = 1:length(Coreg)
    delete(Coreg{N});
end

end
