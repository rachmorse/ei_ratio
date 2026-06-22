function make_4d(rest_dir, subject, coreg_prefix, n_epis, raw_prefix)
% Merge native coregistered EPIs into a 4D file, rename the motion params,
% and clean up intermediate files.
%
% Args:
%   rest_dir      char, subject rest folder
%   subject       char, subject ID
%   coreg_prefix  char, coregistered EPI prefix ('craf' / 'crf')
%   n_epis        double, expected EPI count (sanity check)
%   raw_prefix    char, raw EPI prefix ('f'); STC files are ['a' raw_prefix]

cd(rest_dir);
out = ['4D_', coreg_prefix, subject];

if isfile([out, '.nii'])
    disp('4D already done');
    return;
end

system(['fslmerge -t ', out, '.nii ', coreg_prefix, '*.nii']);
if isfile([out, '.nii.gz'])
    if system(['gunzip -f ', out, '.nii.gz']) ~= 0   % retry once on transient NFS error
        system(['gunzip -f ', out, '.nii.gz']);
    end
end

% Rename the realignment-parameter file to match the 4D
rp = dir(fullfile(rest_dir, 'rp_*.txt'));
if ~isempty(rp)
    movefile(fullfile(rest_dir, rp(1).name), ...
             fullfile(rest_dir, ['rp_4D_', coreg_prefix, subject, '.txt']));
end

% Delete STC files (BACS only; -f so it is a no-op when STC was skipped)
system(['rm -f a', raw_prefix, subject, '*.nii']);

% Tar original raw files, then delete them
[~, ~, Nifties] = dirr(rest_dir, ['\<', raw_prefix, '.*nii\>'], 'name');
if length(Nifties) ~= n_epis
    error([subject, ' has wrong number of EPIs: ', num2str(length(Nifties))]);
end
tar(fullfile(rest_dir, [raw_prefix, subject, '_all.tgz']), Nifties);
for N = 1:length(Nifties)
    delete(Nifties{N});
end

% Tar coregistered files, then delete them
[~, ~, Coreg] = dirr(rest_dir, ['\<', coreg_prefix, '.*nii\>'], 'name');
if length(Coreg) ~= n_epis
    error([subject, ' has wrong number of EPIs: ', num2str(length(Coreg))]);
end
tar(fullfile(rest_dir, [coreg_prefix, subject, '_all.tgz']), Coreg);
for N = 1:length(Coreg)
    delete(Coreg{N});
end

end
