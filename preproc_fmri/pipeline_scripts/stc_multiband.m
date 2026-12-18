function stc_multiband(rest_dir, slice_times_mat, n_slices, tr, n_epis, in_prefix)
% Slice-timing correction. Each corrected frame is then reoriented to standard and recentered.
% Corrects <in_prefix>*.nii -> a<in_prefix>*.nii (SPM 'a' prefix).
%
% Args:
%   rest_dir         char, subject rest folder holding the input EPIs
%   slice_times_mat  char, .mat with variable `slice_time` (ms)
%   n_slices         double, number of slices
%   tr               double, repetition time (s)
%   n_epis           double, expected EPI count (sanity check)
%   in_prefix        char, input EPI prefix (e.g., 'f')

cd(rest_dir);

% Skip if already done
if ~isempty(list_epis(rest_dir, ['a', in_prefix]))
    disp('STC already done');
    return;
end

Nifties = list_epis(rest_dir, in_prefix, n_epis);

% Slice times (ms). Reference = middle slice in acquisition time
S = load(slice_times_mat);
slice_time = S.slice_time(:);
refslice = 500;

j{1}.temporal{1}.st(1).nslices  = n_slices;
j{1}.temporal{1}.st(1).tr       = tr;
j{1}.temporal{1}.st(1).ta       = 0;          % 0 because explicit slice times are given
j{1}.temporal{1}.st(1).so       = slice_time';
j{1}.temporal{1}.st(1).refslice = refslice;
j{1}.temporal{1}.st(1).scans    = {Nifties(:)};
spm_jobman('run', j);

% Reorient to standard and recenter each corrected frame
A = list_epis(rest_dir, ['a', in_prefix]);
for ii = 1:length(A)
    f = A{ii};
    run_cmd(['fslreorient2std ', f, ' ', f]);
    run_cmd(['gunzip -f ', f, '.gz']);
    set_origin_to_center(f);
end

end


function set_origin_to_center(file)
% Move the origin of an image to its center voxel. Only the header changes.
%
% Args:
%   file  char, image to recenter

V = spm_vol(file);
center = V(1).dim / 2 + 0.5;
mat = V(1).mat;
mat(1:3, 4) = -mat(1:3, 1:3) * center';
[V.mat] = deal(mat);
spm_create_vol(V);

end
