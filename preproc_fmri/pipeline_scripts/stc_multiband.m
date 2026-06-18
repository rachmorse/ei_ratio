function stc_multiband(rest_dir, slice_times_mat, n_slices, tr, n_epis, in_prefix)
% Slice-timing correction, then reorient-to-standard and recenter.
% Corrects <in_prefix>*.nii -> a<in_prefix>*.nii (SPM 'a' prefix).
%
% Args:
%   rest_dir         char, subject rest folder holding the input EPIs
%   slice_times_mat  char, .mat with variable `slice_time` (ms)
%   n_slices         double, number of slices
%   tr               double, repetition time (s)
%   n_epis           double, expected EPI count (sanity check)
%   in_prefix        char, input EPI prefix (e.g. 'f')

cd(rest_dir);

% Skip if already done
[~, ~, done] = dirr(rest_dir, ['\<a', in_prefix, '.*.nii\>'], 'name');
if ~isempty(done)
    disp('STC already done');
    return;
end

[~, ~, Nifties] = dirr(rest_dir, ['\<', in_prefix, '.*.nii\>'], 'name');
if length(Nifties) ~= n_epis
    error([num2str(length(Nifties)), ': wrong EPI count, expected ', num2str(n_epis)]);
end

% Slice times (ms); reference = middle slice in acquisition time
S = load(slice_times_mat);
slice_time = S.slice_time(:);
refslice = 500;

j{1}.temporal{1}.st(1).nslices  = n_slices;
j{1}.temporal{1}.st(1).tr       = tr;
j{1}.temporal{1}.st(1).ta       = 0;          % 0 since explicit slice times given
j{1}.temporal{1}.st(1).so       = slice_time';
j{1}.temporal{1}.st(1).refslice = refslice;
j{1}.temporal{1}.st(1).scans    = {Nifties(:)};
spm_jobman('run', j);

% Reorient to standard and recenter each corrected frame
[~, ~, A] = dirr(rest_dir, ['\<a', in_prefix, '.*.nii\>'], 'name');
for ii = 1:length(A)
    f = A{ii};
    system(['fslreorient2std ', f, ' ', f]);
    system(['gunzip -f ', f, '.gz']);
    SetOriginToCenter_spm12(f);
end

end
