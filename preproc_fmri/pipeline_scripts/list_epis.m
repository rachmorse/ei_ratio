function files = list_epis(rest_dir, prefix, n_epis)
% List the EPI frames in rest_dir whose names start with prefix.
%
% Args:
%   rest_dir  char, subject rest folder
%   prefix    char, EPI prefix (e.g., 'af')
%   n_epis    double, expected EPI count (optional). Errors if the count differs

listing = dir(fullfile(rest_dir, [prefix, '*.nii']));
files = cellfun(@(name) [rest_dir, filesep, name], {listing.name}, 'UniformOutput', false);
if nargin > 2 && length(files) ~= n_epis
    error('list_epis:count', '%s: %d EPIs with prefix %s, expected %d', ...
          rest_dir, length(files), prefix, n_epis);
end

end
