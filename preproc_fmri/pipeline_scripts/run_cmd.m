function run_cmd(cmd)
% Run a shell command and error if it exits non-zero.
%
% Args:
%   cmd  char, shell command

status = system(cmd);
if status ~= 0
    error('run_cmd:failed', 'Command failed with exit status %d: %s', status, cmd);
end

end
