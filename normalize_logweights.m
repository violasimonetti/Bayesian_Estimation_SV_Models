function w_norm = normalize_logweights(logw)
% PURPOSE: turns log-weights into normalized weights.

% INPUTS:
% - logw: (M x 1) where M number of MCMC draws minus burn in, vector of
% importance weights.

% OUTPUTS:
% - w_norm: (M x 1) vector of normalized draws.


    logw = logw(:);
    a = max(logw);
    w = exp(logw - a); % for numerical stability, subtracting the same constant from all log weights do not change the normalized weights
    w_norm = w / sum(w);
end