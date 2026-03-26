function logw = log_importance_weight_sv(y, h, c, q, m, v2)
% PURPOSE: This function computes log-weights for the re-weighting
% procedure: log w = log f(y|h) - log k(y*|h).

% INPUTS:
% - y: (T x 1) vector of observations,
% - c: (scalar) constant for y^* = log(y) + c,
% - q: (K x 1) vector of weights for the mixture,
% - m: (K x 1) vector of means for the mixture,
% - v2: (K x 1) vector of variances for the mixture.

% OUTPUTS:
% - logw: (scalar) log weight value.

    logf = log_f_y_given_h(y, h);
    logk = log_k_ystar_given_h(y, h, c, q, m, v2);

    logw = logf - logk;
end