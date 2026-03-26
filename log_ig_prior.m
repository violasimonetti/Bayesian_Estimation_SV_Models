function log_sigma = log_ig_prior(sigma2_eta)
% PURPOSE: This function computes the log density of an inverse prior:
% p(x) = beta^alpha / Gamma(alpha) * x^{-(alpha+1)} * exp(-beta/x),  x>0,
% alpha = sr/2 and beta = Sr/2.

% INPUTS:
% - sigma2_eta: (scalar) parameter \sigma_{\eta}^2.

% OUTPUTS:
% - log_sigma: (scalar) density value.

sr = 0.05;
Sr = 0.01 * sr;

    if sigma2_eta <= 0 || sr <= 0 || Sr <= 0
        log_sigma = -Inf;
        return;
    end

    alpha = sr/2;
    beta  = Sr/2;

    % log density
    log_sigma = alpha*log(beta) - gammaln(alpha) - (alpha+1)*log(sigma2_eta) - beta/sigma2_eta;
end