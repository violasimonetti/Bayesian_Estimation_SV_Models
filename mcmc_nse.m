function out = mcmc_nse(x, M, Bm)
% PURPOSE: This function computes numerical standard errors for MCMC
% estimation.

% INPUTS:
% - x: (M x 1) vector of MCMC drwas after burn-in,
% - Bm: (scalar) bandwith parameter.

% OUPUT:
% - out.R: (scalar) inefficiency factor,
% - out.nse: (Scalar) numerical standard error.

    x = x(:);

    % Center
    xc = x - mean(x);

    % Sample variance (uses 1/(M-1))
    var_x = var(xc, 1) * (M/(M-1));

    % Autocovariances and autocorrelations at lags 1..Bm
    % Using population normalization 1/M for stability
    gamma0 = (xc' * xc) / M; % sample autocovariance
    rho = zeros(Bm,1);
    for k = 1:Bm
        gamma_k = (xc(1+k:end)' * xc(1:end-k)) / M;
        rho(k) = gamma_k / gamma0; % rho = gamma/ gamma0
    end

    % Parzen kernel weights K(i/Bm)
    z = (1:Bm)' / Bm;
    K = zeros(Bm,1);
    idx1 = (z >= 0) & (z <= 0.5);
    idx2 = (z > 0.5) & (z <= 1);

    K(idx1) = 1 - 6*z(idx1).^2 + 6*z(idx1).^3;
    K(idx2) = 2*(1 - z(idx2)).^3;

    % R_Bm
    R = 1 + (2*Bm/(Bm-1)) * sum(K .* rho); % inefficiency factor

    % Estimated variance of the mean and NSE
    var_mean = (var_x / M) * R;
    nse = sqrt(var_mean); % numerical standard error

    out = struct();
    out.R = R;
    out.nse = nse;
end