function [filt_logvol, filt_vol, loglik_tot, loglik, failed_timepoints] = loglik_sv(M, y, mu, phi, sigma2_eta, beta, iter_disp)
% PURPOSE: This function computes simulated log-likelihood value.

% INPUTS:
% M: (scalar) number of particles,
% y: (T x 1) vector of observations,
% mu: (scalar) MCMC posterior mean for \mu,
% phi: (scalar) MCMC posterior mean for \phi,
% sigma2_eta: (scalar) MCMC posterior mean for \sigma^2_{\eta},
% beta: (scalar) MCMC posterior mean for \beta,
% iter_disp: set to 1 if you want to display the iters.

% OUTPUTS:
% filt_logvol: (T x 1) vector of filtered log volatilities,
% filt_vol: (T x 1) vector of filtered volatilities,
% loglik_tot: (scalar) complete log likelihood value,
% loglik: (T x 1) vector of per-observation log volatilities,
% failed_timepoints: (random dimensions) time-points in which not all the
% particles were accepted.

% Initialize first M particles with stationary distribution
hj = mu + sqrt(sigma2_eta/(1-phi^2)) * randn(M,1);

y = y(:);
T = length(y);

loglik = zeros(T,1);
filt_logvol = zeros(T,1);
filt_vol = zeros(T,1);
failed_timepoints = []; % Track failures

for t = 1:(T-1)
    [filt_logvol(t), filt_vol(t), lik, ht, all_accepted] = particle_filter_sv(y(t), y(t+1), hj, mu, phi, sigma2_eta, beta);

    if iter_disp == 1
        fprintf('Particle Filter: Iteration %d / %d completed\n', t, T);
    end

    loglik(t+1) = log(lik);
    hj = ht;

    % Record failed timepoints
    if ~all_accepted
        failed_timepoints = [failed_timepoints; t];
    end
end

loglik_tot = sum(loglik);

end