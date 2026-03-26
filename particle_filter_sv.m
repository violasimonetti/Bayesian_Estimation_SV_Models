function [filt_logvol, filt_vol, lik, ht, all_accepted] = particle_filter_sv(yt, yt1, hj, mu, phi, sigma2_eta, beta)
% PURPOSE: particle filter algorithm to get filtered log-volatilities and
% simulated log-likelihood values

% INPUTS:
% yt: (scalar) observation at time t,
% yt1: (scalar) observation at time t+1,
% hj: (M x 1) M number of particles, vector of precedent particles,
% mu: (scalar) MCMC posterior mean for \mu,
% phi: (scalar) MCMC posterior mean for \phi,
% sigma2_eta: (scalar) MCMC posterior mean for \sigma^2_{\eta},
% beta: (scalar) MCMC posterior mean for \beta.

% OUTPUTS:
% filt_logvol: (scalar) filtered log volatilities,
% filt_vol: (scalar) filtered volatilities,
% lik: (scalar) likelihood value,
% ht: (M x 1) particles,
% all_accepted: (boolean) true when all particles are accepted false
% otherwise.

hj = hj(:); % starting values
M = length(hj); % number of particles

% compute predictive mean \hat{h}_{t|t-1}
mean_hj = mean(hj);
h_hat = mu + phi * (mean_hj - mu); % 1x1

% compute predictive h^j_{t|t-1} for j = 1,...,M
pred_hj = mu + phi * (hj - mu) + sigma2_eta/2 * ((yt^2 / beta^2) * exp(-h_hat) - 1);

% compute un-normalized weights \pi_j for j = 1,...,M
state_mean = mu + phi * (hj - mu);
pi_w = exp( -((state_mean.^2) - (pred_hj.^2)) ./ (2 * sigma2_eta) );

% compute normalized weights \pi^*_j for j = 1,...,M
pi_star = pi_w / sum(pi_w);

% rejection sampling for all M particles at once
ht = zeros(M,1);
accepted = false(M,1);

max_iter = 100000;
iter = 0;

while ~all(accepted) && iter < max_iter

    iter = iter + 1;

    n_left = sum(~accepted);

    % sample categorical indices from pi_star
    u_cat = rand(n_left,1);
    cdf_pi = cumsum(pi_star);
    ind = sum(u_cat > cdf_pi.', 2) + 1;

    % draw proposals from the chosen Gaussian components
    h_prop = pred_hj(ind) + sqrt(sigma2_eta) * randn(n_left,1);

    % compute log f^* and log g^*
    logf_star = -0.5 * h_prop - 0.5 * (yt^2 / beta^2) * exp(-h_prop);

    logg_star = -0.5 * h_prop - 0.5 * (yt^2 / beta^2) * (exp(-h_hat) * (1 + h_hat) - h_prop * exp(-h_hat));

    % acceptance probability
    alpha = exp(logf_star - logg_star);

    % accept/reject
    u_acc = rand(n_left,1);
    acc_now = (u_acc < alpha);

    idx_left = find(~accepted);
    ht(idx_left(acc_now)) = h_prop(acc_now);
    accepted(idx_left(acc_now)) = true;

end

% Set flag indicating whether all particles were accepted
if ~all(accepted)
    all_accepted = false;
    idx_left = find(~accepted);
    n_left = length(idx_left);

    % draw fresh component indices
    u_cat = rand(n_left,1);
    cdf_pi = cumsum(pi_star);
    ind = sum(u_cat > cdf_pi.', 2) + 1;

    % fill remaining particles with proposal draws
    ht(idx_left) = pred_hj(ind) + sqrt(sigma2_eta) * randn(n_left,1);
    % accepted(idx_left) = true;
    warning('Maximum number of iterations reached before all particles were accepted');
else
    all_accepted = true;
end

filt_logvol = mean(ht); % filtered log volatilities
filt_vol = mean(exp(ht/2)); % filtered volatilities

% compute likelihood value f(y_{t+1}|h^j_{t+1}) where h^j_{t+1}|h^j_t ~
% N(\mu + \phi((h^j_t - \mu), \sigma^2_{\eta}) -> likelihood for y_{t+1}
hj_t1 = mu + phi*(ht - mu) + sigma2_eta*randn(M,1);
lik_j = 1 ./ sqrt(2*pi*beta^2*exp(hj_t1)) .* exp(-yt1^2 ./ (2*beta^2*exp(hj_t1)));

lik = mean(lik_j);

end