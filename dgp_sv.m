function [y, h] = dgp_sv(mu, phi, sigma2_eta, beta, T)
% PURPOSE: This function simulates a path from a canonical stochastic
% volatility model (with no leverage).

% INPUTS:
% - mu: (scalar) volatility mean,
% - phi: (scalar) persistence of volatility,
% - sigma2_eta: (scalar) volatility of log-volatility,
% - beta: (scalar) scaling constant,
% - T: (scalar) length of sample path.

% OUTPUTS:
% - y: (T x 1) vector of simulated observations,
% - h: (T x 1) vector of simulated volatilities.

% Initialize vectors
h = zeros(T,1);
sigmaEta = sqrt(sigma2_eta);

% Initial state for log-volatility from stationary distribution
h(1) = mu + (sigmaEta/sqrt(1-phi^2)) * randn;

% Simulate log-vol
for t = 2:T
    h(t) = mu + phi*(h(t-1) - mu) + sigmaEta*randn;
end

% Simulate obs
eps = randn(T,1);
y = beta .* exp(h/2) .* eps;

end