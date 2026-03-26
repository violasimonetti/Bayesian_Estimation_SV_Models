function sigma2_eta = draw_sigma2_eta(h, mu, phi, T)
% PURPOSE: This function draws the parameter \sigma^2_{\eta} from its posterior
% distribution f(\sigma^2_{\eta}|h, \mu, \beta, \phi).

% INPUT:
% - h: (T x 1): vector of log volatilities,
% - mu: (scalar) \mu,
% - phi: (scalar) \phi,
% - T: (scalar) sample size.

% OUTPUT:
% - sigma2_eta: (scalar) draw of \sigma^2_{\eta}.

    % Hyperparameters
    s_r = 0.05;
    S_r = 0.01 * s_r;

    % Define parameters to make it easy
    term0 = (h(1) - mu)^2 * (1 - phi^2);
    r = (h(2:T) - mu) - phi * (h(1:T-1) - mu);
    term1 = sum(r.^2);

    % Posterior IG parameters (alpha, beta)
    alpha = (T + s_r) / 2;
    beta  = (S_r + term0 + term1) / 2;

    % Sample from IG(alpha, beta) using 1/Gamma trick:
    Y = gamrnd(alpha, 1/beta);
    sigma2_eta = 1 / Y;
end