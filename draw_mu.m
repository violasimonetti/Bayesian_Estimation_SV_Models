function mu_draw = draw_mu(h, phi, sigma2_eta, T)
% PURPOSE: This function draws the parameter \mu from its posterior
% distribution f(\mu|h, \phi, \sigma^2_{\eta}).

% INPUT:
% - h: (T x 1): vector of log volatilities,
% - phi: (scalar) \phi,
% - sigma2_eta: (scalar) \sigma^2_{\eta},
% - T: (scalar) sample size.

% OUTPUT:
% - mu_draw: (scalar) draw of \mu.

    % Posterior variance sigma_mu^2
    sigma2_mu = sigma2_eta / ( (T - 1)*(1 - phi)^2 + (1 - phi^2) );

    % Posterior mean mu_hat
    sum_term = sum( h(2:T) - phi*h(1:T-1) );
    mu_hat = sigma2_mu * ( ((1 - phi^2)/sigma2_eta) * h(1) + ((1 - phi)/sigma2_eta) * sum_term);

    % Draw from N(mu_hat, sigma_mu^2)
    mu_draw = mu_hat + sqrt(sigma2_mu) * randn;
end