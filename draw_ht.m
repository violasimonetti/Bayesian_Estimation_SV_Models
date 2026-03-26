function ht = draw_ht(yt, h_prev, h_next, mu, phi, sigma2_eta)
% PURPOSE: This function draws the latent log volatility (one-at-a-time)
% from the posterior distribution f(h_t | h_{/t}, y, \mu, \phi, \sigma^2_{\eta})
% -> with an Acceptance-Rejection algorithm.

% INPUTS:
% - yt: (scalar) observation y_t,
% - h_prev: (scalar) h_{t-1},
% - h_next: (scalar) h_{t+1},
% - mu: (scalar) parameter \mu,
% - phi: (scalar) parameter \phi,
% - sigma2_eta: (scalar) parameter \sigma^2_{\eta}.

% OUTPUT:
% - ht: (scalar) accepted draw for h_t.

    % Moments for Normal to draw proposal value
    ht_star = mu + ( phi * ( (h_prev - mu) + (h_next - mu) ) ) / (1 + phi^2); % h_t^*
    v2 = sigma2_eta / (1 + phi^2); % v^2
    mu_t = ht_star + (v2/2) * ( yt^2 * exp(-ht_star) - 1 ); % \mu_t

    % Accept/Reject loop
    while true
        h_prop = mu_t + sqrt(v2) * randn; % proposal value: from N(\mu_t,v^2)

        logf_star = -0.5 * h_prop - 0.5 * yt^2 * exp(-h_prop); % log f^*

        logg_star = -0.5 * h_prop - 0.5 * yt^2 * (exp(-ht_star) * (1 + ht_star) - h_prop*exp(-ht_star)); % log g^*

        % Acceptance probability
        alpha = exp(logf_star - logg_star);

        if rand < alpha
            ht = h_prop;
            return;
        end
    end
end