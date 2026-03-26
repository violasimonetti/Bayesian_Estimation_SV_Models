function h1 = draw_h_init(y1, h2, mu, phi, sigma2_eta)
% PURPOSE: This function draws h_1 - boundary condition

    % Boundary moments for h1 | h2,mu,phi,sigma2_eta
    ht_star = mu + (phi * (h2 - mu)) / (1 + phi^2);
    v2 = sigma2_eta / (1 + phi^2);

    % Proposal mean
    mu_t = ht_star + (v2/2) * ( y1^2 * exp(-ht_star) - 1 );

    % Accept/Reject loop
    while true
        h_prop = mu_t + sqrt(v2) * randn;

        logf_star = -0.5 * h_prop - 0.5 * y1^2 * exp(-h_prop);

        logg_star = -0.5 * h_prop - 0.5 * y1^2 * (exp(-ht_star) * (1 + ht_star) - h_prop*exp(-ht_star));

        alpha = exp(logf_star - logg_star);

        if rand < alpha
            h1 = h_prop;
            return;
        end
    end
end