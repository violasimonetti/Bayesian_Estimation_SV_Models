function hT = draw_h_final(yT, h_prev, mu, phi, sigma2_eta)
% PURPOSE: This function draws h_T - boundary condition

    % Boundary moments for hT | h_{T-1},mu,phi,sigma2_eta
    ht_star = mu + phi * (h_prev - mu);   % h_T^*
    v2 = sigma2_eta;                      % v_T^2

    % Proposal mean (same formula as interior)
    mu_t = ht_star + (v2/2) * ( yT^2 * exp(-ht_star) - 1 );

    % Accept/Reject loop (same as interior)
    while true
        h_prop = mu_t + sqrt(v2) * randn;

        logf_star = -0.5 * h_prop - 0.5 * yT^2 * exp(-h_prop);

        logg_star = -0.5 * h_prop ...
                  - 0.5 * yT^2 * (exp(-ht_star) * (1 + ht_star) - h_prop*exp(-ht_star));

        alpha = exp(logf_star - logg_star);

        if rand < alpha
            hT = h_prop;
            return;
        end
    end
end