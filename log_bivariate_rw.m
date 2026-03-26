function log_r = log_bivariate_rw(phi_star, sigma2_star, phi_curr, sigma2_curr)
% PURPOSE: This function computes the log density of the proposal
% distribution r(). -> bivariate random walk in a transformed space: u =
% atanh(phi), w = log(sigma2), (u_star, w_star) ~ N((u_curr, w_curr),
% diag(Su^2, Sw^2)).

% INPUTS:
% - phi_star: (scalar) proposed (from r()) value for \phi,
% - sigma2_star: (scalar) proposed (from r()) value for \sigma^2_{\eta},
% - phi_curr: (scalar) current value for \phi,
% - sigma2_curr: (scalar) current value for \sigma^2_{\eta}.

% OUTPUTS:
% - log_r: (scalar) value of the log-density.

    su = 0.15;
    sw = 0.30;

    u_star = atanh(phi_star);
    w_star = log(sigma2_star);

    u_curr = atanh(phi_curr);
    w_curr = log(sigma2_curr);

    % independent normal increments
    log_r_u = -0.5*log(2*pi) - log(su) - 0.5*((u_star - u_curr)/su)^2;
    log_r_w = -0.5*log(2*pi) - log(sw) - 0.5*((w_star - w_curr)/sw)^2;

    log_r = log_r_u + log_r_w;
end