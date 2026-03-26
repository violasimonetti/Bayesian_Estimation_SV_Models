function log_beta = log_beta_prior(phi)
% PURPOSE: This function computes the log density of a beta distribution phi_star = (phi+1)/2 ~ Beta(phi1,phi2).
% This is a proper density on (-1,1), including the Jacobian 1/2.

% INPUTS:
% - phi: (scalar) current value of \phi.

% OUTPUTS:
% - log_beta: (scalar) value of the log-density.

    phi1 = 20;
    phi2 = 1.5;

    phi_star = (phi + 1)/2;

    % log-Beta pdf at phi_star
    logB = betaln(phi1, phi2);
    logpdf_star = (phi1-1)*log(phi_star) + (phi2-1)*log(1 - phi_star) - logB;

    % Jacobian log|d phi_star / d phi| = log(1/2)
    log_beta = logpdf_star + log(0.5);
end