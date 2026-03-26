function [m_hat, Sigma_hat, phi_star, sigma2_eta_star] = mh_proposal(T, M, B, y, s, m, v2, c, phi, sigma2_eta)
% PURPOSE: This function computes the proposal density to draw from using
% an M-H algorithm.

% INPUTS:
% - B: (scalar) burn in period for interior M-H algorithm,
% - T: (scalar) sample length,
% - M: (scalar) number of loops,
% - y: (T x 1) vector of observations,
% - c: (scalar) constant for y^* = log(y) + c,
% - m: (K x 1) vector of means for the mixture,
% - v2: (K x 1) vector of variances for the mixture,
% - s: (T x 1) prior value for the states in each t,
% - phi: (scalar) prior value for \phi,
% - sigma2_eta: (scalar) prior value for \sigma^2_{\eta}.

% OUTPUTS:
% - m_hat: (2 x 1) sample mean from mh density,
% - Sigma_hat: (2 x 2) sample var-cov matrix from mh density,
% - phi_star: (scalar) proposal value for parameter \phi,
% - sigma2_eta_star: (scalar) proposal value for parameter \sigma^2_{\eta}.

phi_curr = zeros(M, 1);
sigma2_eta_curr = zeros(M, 1);

phi_curr(1) = phi;
sigma2_eta_curr(1) = sigma2_eta;

% Cache current KF evaluation
kf_curr = augmented_kalman_filter_sv(T, y, s, m, v2, c, phi, sigma2_eta);
log_tilde_curr = log_beta_prior(phi_curr(1)) + log_ig_prior(sigma2_eta_curr(1)) + kf_curr.loglik;

for j = 2:M
    [phi_prop, sigma2_eta_prop] = r_proposal(phi_curr(j-1), sigma2_eta_curr(j-1));

    % Proposal evaluation
    kf_prop = augmented_kalman_filter_sv(T, y, s, m, v2, c, phi_prop, sigma2_eta_prop);
    log_tilde_prop = log_beta_prior(phi_prop) + log_ig_prior(sigma2_eta_prop) + kf_prop.loglik;
    
    log_r_curr = log_bivariate_rw(phi_curr(j-1), sigma2_eta_curr(j-1), phi_prop, sigma2_eta_prop);
    log_r_prop = log_bivariate_rw(phi_prop, sigma2_eta_prop, phi_curr(j-1), sigma2_eta_curr(j-1));

    % MH ratio
    log_alpha = (log_tilde_prop - log_tilde_curr) + (log_r_curr - log_r_prop);

    if log(rand) < log_alpha
        phi_curr(j) = phi_prop;
        sigma2_eta_curr(j) = sigma2_eta_prop;
        log_tilde_curr = log_tilde_prop;
    else
        phi_curr(j) = phi_curr(j-1);
        sigma2_eta_curr(j) = sigma2_eta_curr(j-1);
    end
end

% Store post-burn-in values
mh = [phi_curr(B+1:end), sigma2_eta_curr(B+1:end)];
m_hat = mean(mh, 1)';
Sigma_hat = cov(mh);

% Draw star values
draws = mvnrnd(m_hat, 2*Sigma_hat);
phi_star = draws(1);
sigma2_eta_star = draws(2);

end