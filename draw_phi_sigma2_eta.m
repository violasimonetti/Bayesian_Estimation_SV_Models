function [phi_new, sigma2_eta_new] = draw_phi_sigma2_eta(T, M, B, y, s, m, v2, c, phi, sigma2_eta)
% PURPOSE: This function returns draws for the parameters \phi and
% \sigma^2_{\eta} using an Accept-Reject algorithm.

% INPUTS:
% - M: (scalar) number of loops,
% - B: (scalar) burn-in period,
% - y: (T x 1) observations,
% - s: (T x 1) states,
% - c: (scalar) constant for y^* = log(y) + c,
% - m: (K x 1) vector of means for the mixture,
% - v2: (K x 1) vector of variances for the mixture,
% - phi: (scalar) current value for \phi,
% - sigma2_eta: (scalar) current value for \sigma^2_{\eta}.

% OUTPUTS:
% - phi_new: (scalar) accepted draw for \phi,
% - sigma2_eta_new: (scalar) accepted draw for \sigma^2_{\eta}.


iter_count = 0;
max_iter = 500; % prevent infinite loops

while iter_count < max_iter

    % Compute current state (necessary for evaluation)
    kf_curr = augmented_kalman_filter_sv(T, y, s, m, v2, c, phi, sigma2_eta);
    ell_curr = kf_curr.loglik;
    log_phi_curr = log_beta_prior(phi);
    log_sigma2_eta_curr = log_ig_prior(sigma2_eta);
    
    % Get proposal from MH inner loop
    [m_hat, Sigma_hat, phi_star, sigma2_eta_star] = mh_proposal(T, M, B, y, s, m, v2, c, phi, sigma2_eta);
    
    % Evaluate proposed state
    kf_star = augmented_kalman_filter_sv(T, y, s, m, v2, c, phi_star, sigma2_eta_star);
    ell_star = kf_star.loglik;
    log_phi_star = log_beta_prior(phi_star);
    log_sigma2_eta_star = log_ig_prior(sigma2_eta_star);
    
    log_g_curr = log_g_dens(phi, sigma2_eta, m_hat, Sigma_hat);
    log_g_star = log_g_dens(phi_star, sigma2_eta_star, m_hat, Sigma_hat);
    
    % Metropolis Hastings probability
    log_alpha = (log_phi_star + log_sigma2_eta_star + ell_star + log_g_curr) - ...
                (log_phi_curr + log_sigma2_eta_curr + ell_curr + log_g_star);

    if log(rand) < log_alpha
        phi_new = phi_star;
        sigma2_eta_new = sigma2_eta_star;
        return
    end
    
    iter_count = iter_count + 1;
end

% Fallback (should rarely reach here)
phi_new = phi;
sigma2_eta_new = sigma2_eta;

end