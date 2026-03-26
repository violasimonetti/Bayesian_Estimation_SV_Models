function phi_new = draw_phi(h, mu, sigma2_eta, phi_curr, T)
% PURPOSE: This function draws the parameter \phi from its posterior
% distribution f(\phi|h, \mu, \phi, \sigma^2_{\eta}) -> with a
% Metropolis-Hastings algorithm.

% INPUT:
% - h: (T x 1): vector of log volatilities,
% - mu: (scalar) \mu,
% - sigma2_eta: (scalar) \sigma^2_{\eta},
% - phi_curr: (scalar) current draw for \phi,
% - T: (scalar) sample size.

% OUTPUT:
% - phi_new: (scalar) updated value of \phi.

    % Prior hyperparameters
    phi1 = 20;
    phi2 = 1.5;

    % compute phi_hat (OLS estimate)
    x = h(1:T-1) - mu;
    y = h(2:T)   - mu;
    Sxx = sum(x.^2);
    Sxy = sum(x .* y);

    % if Sxx <= 0
    %     phi_new = phi_curr;
    %     return;
    % end

    phi_hat = Sxy / Sxx;

    % Force phi_hat to be inside (-1,1)
    epsB = 1e-12;
    phi_hat = min(max(phi_hat, -1 + epsB), 1 - epsB);

    % Derivative of log-prior (log(\pi(\phi))) evaluated at phi_hat
    d_log_prior = (phi1 - 1)/(1 + phi_hat) - (phi2 - 1)/(1 - phi_hat);

    % Proposal parameters m_phi and s_phi
    s_phi = sigma2_eta / Sxx;
    m_phi = phi_hat + s_phi * d_log_prior;

    % Propose phi_star from truncated Normal N(m_phi, s_phi)
    phi_star = truncnorm_rnd(m_phi, sqrt(s_phi), -1, 1);

    % Compute log acceptance ratio
    log_target_curr = log(beta_prior(phi_curr, phi1, phi2)) + log_f_state(h, mu, phi_curr, sigma2_eta, T); % denominator
    log_target_star = log(beta_prior(phi_star, phi1, phi2)) + log_f_state(h, mu, phi_star, sigma2_eta, T); % nominator

    log_q_curr = log_normpdf(phi_curr, m_phi, sqrt(s_phi));
    log_q_star = log_normpdf(phi_star, m_phi, sqrt(s_phi));

    % Metropolis-Hastings probability of move
    log_alpha = (log_target_star - log_target_curr) + (log_q_curr - log_q_star);
    alpha = min(1, exp(log_alpha)); % accept with probability \alpha

    if rand < alpha
        phi_new = phi_star;
    else
        phi_new = phi_curr;
    end
end

% Helper 1: prior for \phi: Beta(\phi(1),\phi(2))
function p = beta_prior(phi, a, b)
% This helper function computes a beta density (up to a normalizing
% constant, that doesn't matter anyway for the acceptance ratio) with
% parameters a and b
    
    % make sure \phi is between -1 and 1
    if phi <= -1 || phi >= 1
        p = 0;
        return;
    end

    p = ((1 + phi)/2)^(a - 1) * ((1 - phi)/2)^(b - 1);
end

% Helper 2: log f(h|mu,phi,sigma2_eta)
function lf = log_f_state(h, mu, phi, sigma2_eta, T)
% This function computes the density log(f(h|mu,phi,sigma2_eta))
% log f = - sum_{t=1}^{T-1} [((h_{t+1}-mu) - phi*(h_t-mu))^2] / (2*sigma2_eta)

    % make sure \phi is between -1 and 1
    if phi <= -1 || phi >= 1
        lf = -Inf;
        return;
    end

    r = (h(2:T) - mu) - phi*(h(1:T-1) - mu);
    lf = -sum(r.^2) / (2*sigma2_eta);
end

% Helper function 3: truncated normal sampler
function z = truncnorm_rnd(m, s, a, b)
% This function draws from N(m,s^2) truncated to (a,b) by rejection sampling
    z = m + s*randn;
    if z < a
        z = a + eps;
    elseif z > b
        z = b - eps;
    end
end

% Helper function 4: normal log pdf
function lnp = log_normpdf(x, m, s)
% This function computes the density of a log normal
    lnp = -0.5*log(2*pi) - log(s) - 0.5*((x-m)/s)^2;
end