function log_g = log_g_dens(phi, sigma2_eta, m_hat, Sigma_hat)
% PURPOSE: This function computes the value of a log density for the
% proposed density g(). -> g(phi,sigma2) ~ N([phi; sigma2] ; m_hat,
% 2*Sigma_hat).

% INPUTS:
% - phi: (scalar) current value for \phi,
% - sigma2_eta: (scalar) current value for \sigma^2_{\eta},
% - m_hat: (2 x 1) empirical mean of mh draws for \phi and \sigma^2_{\eta},
% - Sigma_hat: (2 x 2) empirical var-cov of mh draws for \phi and
% \sigma^2_{\eta}.

% OUTPUS:
% - log_g: (scalar) value of log density.

    x = [phi; sigma2_eta];
    m_hat = m_hat(:);
    C = 2 * Sigma_hat;
    C = 0.5*(C + C');  % symmetrize

    % Cholesky
    [L,p] = chol(C,'lower');
    if p ~= 0
        log_g = -Inf;
        return;
    end

    z = L \ (x - m_hat);
    d = 2;

    log_g = -0.5*(d*log(2*pi) + 2*sum(log(diag(L))) + (z'*z));
end