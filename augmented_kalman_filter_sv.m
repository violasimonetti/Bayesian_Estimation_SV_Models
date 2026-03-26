function kf = augmented_kalman_filter_sv(T, y, s, m, v2, c, phi, sigma2_eta)
% PURPOSE: This function returns filtered and predicted moments using a Kalman Filter with the augmented state x_t = [h_t; mu].

% INPUTS:
% - T: (scalar) sample size,
% - y: (T x 1) observations,
% - s: (T x 1) states,
% - phi: (scalar) prior value for \phi,
% - sigma2_eta: (scalar) prior value for \sigma^2_{\eta},
% - mu: (scalar) prior value for \mu (we estimate \mu and report \beta=\exp(\mu/2),
% - c: (scalar) constant for y^* = log(y) + c,
% - m: (K x 1) vector of means for the mixture,
% - v2: (K x 1) vector of variances for the mixture.

% OUTPUTS:
% - kf: (struct)
%   - kf.m_pred: (T x 2): predicted means,
%   - kf.C_pred: (T x 2 x 2): predicted var-cov matrix,
%   - kf.m_filt: (T x 2): filtered means,
%   - kf.C_filt: (T x 2 x 2): filtered var-cov matrix,
%   - kf.loglik: (scalar) (quasi) log-likelihood value
%   \ell(\phi,\sigma_{\eta}^2),
%   - kf.A: (2 x 2) model matrix.

y = y(:);
s = s(:);
m = m(:);
v2 = v2(:);

% Parameters
m_mu0 = log(var(y));
C_mu0 = 10;

% Transform data
y_star = log(y.^2 + c);

% Build observation equation conditional on s
y_tilde = y_star - (m(s) - 1.2704);
V = v2(s);

n = 2;

% Model matrices
A = [phi, 1-phi; 0, 1];
Q = [sigma2_eta, 0; 0, 0];
H = [1, 0];
    
% Prior
var_h1_given_mu = sigma2_eta / (1 - phi^2);
m10 = [m_mu0; m_mu0];
C10 = [C_mu0 + var_h1_given_mu, C_mu0; C_mu0, C_mu0];

% Ensure C10 is positive definite
C10 = (C10 + C10') / 2;
min_eig = min(eig(C10));
if min_eig < 1e-10
    C10 = C10 + (1e-8 - min_eig) * eye(n);
end

% Storage
m_pred = zeros(n, T);
C_pred = zeros(n, n, T);
m_filt = zeros(n, T);
C_filt = zeros(n, n, T);

loglik = 0;

% t = 1
m_pred(:,1) = m10;
C_pred(:,:,1) = C10;

v1 = y_tilde(1) - H * m_pred(:,1);
S1 = H * C_pred(:,:,1) * H' + V(1);
K1 = (C_pred(:,:,1) * H') / S1;

m_filt(:,1) = m_pred(:,1) + K1 * v1;
C_filt(:,:,1) = C_pred(:,:,1) - K1 * S1 * K1';

% Ensure C_filt is symmetric and positive definite
C_filt(:,:,1) = (C_filt(:,:,1) + C_filt(:,:,1)') / 2;
min_eig_1 = min(eig(C_filt(:,:,1)));
if min_eig_1 < 1e-10
    C_filt(:,:,1) = C_filt(:,:,1) + (1e-8 - min_eig_1) * eye(n);
end

loglik = loglik - 0.5 * (log(S1) + (v1^2) / S1);

% t = 2:T
for t = 2:T
    m_pred(:,t) = A * m_filt(:,t-1);
    C_pred(:,:,t) = A * C_filt(:,:,t-1) * A' + Q;
    
    % Ensure C_pred is symmetric
    C_pred(:,:,t) = (C_pred(:,:,t) + C_pred(:,:,t)') / 2;

    vt = y_tilde(t) - H * m_pred(:,t);
    St = H * C_pred(:,:,t) * H' + V(t);
    Kt = (C_pred(:,:,t) * H') / St;

    m_filt(:,t) = m_pred(:,t) + Kt * vt;
    C_filt(:,:,t) = C_pred(:,:,t) - Kt * St * Kt';
    
    % Ensure C_filt is symmetric and positive definite
    C_filt(:,:,t) = (C_filt(:,:,t) + C_filt(:,:,t)') / 2;
    min_eig_t = min(eig(C_filt(:,:,t)));
    if min_eig_t < 1e-10
        C_filt(:,:,t) = C_filt(:,:,t) + (1e-8 - min_eig_t) * eye(n);
    end

    loglik = loglik - 0.5 * (log(St) + (vt^2) / St);
end

kf = struct();
kf.m_pred = m_pred;
kf.C_pred = C_pred;
kf.m_filt = m_filt;
kf.C_filt = C_filt;
kf.loglik = loglik;
kf.A = A;

end