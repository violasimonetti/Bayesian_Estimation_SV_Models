function x_draw = augmented_gaus_smoother(kf)
% PURPOSE: This function returns a matrix of draws from a multivariate
% normal distribution using an Augmented Gaussian Simulation Smoother.

% INPUT:
% - kf: output struct from augmented Kalman Filter.

% OUTPUT:
% - x_draw: (T x 2) matrix of draws: first column for log volatilities and
% second column for \mu (should be quite costant for all t).

m_filt = kf.m_filt;
C_filt = kf.C_filt;
m_pred = kf.m_pred;
C_pred = kf.C_pred;
A = kf.A;

[n, T] = size(m_filt);
x_draw = zeros(n, T);

% Sample x_T with numerical stability check
C_T = C_filt(:,:,T);
C_T = (C_T + C_T') / 2;  % Ensure symmetry
x_draw(:,T) = mvnrnd(m_filt(:,T), C_T);

% Backward recursion with improved numerical stability
for t = T-1:-1:1
    % Smoother gain: J_t = C_{t|t} A' (C_{t+1|t})^{-1}
    C_pred_t1 = C_pred(:,:,t+1);
    C_pred_t1 = (C_pred_t1 + C_pred_t1') / 2;  % Force symmetry
    
    % Use matrix division instead of explicit inversion for better conditioning
    Jt = (C_filt(:,:,t) * A') / C_pred_t1;
    
    % Compute smoothed mean and covariance
    m_tilde = m_pred(:,t) + Jt * (x_draw(:,t+1) - m_pred(:,t+1));
    C_tilde = C_filt(:,:,t) - Jt * C_pred_t1 * Jt';
    
    % Force symmetry and ensure positive semi-definiteness
    C_tilde = (C_tilde + C_tilde') / 2;
    
    % Add small ridge to ensure positive definiteness if needed
    min_eig = min(eig(C_tilde));
    if min_eig < 1e-10
        C_tilde = C_tilde + (1e-8 - min_eig) * eye(n);
    end
    
    % Sample with error handling
    try
        x_draw(:,t) = mvnrnd(m_tilde, C_tilde);
    catch ME
        % If mvnrnd still fails, use Cholesky with regularization
        [L, p] = chol(C_tilde, 'lower');
        if p > 0
            % Add more regularization
            C_tilde_reg = C_tilde + 1e-6 * eye(n);
            L = chol(C_tilde_reg, 'lower');
        end
        x_draw(:,t) = m_tilde + L * randn(n, 1);
    end
end

end