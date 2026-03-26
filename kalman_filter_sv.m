function kf = kalman_filter_sv(T, y_tilde, V, mu, phi, sigma2_eta)
% PURPOSE: This function computes filtered moments and predicted moments
% using the Kalman Filter algorithm.

% INPUTS:
% - T: (scalar) sample size,
% - y_tilde: (T x 1) mixture-adjusted observations,
% - V: (T x 1) prior variance,
% - mu: (scalar) parameter \mu,
% - phi: (scalar) parameter \phi,
% - sigma2_eta: (scalar) parameter \sigma^2_{\eta}.

% OUTPUT:
% kf.m_pred: (T x 1) m_{t|t-1},
% kf.C_pred: (T x 1) C_{t|t-1},
% kf.m_filt: (T x 1) m_{t|t},
% kf.C_filt: (T x 1) C_{t|t},
% kf.loglik: (scalar) log likelihood value.

    y_tilde = y_tilde(:);
    V = V(:);

    % Storage
    m_pred = zeros(T,1);   % m_{t|t-1}
    C_pred = zeros(T,1);   % C_{t|t-1}
    m_filt = zeros(T,1);   % m_{t|t}
    C_filt = zeros(T,1);   % C_{t|t}
    nu = zeros(T,1);   % innovations
    S = zeros(T,1);   % innovation variances
    K = zeros(T,1);   % Kalman gains

    % Initial moments
    m_pred(1) = mu;
    C_pred(1) = sigma2_eta / (1 - phi^2);

    % Log-likelihood (up to additive constant)
    loglik = 0;

    for t = 1:T
        % Filtering step
        nu(t) = y_tilde(t) - m_pred(t);
        S(t)  = C_pred(t) + V(t);
        K(t)  = C_pred(t) / S(t);

        m_filt(t) = m_pred(t) + K(t) * nu(t);
        C_filt(t) = (1 - K(t)) * C_pred(t);

        % Prediction step (unless t=T)
        if t < T
            m_pred(t+1) = (1 - phi)*mu + phi*m_filt(t);
            C_pred(t+1) = phi^2 * C_filt(t) + sigma2_eta;
        end

        % Prediction-error decomposition log-likelihood
        loglik = loglik - 0.5 * ( log(S(t)) + (nu(t)^2)/S(t) );
    end

    % Pack output
    kf = struct();
    kf.m_pred = m_pred;
    kf.C_pred = C_pred;
    kf.m_filt = m_filt;
    kf.C_filt = C_filt;
    kf.loglik = loglik;
end