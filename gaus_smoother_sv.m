function h_draw = gaus_smoother_sv(T, kf, phi)
% PURPOSE: This function draws the entire vector of log volatilities using
% a Simulation Smoother algorithm.

% INPUT:
% - T: (scalar) length of observations vector,
% - kf: (struct) output from the Kalman Filter,
% - phi: (scalar) parameter \phi.

% OUTPUT:
% - h_draw: (T x 1) vector of drawn log volatilities.

    m_pred = kf.m_pred;   % m_{t|t-1}
    C_pred = kf.C_pred;   % C_{t|t-1}

    m_filt = kf.m_filt;   % m_{t|t}
    C_filt = kf.C_filt;   % C_{t|t}

    h_draw = zeros(T,1);

    % Sample h_T ~ N(m_{T|T}, C_{T|T})
    h_draw(T) = m_filt(T) + sqrt(max(C_filt(T),0)) * randn;

    % Backward recursion
    for t = T-1:-1:1
        
        % Smoother gain
        Jt = (C_filt(t) * phi) / C_pred(t+1); % J_t = C_{t|t} * phi / C_{t+1|t}

        % Conditional moments
        m_tilde = m_filt(t) + Jt * (h_draw(t+1) - m_pred(t+1));
        C_tilde = C_filt(t) - (Jt^2) * C_pred(t+1);

        % Sample h_t
        h_draw(t) = m_tilde + sqrt(C_tilde) * randn;
    end
end