function s = draw_s_mix(T, K, y, h, m, q, v2, c)
% PURPOSE: This function computes draws of the vector of states s from
% posterior probability P(s_t=i | y*_t, h_t) ∝ q_i * N(y*_t | h_t + m_i -
% 1.2704, v_i^2).

% INPUTS:
% - y: (T x 1) vector of observations,
% - h: (T x 1) vector of log volatilities,
% - c: (scalar) constant for y^* = log(y) + c,
% - q: (K x 1) vector of weights for the mixture,
% - m: (K x 1) vector of means for the mixture,
% - v2: (K x 1) vector of variances for the mixture.

% OUTPUT:
% - s: (T x 1) vector of drawn states.

    y = y(:);
    h = h(:);
    m = m(:);
    q = q(:);
    v2 = v2(:);

    % Transformed observations
    y_star = log(y.^2 + c);

    s = zeros(T,1);

    for t = 1:T

        % Compute unnormalized log-weights for i = 1,...,K
        
        logw = zeros(K,1);

        for i = 1:K
            mean_i = h(t) + m(i) - 1.2704;
            var_i  = v2(i);

            % log Normal density
            logN = -0.5*log(2*pi*var_i) - 0.5*((y_star(t) - mean_i)^2)/var_i;

            logw(i) = log(q(i)) + logN; % log w_i = log q_i + log N(y*_t | h_t + m_i - 1.2704, v_i^2)
        end

        % Normalize
        maxlogw = max(logw);
        w = exp(logw - maxlogw);
        p = w / sum(w);

        % Draw one category from {1,...,K} with probabilities p
        s(t) = sample_categorical(p);
    end
end