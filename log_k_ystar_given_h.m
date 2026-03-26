function logk = log_k_ystar_given_h(y, h, c, q, m, v2)
% PURPOSE: Computes log k(y* | h), where y*_t = log(y_t^2 + c) and
% k(y*|h) = prod_t sum_i q_i N(y*_t | h_t + m_i - 1.2704, v2_i).

% INPUTS:
% - y: (T x 1) vector of observations,
% - h: (T x 1) vector of log volatilities,
% - c: (scalar) constant for y^* = log(y) + c,
% - q: (K x 1) vector of weights for the mixture,
% - m: (K x 1) vector of means for the mixture,
% - v2: (K x 1) vector of variances for the mixture.

% OUTPUTS:
% - logk: (scalar) density value.

    y  = y(:);
    h  = h(:);
    q  = q(:);
    m  = m(:);
    v2 = v2(:);

    T = length(y);

    y_star = log(y.^2 + c);
    logk = 0;

    for t = 1:T
        % log[q_i * N(y*_t | h_t + m_i - 1.2704, v2_i)]
        mu_mix = h(t) + m - 1.2704;

        log_terms = log(q) - 0.5*log(2*pi*v2) - 0.5*((y_star(t) - mu_mix).^2) ./ v2;

        % log-sum-exp
        a = max(log_terms);
        logk = logk + a + log(sum(exp(log_terms - a)));
    end
end