function [h_draw, y_star, y_tilde] = draw_h_mix(T, y, s, m, v2, c, mu, phi, sigma2_eta)
% PURPOSE: This function draws the latent log volatility vector -> with a
% Kalman Filter + Gaussian Simulation Smoother algorithm.

% INPUTS:
% - T: (scalar) sample size,
% - y: (T x 1) observations,
% - c: (scalar) constant for y^* = log(y) + c,
% - m: (K x 1) vector of means for the mixture,
% - v2: (K x 1) vector of variances for the mixture,
% - s: (T x 1) prior value for the states in each t,
% - mu: (scalar) parameter \mu,
% - phi: (scalar) parameter \phi,
% - sigma2_eta: (scalar) parameter \sigma^2_{\eta}.

% OUTPUT:
% - h_draw: (T x 1) vector of draws for h,
% - y_star: (T x 1) transformed observations log(y^2 + c),
% - y_tilde: (T x 1) mixture-adjusted observations.

    y = y(:);
    s = s(:);
    m  = m(:);
    v2 = v2(:);

    % Transform data
    y_star = log(y.^2 + c);

    % Build observation equation conditional on s
    y_tilde = y_star - (m(s) - 1.2704); % y_tilde = y_star - (m_{s_t} - 1.2704) = h_t + epsilon_t
    V = v2(s);

    % forward step
    kf = kalman_filter_sv(T, y_tilde, V, mu, phi, sigma2_eta);

    % backward step
    h_draw = gaus_smoother_sv(T, kf, phi);
end