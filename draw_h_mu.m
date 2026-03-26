function [h, mu] = draw_h_mu(T, y, s, m, v2, c, phi, sigma2_eta)
% PURPOSE: This function produces draws for the vector of log volatilities
% and the parameter \mu.

% INPUTS:
% - y: (T x 1) observations,
% - c: (scalar) constant for y^* = log(y) + c,
% - m: (K x 1) vector of means for the mixture,
% - v2: (K x 1) vector of variances for the mixture,
% - s: (T x 1) prior value for the states in each t,
% - phi: (scalar) prior value for \phi,
% - sigma2_eta: (scalar) prior value for \sigma^2_{\eta}.

% OUTPUTS:
% - h: (T x 1) vector of log volatilities,
% - mu: (scalar) parameter \mu.


    kf = augmented_kalman_filter_sv(T, y, s, m, v2, c, phi, sigma2_eta);
    x_draw = augmented_gaus_smoother(kf);

    h = x_draw(1,:);
    mu = x_draw(2);

end
