function logfyh = log_f_y_given_h(y, h)
% PURPOSE: Computes log f(y | h) for the SV model: y_t | h_t ~ N(0,
% exp(h_t)).

% INPUTS:
% - y: (Tx1) observations vector,
% - h: (Tx1) vector of log volatilities.

% OUTPUTS:
% - logfyh: (scalar) density value.

    y = y(:);
    h = h(:);

    logfyh = -0.5 * sum(log(2*pi) + h + (y.^2) ./ exp(h));
end