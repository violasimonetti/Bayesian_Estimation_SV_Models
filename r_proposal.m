function [phi_star, sig2_star] = r_proposal(phi_curr, sigma2_eta_curr)
% PURPOSE: This function computes the prior proposal value to use in the mh
% loop.

% INPUTS:
% - phi_curr: (scalar) current value for parameter \phi,
% - sigma2_eta_curr: (scalar) current value for parameter \sigma^2_{\eta}.

% OUTPUTS:
% - phi_star: (scalar) proposed value for parameter \phi,
% - sig2_star: (scalar) proposed value for parameter \sigma^2_{\eta}.

    su = 0.15;
    sw = 0.30;

    % Transform
    u = atanh(phi_curr);
    w = log(sigma2_eta_curr);

    % Random-walk proposal in (u,w)
    u_star = u + su*randn;
    w_star = w + sw*randn;

    % Transform back
    phi_star  = tanh(u_star);
    sig2_star = exp(w_star);

end