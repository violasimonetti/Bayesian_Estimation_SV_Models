function [gibbs_3, phi_draws, sigma2_eta_draws, beta_draws, log_Ncj] = improved_adapted_gibbs(N, B1, T, K, M, B, y, s, m, v2, c, q, phi, sigma2_eta, plot, table, iter_disp)
% PURPOSE: This function estimates the parameters of a symmetric SV model
% with an adapted (the vector of volatilities are drawn altogether) and improved Gibbs sampling procedure.

% INPUTS:
% - N: (scalar) number of loops for the interior M-H algorithm,
% - B: (scalar) burn in period for interior M-H algorithm,
% - T: (scalar) sample length,
% - M: (scalar) number of loops,
% - B1: (scalar) draws to discard (burn in period),
% - K: (scalar) how many distributions in the mixture,
% - y: (T x 1) vector of observations,
% - phi: (scalar) prior value for \phi,
% - sigma2_eta: (scalar) prior value for \sigma^2_{\eta},
% - mu: (scalar) prior value for \mu (we estimate \mu and report
% \beta=\exp(\mu/2),
% - c: (scalar) constant for y^* = log(y) + c,
% - q: (K x 1) vector of weights for the mixture,
% - m: (K x 1) vector of means for the mixture,
% - v2: (K x 1) vector of variances for the mixture,
% - s: (T x 1) prior value for the states in each t,
% - plot: set equal to 1 if you want the plots of marginal posteriors,
% - table: set equal to 1 if you want to save a LaTeX table with the
% results,
% - iter_disp: set equal to 1 if you want to display the code progress.

% OUTPUTS:
% for each parameter:
% - gibbs_1.mean_{parameter}: (scalar) posterior mean,
% - gibbs_1.{parameter}_nse: (scalar) numerical standard error,
% - gibbs_1.{parameter}_ineff: (scalar) inefficiency factor.

n_keep = N - B1;

% Storage
phi_draws = zeros(n_keep, 1);
sigma2_eta_draws = zeros(n_keep, 1);
mu_draws = zeros(n_keep, 1);
beta_draws = zeros(n_keep, 1);
h_draws = zeros(n_keep, T);
logw_draws = zeros(n_keep, 1);

% Gibbs sampler
keep_idx = 0;

for iter = 1:N
    % Step 1: sample \phi and \sigma_{\eta}^2 (with caching)
    [phi_new, sigma2_eta_new] = draw_phi_sigma2_eta(T, M, B, y, s, m, v2, c, phi, sigma2_eta);

    % Step 2: sample log volatilities and \mu
    [h, mu] = draw_h_mu(T, y, s, m, v2, c, phi_new, sigma2_eta_new);

    % Step 3: sample states s
    s = draw_s_mix(T, K, y, h, m, q, v2, c);

    % Store draws after burn-in
    if iter > B1
        keep_idx = keep_idx + 1;

        phi_draws(keep_idx) = phi_new;
        sigma2_eta_draws(keep_idx) = sigma2_eta_new;
        mu_draws(keep_idx) = mu;
        beta_draws(keep_idx) = exp(mu/2);

        h_draws(keep_idx, :) = h(:)';
        logw_draws(keep_idx) = log_importance_weight_sv(y, h, c, q, m, v2);
    end

    if iter_disp == 1
        fprintf('Iteration %d / %d completed\n', iter, N);
    end
end

% Normalize weights ONCE after all iterations
w_norm = normalize_logweights(logw_draws);
log_Ncj = log(length(w_norm) * w_norm);

% Compute inefficiency factors and numerical standard errors
Bm = floor(n_keep^(1/3));

out_phi = mcmc_nse(phi_draws, n_keep, Bm);
out_mu = mcmc_nse(mu_draws, n_keep, Bm);
out_sig2 = mcmc_nse(sigma2_eta_draws, n_keep, Bm);
out_beta = mcmc_nse(beta_draws, n_keep, Bm);

% Report parameters with weighted means
gibbs_3 = struct();

gibbs_3.mean_phi = sum(w_norm .* phi_draws);
gibbs_3.phi_ineff = out_phi.R;
gibbs_3.phi_nse = out_phi.nse;

gibbs_3.mean_sig2 = sum(w_norm .* sigma2_eta_draws);
gibbs_3.sig2_ineff = out_sig2.R;
gibbs_3.sig2_nse = out_sig2.nse;

gibbs_3.mean_mu = sum(w_norm .* mu_draws);
gibbs_3.mu_ineff = out_mu.R;
gibbs_3.mu_nse = out_mu.nse;

gibbs_3.mean_beta = sum(w_norm .* beta_draws);
gibbs_3.beta_ineff = out_beta.R;
gibbs_3.beta_nse = out_beta.nse;

%% Plots
if plot == 1
    f1 = figure('Units','normalized','Position',[0.15 0.10 0.85 0.50]);
    tl = tiledlayout(1,3);
    sgtitle(tl,'Improved Adapted Gibbs posterior distributions'); 
    
    nexttile; histogram(phi_draws,'Normalization','pdf'); title('\phi'); xline(0.95,'--','True','LineWidth',1.5); grid on;
    nexttile; histogram(sigma2_eta_draws,'Normalization','pdf'); title('\sigma_\eta^2'); xline(0.02,'--','True','LineWidth',1.5); grid on;
    nexttile; histogram(beta_draws,'Normalization','pdf'); title('\beta'); xline(1,'--','True','LineWidth',1.5); grid on;

    f2 = figure('Units','normalized','Position',[0.25 0.20 0.45 0.40]);
    histogram(log_Ncj,'Normalization','pdf');
    title('log(N c^j)');
    xlabel('log(N c^j)');
    grid on;

    saveas(f1,'improved_adapted_gibbs_simulation.jpeg')
    saveas(f2,'improved_adapted_gibbs_logweights.jpeg')
end

%% Table for LaTeX
if table == 1
    rowNames = {'\phi', '\sigma^2_{\eta}', '\beta'};
    means  = [gibbs_3.mean_phi;  gibbs_3.mean_sig2; gibbs_3.mean_beta];
    ineff  = [gibbs_3.phi_ineff; gibbs_3.sig2_ineff; gibbs_3.beta_ineff];
    nse    = [gibbs_3.phi_nse;   gibbs_3.sig2_nse; gibbs_3.beta_nse];
    
    fmtMean  = '%.4f';
    fmtIneff = '%.4f';
    fmtNSE   = '%.4f';
    
    latex = "";
    latex = latex + "\begin{table}[htb]" + newline;
    latex = latex + "\centering" + newline;
    latex = latex + "\begin{tabular}{|c|c|c|c|}" + newline;
    latex = latex + "\toprule" + newline;
    latex = latex + "Parameter & Mean & Ineffiency & Numerical SE \\" + newline;
    latex = latex + "\midrule" + newline;
    
    for i = 1:numel(rowNames)
        latex = latex + sprintf("%s & %s & %s & %s \\\\\n", ...
            rowNames{i}, ...
            sprintf(fmtMean,  means(i)), ...
            sprintf(fmtIneff, ineff(i)), ...
            sprintf(fmtNSE,   nse(i)));
    end
    
    latex = latex + "\bottomrule" + newline;
    latex = latex + "\end{tabular}" + newline;
    latex = latex + "\caption{Improved Adapted Gibbs sampler results}" + newline;
    latex = latex + "\label{tab:gibbs3_summary}" + newline;
    latex = latex + "\end{table}";
    
    fid = fopen("gibbs3_summary.tex","w");
    fprintf(fid, "%s", latex);
    fclose(fid);
end

end