function [gibbs_2] = adapted_gibbs(T, N, B, K, y, phi, sigma2_eta, mu, c, q, m, v2, s, plot, table, iter_disp)
% PURPOSE: This function estimates the parameters of a symmetric SV model
% with an adapted (the vector of volatilities are drawn altogether) Gibbs sampling procedure.

% INPUTS:
% - T: (scalar) sample length,
% - N: (scalar) number of loops,
% - B: (scalar) draws to discard (burn in period),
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
% - gibbs_2.mean_{parameter}: (scalar) posterior mean,
% - gibbs_2.{parameter}_nse: (scalar) numerical standard error,
% - gibbs_2.{parameter}_ineff: (scalar) inefficiency factor.

n_keep = N - B;

% Storage
phi_draws = zeros(n_keep,1);
sigma2_eta_draws = zeros(n_keep,1);
mu_draws = zeros(n_keep,1);
beta_draws = zeros(n_keep,1);

h_draws = zeros(n_keep, T);
logw_draws = zeros(n_keep, 1);

% Gibbs sampler
keep_idx = 0;

for iter = 1:N

    % Step 1: sample log volatilities
    [h, ~, ~] = draw_h_mix(T, y, s, m, v2, c, mu, phi, sigma2_eta);

    % Step 2: sample state variables s
    s = draw_s_mix(T, K, y, h, m, q, v2, c);

    % Step 3: sample sigma_eta^2 from sigma_eta^2 | y, h, phi, mu, beta
    sigma2_eta = draw_sigma2_eta(h, mu, phi, T);

    % Step 4: sample phi from phi | h, mu, beta, sigma_eta^2
    phi = draw_phi(h, mu, sigma2_eta, phi, T);

    % Step 5: sample mu from mu | h, phi, sigma_eta^2
    mu = draw_mu(h, phi, sigma2_eta, T);

    % Store draws after burn-in
    if iter > B
        keep_idx = keep_idx + 1;

        phi_draws(keep_idx) = phi;
        sigma2_eta_draws(keep_idx) = sigma2_eta;
        mu_draws(keep_idx) = mu;
        beta_draws(keep_idx) = exp(mu/2);   % report beta = exp(mu/2)

        h_draws(keep_idx, :) = h(:)';

        % reweighting term
        logw_draws(keep_idx) = log_importance_weight_sv(y, h, c, q, m, v2);

    end

    w_norm = normalize_logweights(logw_draws);
    log_Ncj = log(length(w_norm) * w_norm);

    if iter_disp == 1
        fprintf('Iteration %d / %d completed\n', iter, N);
    end
end

% Compute inefficiency factors and numerical standard errors
% Inefficiency factors are computed on the original sampled chain
% Would not be advisable to compute them on the re-weighted sample since this is not an MCMC chain
% Its serial dependence structure is artificial and does not represent the mixing of the Gibbs sampler
Bm = floor(n_keep^(1/3));

out_phi = mcmc_nse(phi_draws, n_keep, Bm);
out_mu = mcmc_nse(mu_draws, n_keep, Bm);
out_sig2 = mcmc_nse(sigma2_eta_draws, n_keep, Bm);
out_beta = mcmc_nse(beta_draws, n_keep, Bm);

% Report parameters
gibbs_2 = struct();

gibbs_2.mean_phi = sum(w_norm .* phi_draws);
gibbs_2.phi_ineff = out_phi.R;
gibbs_2.phi_nse = out_phi.nse;

gibbs_2.mean_sig2 = sum(w_norm .* sigma2_eta_draws);
gibbs_2.sig2_ineff = out_sig2.R;
gibbs_2.sig2_nse = out_sig2.nse;

gibbs_2.mean_mu = sum(w_norm .* mu_draws);
gibbs_2.mu_ineff = out_mu.R;
gibbs_2.mu_nse = out_mu.nse;

gibbs_2.mean_beta = sum(w_norm .* beta_draws);
gibbs_2.beta_ineff = out_beta.R;
gibbs_2.beta_nse = out_beta.nse;

%% Plots: re-weighted histograms
if plot == 1
    f1 = figure('Units','normalized','Position',[0.15 0.10 0.85 0.50]);
    tl = tiledlayout(1,3);
    sgtitle(tl,'Reweighted posterior distributions and normalized weights');
    
    nexttile; histogram(phi_draws,'Normalization','pdf'); title('\phi'); grid on;
    nexttile; histogram(sigma2_eta_draws,'Normalization','pdf'); title('\sigma_\eta^2'); grid on;
    nexttile; histogram(beta_draws,'Normalization','pdf'); title('\beta'); grid on;
    
    % Second figure: log(N c^j)
    f2 = figure('Units','normalized','Position',[0.25 0.20 0.45 0.40]);
    histogram(log_Ncj,'Normalization','pdf');
    title('log(N c^j)');
    xlabel('log(N c^j)');
    grid on;

    saveas(f1,'adapted_gibbs_GBPUSD.jpeg')
    saveas(f2,'adapted_gibbs_logweights_GBPUSD.jpeg')

end

%% Table for LaTeX
if table == 1
    % rows
    rowNames = {'\phi', '\sigma^2_{\eta}', '\beta'};
    
    % columns
    means  = [gibbs_2.mean_phi;  gibbs_2.mean_sig2; gibbs_2.mean_beta];
    ineff  = [gibbs_2.phi_ineff; gibbs_2.sig2_ineff; gibbs_2.beta_ineff];
    nse    = [gibbs_2.phi_nse;   gibbs_2.sig2_nse; gibbs_2.beta_nse];
    
    % formatting precision
    fmtMean  = '%.4f';
    fmtIneff = '%.4f';
    fmtNSE   = '%.4f';
    
    % create table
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
    latex = latex + "\caption{Adapted Gibbs sampler results}" + newline;
    latex = latex + "\label{tab:gibbs2_summary}" + newline;
    latex = latex + "\end{table}" + newline;
    
    % save table in working directory
    fid = fopen("gibbs2_summary_GBPUSD.tex","w");
    fprintf(fid, "%s", latex);
    fclose(fid);
end

