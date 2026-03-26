function [gibbs_1] = simple_gibbs(T, N, Nvol, B, y, h, phi, sigma2_eta, mu, plot, table, iter_disp)
% PURPOSE: This function estimates the parameters of a symmetric SV model
% with a simple Gibbs sampling procedure.

% INPUTS:
% - T: (scalar) sample length,
% - N: (scalar) number of loops,
% - Nvol: (scalar) number of loops for volatility initialization,
% - B: (scalar) draws to discard (burn in period),
% - y: (T x 1) vector of observations,
% - h: (T x 1) prior values for the vector of log-volatilities,
% - phi: (scalar) prior value for \phi,
% - sigma2_eta: (scalar) prior value for \sigma^2_{\eta},
% - mu: (scalar) prior value for \mu (we estimate \mu and report
% \beta=\exp(\mu/2),
% - plot: set equal to 1 if you want the plots of marginal posteriors,
% - table: set equal to 1 if you want to save a LaTeX table with the
% results,
% - iter_disp: set equal to 1 if you want to display the code progress.

% OUTPUTS:
% for each parameter:
% - gibbs_1.mean_{parameter}: (scalar) posterior mean,
% - gibbs_1.{parameter}_nse: (scalar) numerical standard error,
% - gibbs_1.{parameter}_ineff: (scalar) inefficiency factor.

n_keep = N - B;

% Storage
phi_draws = zeros(n_keep,1);
sigma2_eta_draws = zeros(n_keep,1);
mu_draws = zeros(n_keep,1);
beta_draws = zeros(n_keep,1);   % beta = exp(mu/2)

% Simulate first the log vol for Nvol times
for iter_vol = 1:Nvol

    % Step 1: sample h_t from h_t | h_{\t}, y, theta for t=1,...,T
    % Update h_1
    h(1) = draw_h_init(y(1), h(2), mu, phi, sigma2_eta);

    % Update interior states h_2,...,h_{T-1}
    for t = 2:T-1
        h(t) = draw_ht(y(t), h(t-1), h(t+1), mu, phi, sigma2_eta);
    end

    % Update h_T
    h(T) = draw_h_final(y(T), h(T-1), mu, phi, sigma2_eta);

end

% Gibbs sampler
keep_idx = 0;

for iter = 1:N

    % Step 1: sample h_t from h_t | h_{\t}, y, theta for t=1,...,T
    % Update h_1
    h(1) = draw_h_init(y(1), h(2), mu, phi, sigma2_eta);

    % Update interior states h_2,...,h_{T-1}
    for t = 2:T-1
        h(t) = draw_ht(y(t), h(t-1), h(t+1), mu, phi, sigma2_eta);
    end

    % Update h_T
    h(T) = draw_h_final(y(T), h(T-1), mu, phi, sigma2_eta);

    % Step 2: sample sigma_eta^2 from sigma_eta^2 | y, h, phi, mu, beta
    sigma2_eta = draw_sigma2_eta(h, mu, phi, T);

    % Step 3: sample phi from phi | h, mu, beta, sigma_eta^2
    phi = draw_phi(h, mu, sigma2_eta, phi, T);

    % Step 4: sample mu from mu | h, phi, sigma_eta^2
    mu = draw_mu(h, phi, sigma2_eta, T);

    % Store draws after burn-in
    if iter > B
        keep_idx = keep_idx + 1;

        phi_draws(keep_idx) = phi;
        sigma2_eta_draws(keep_idx) = sigma2_eta;
        mu_draws(keep_idx) = mu;
        beta_draws(keep_idx) = exp(mu/2);   % report beta = exp(mu/2)

    end

    if iter_disp == 1
        fprintf('Iteration %d / %d completed\n', iter, N);
    end
end

% Compute inefficiency factors and numerical standard errors
Bm = floor(N^(1/3));

out_phi = mcmc_nse(phi_draws, N, Bm);
out_mu = mcmc_nse(mu_draws, N, Bm);
out_sig2 = mcmc_nse(sigma2_eta_draws, N, Bm);
out_beta = mcmc_nse(beta_draws, N, Bm);

% Report parameters
gibbs_1 = struct();

gibbs_1.mean_phi = mean(phi_draws);
gibbs_1.phi_ineff = out_phi.R;
gibbs_1.phi_nse = out_phi.nse;

gibbs_1.mean_sig2 = mean(sigma2_eta_draws);
gibbs_1.sig2_ineff = out_sig2.R;
gibbs_1.sig2_nse = out_sig2.nse;

gibbs_1.mean_mu = mean(mu_draws);
gibbs_1.mu_ineff = out_mu.R;
gibbs_1.mu_nse = out_mu.nse;

gibbs_1.mean_beta = mean(beta_draws);
gibbs_1.beta_ineff = out_beta.R;
gibbs_1.beta_nse = out_beta.nse;

%% Plots
if plot == 1
    f1 = figure('Units','normalized','Position',[0.15 0.10 0.85 0.50]);
    tl = tiledlayout(1,3);
    sgtitle(tl,'Simple Gibbs posterior distributions'); 
    
    nexttile; histogram(phi_draws,'Normalization','pdf'); title('\phi'); xline(0.95,'--','True','LineWidth',1.5); grid on;
    nexttile; histogram(sigma2_eta_draws,'Normalization','pdf'); title('\sigma_\eta^2'); xline(0.02,'--','True','LineWidth',1.5); grid on;
    nexttile; histogram(beta_draws,'Normalization','pdf'); title('\beta'); xline(1,'--','True','LineWidth',1.5); grid on;

    saveas(f1,'simple_gibbs_simulation.jpeg')
end

%% Table for LaTeX
if table == 1
    % rows
    rowNames = {'\phi', '\sigma^2_{\eta}', '\beta'};
    
    % columns
    means  = [gibbs_1.mean_phi;  gibbs_1.mean_sig2; gibbs_1.mean_beta];
    ineff  = [gibbs_1.phi_ineff; gibbs_1.sig2_ineff; gibbs_1.beta_ineff];
    nse    = [gibbs_1.phi_nse;   gibbs_1.sig2_nse; gibbs_1.beta_nse];
    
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
    latex = latex + "\caption{Simple Gibbs sampler results}" + newline;
    latex = latex + "\label{tab:gibbs1_summary}" + newline;
    latex = latex + "\end{table}";
    
    % save table in working directory
    fid = fopen("gibbs1_summary.tex","w");
    fprintf(fid, "%s", latex);
    fclose(fid);
end
