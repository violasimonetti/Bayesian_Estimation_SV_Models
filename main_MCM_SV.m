clc;
clear;

alg1 ='C:\Users\violi\OneDrive\Desktop\PhD Courses\Second year\BAYESIAN STATISTICS\Codes\simple_gibbs';
alg2 = 'C:\Users\violi\OneDrive\Desktop\PhD Courses\Second year\BAYESIAN STATISTICS\Codes\adapted_gibbs';
alg3 = 'C:\Users\violi\OneDrive\Desktop\PhD Courses\Second year\BAYESIAN STATISTICS\Codes\improved_adapted_gibbs';

addpath(alg1, alg2, alg3);

% seed for reproducibility
rng(42)

%% Generate path
% % Parameters
% T = 5000; % sample size
% 
% mu = 0; % long-run mean of log-vol
% phi = 0.95; % persistence (must satisfy |phi|<1)
% sigma2_eta = 0.02; % var of log-vol innovations
% beta = exp(mu/2); % scale factor
% 
% [y, ~] = dgp_sv(mu, phi, sigma2_eta, beta, T);
% 
% % plot(y)

%% Algorithm 1: Gibbs sampler
% N = 1000000; % total iterations
% Nvol = 1000;
% B = 50000; % burn-in
% 
% % Initialization
% h = zeros(T,1);   % all zeros
% phi = 0.95;
% sigma2_eta = 0.02;
% mu = 0;
% 
% [gibbs_1] = simple_gibbs(T, N, Nvol, B, y, h, phi, sigma2_eta, mu, 1, 1, 1);

%% Algorithm 2: Adapted Gibbs sampler
% N = 50000; % total iterations % they say 20000 should be enough
% B = 5000; % burn-in
% 
% % Initialization
% K = 7;
% s = zeros(T,1);
% phi = 0.95;
% sigma2_eta = 0.02;
% mu = 0;
% c = 0.001;
% q = [0.00730, 0.10556, 0.00002, 0.04395, 0.34001, 0.24566, 0.25750];
% m = [-10.12999, -3.97281, -8.56686, 2.77786, 0.61942, 1.79518, -1.08819];
% v2 = [5.79596, 2.61369, 5.17950, 0.16735, 0.64009, 0.34023, 1.26261];
% 
% for t = 1:T
%     s(t) = sample_categorical(q);
% end
% 
% [gibbs_2] = adapted_gibbs(T, N, B, K, y, phi, sigma2_eta, mu, c, q, m, v2, s, 0, 0, 1);
% 
% % Posterior estimates
% phi_post = gibbs_2.mean_phi;
% sigma2_eta_post = gibbs_2.mean_sig2;
% mu_post = gibbs_2.mean_mu;
% beta_post = gibbs_2.mean_beta;
% 
% M = 2000;
% [filt_logvol, filt_vol, loglik_tot, loglik] = loglik_sv(M, y, mu_post, phi_post, sigma2_eta_post, beta_post, 1);

%% Algorithm 3: Improved adapted Gibbs sampler --> integrating out log volatilities
% N = 1500; % total iterations % they say 2000 should be enough
% B1 = 100; % burn-in
% M = 100;
% B = 10;
% 
% % Initialization
% K = 7;
% s = zeros(T,1);
% phi = 0.95;
% sigma2_eta = 0.02;
% mu = 0;
% c = 0.001;
% q = [0.00730, 0.10556, 0.00002, 0.04395, 0.34001, 0.24566, 0.25750];
% m = [-10.12999, -3.97281, -8.56686, 2.77786, 0.61942, 1.79518, -1.08819];
% v2 = [5.79596, 2.61369, 5.17950, 0.16735, 0.64009, 0.34023, 1.26261];
% 
% for t = 1:T
%     s(t) = sample_categorical(q);
% end
% 
% [gibbs_3, phi_draws, sigma2_eta_draws, beta_draws, log_Ncj] = improved_adapted_gibbs(N, B1, T, K, M, B, y, s, m, v2, c, q, phi, sigma2_eta, 1, 1, 1);

%% EMPIRICAL APPLICATION: S\&P500
% load data

% EUR/USD
% EURUSD = realized_variance_forex(realized_variance_forex.symbol == categorical("EURUSD"), :);
% ret = diff(log(EURUSD.close_price))*100;
% dailyRV = EURUSD.rv5(2:end)*100^2;
% 
% zeros_EURUSD = find(ret == 0);
% 
% ret(zeros_EURUSD) = [];
% dailyRV(zeros_EURUSD) = [];

% GBP/USD
% GBPUSD = realized_variance_forex(realized_variance_forex.symbol == categorical("GBPUSD"), :);
% ret = diff(log(GBPUSD.close_price))*100;
% dailyRV = GBPUSD.rv5(2:end)*100^2;
% 
% zeros_GBPUSD = find(ret == 0);
% 
% ret(zeros_GBPUSD) = [];
% dailyRV(zeros_GBPUSD) = [];

% USD/JPY
% USDJPY = realized_variance_forex(realized_variance_forex.symbol == categorical("USDJPY"), :);
% ret = diff(log(USDJPY.close_price))*100;
% dailyRV = USDJPY.rv5(2:end)*100^2;
% 
% zeros_USDJPY = find(ret == 0);
% 
% ret(zeros_USDJPY) = [];
% dailyRV(zeros_USDJPY) = [];

y = ret - mean(ret);
T = length(y);

N = 50000; % total iterations % they say 20000 should be enough
B = 5000; % burn-in

% Initialization
K = 7;
s = zeros(T,1);
phi = 0.95;
sigma2_eta = 0.02;
mu = 0;
c = 0.001;
q = [0.00730, 0.10556, 0.00002, 0.04395, 0.34001, 0.24566, 0.25750];
m = [-10.12999, -3.97281, -8.56686, 2.77786, 0.61942, 1.79518, -1.08819];
v2 = [5.79596, 2.61369, 5.17950, 0.16735, 0.64009, 0.34023, 1.26261];

for t = 1:T
    s(t) = sample_categorical(q);
end

[gibbs_2] = adapted_gibbs(T, N, B, K, y, phi, sigma2_eta, mu, c, q, m, v2, s, 1, 1, 1);

% Posterior estimates
phi_post = gibbs_2.mean_phi;
sigma2_eta_post = gibbs_2.mean_sig2;
mu_post = gibbs_2.mean_mu;
beta_post = gibbs_2.mean_beta;

M = 2000; % number of particles
[filt_logvol, filt_vol, loglik_tot, loglik, failed_timepoints] = loglik_sv(M, y, mu_post, phi_post, sigma2_eta_post, beta_post, 1);
