# Data-generating models

# Used for different source size and different treatment-effect variance.
generate_data_base <- function(seed, n_source = 200, n_target = 200,
                               K = 10, p = 5, true_value = 3,
                               true_effect_variance = 1) {
  sparsity = 0.4
  set.seed(seed)
  n_nontarget = rep(n_source, K - 1)
  n_vec = c(n_target, n_nontarget)
  N = sum(n_vec)

  mu_list = list()
  alpha_list = list()
  for (k in 1:K) {
    if (k == 1) {
      mu_list[[k]] = (rep(0.5, p) + 2) * seq(0.06, 0.04, length = p)
      alpha_list[[k]] = 0
    } else {
      mu_list[[k]] = (rep(0.5, p) + 2) * seq(0.06, 0.04, length = p)
      alpha_list[[k]] = sparsity * 2 / p
    }
  }

  generate_X = function(n_vec, mu_list) {
    K = length(n_vec)
    p = length(mu_list[[1]])
    X_list = list()
    for (k in 1:K) {
      X_temp = do.call(rbind, lapply(1:n_vec[k], function(x)
        sn::rsn(n = p, xi = mu_list[[k]], omega = 1,
                alpha = alpha_list[[k]], tau = 0, dp = NULL)))
      colnames(X_temp) = paste0("X", seq(1:p))
      X_list[[k]] = cbind(Site = k, X_temp)
    }
    do.call(rbind, X_list)
  }

  X = generate_X(n_vec = n_vec, mu_list = mu_list)
  or_true_beta0 = seq(0.4, 1.2, length = p)
  or_true_beta1 = seq(0.4, 1.2, length = p)
  set.seed(seed)
  random_error = rnorm(N, 0, 2 * sqrt(p / 2))
  intercept = rnorm(K, 0, 1)
  site_intercept = rep(intercept, times = n_vec)
  source_delta = rnorm(K - 1, true_value, sqrt(true_effect_variance))
  tau = rep(c(true_value, source_delta), times = n_vec)
  Y1 = site_intercept + X[, -1] %*% or_true_beta1 + tau + random_error
  Y0 = site_intercept + X[, -1] %*% or_true_beta0 + random_error
  ps_true_beta = seq(0.5, -0.5, length = p)
  pr = 1 / (1 + exp(-X[, -1] %*% ps_true_beta))
  set.seed(seed)
  A = rbinom(N, 1, pr)
  Y = Y1 * A + Y0 * (1 - A)
  data.frame(X, A, Y, tau)
}

# Used for covariate distribution shift
generate_data_cov_shift <- function(seed, n_source = 200, n_target = 200,
                                    K, p, true_value = 3,
                                    true_effect_variance = 1, shift) {
  sparsity = 0.4
  set.seed(seed)
  n_nontarget = rep(n_source, K - 1)
  n_vec = c(n_target, n_nontarget)
  N = sum(n_vec)
  mu_list = list()
  alpha_list = list()

  if (shift == 1) {
    for (k in 1:K) {
      if (k == 1) {
        mu_list[[k]] = rep(0, p) + seq(0.6, 0.4, length = p)
        alpha_list[[k]] = 0
      } else {
        mu_list[[k]] = rep(0, p) + seq(0.6, 0.4, length = p)
        alpha_list[[k]] = sparsity * 2 / p
      }
    }
  } else if (shift == 2) {
    for (k in 1:K) {
      if (k == 1) {
        mu_list[[k]] = rep(0, p) + seq(0.6, 0.4, length = p)
        alpha_list[[k]] = 0
      } else if (k == 2 | k == 4 | k == 6 | k == 8 | k == 10) {
        mu_list[[k]] = rep(2, p) + seq(0.6, 0.4, length = p)
        alpha_list[[k]] = sparsity * 2 / p
      } else {
        mu_list[[k]] = rep(0, p) + seq(0.6, 0.4, length = p)
        alpha_list[[k]] = sparsity * 2 / p
      }
    }
  } else if (shift == 3) {
    for (k in 1:K) {
      if (k == 1) {
        mu_list[[k]] = rep(0, p) + seq(0.6, 0.4, length = p)
        alpha_list[[k]] = 0
      } else {
        mu_list[[k]] = rep(2, p) + seq(0.6, 0.4, length = p)
        alpha_list[[k]] = sparsity * 2 / p
      }
    }
  }

  generate_X = function(n_vec, mu_list) {
    K = length(n_vec)
    p = length(mu_list[[1]])
    X_list = list()
    for (k in 1:K) {
      X_temp = do.call(rbind, lapply(1:n_vec[k], function(x)
        sn::rsn(n = p, xi = mu_list[[k]], omega = 1,
                alpha = alpha_list[[k]], tau = 0, dp = NULL)))
      colnames(X_temp) = paste0("X", seq(1:p))
      X_list[[k]] = cbind(Site = k, X_temp)
    }
    do.call(rbind, X_list)
  }

  X = generate_X(n_vec, mu_list)
  or_true_beta0 = seq(0.4, 1.2, length = p)
  or_true_beta1 = seq(0.4, 1.2, length = p)
  set.seed(seed)
  random_error = rnorm(N, 0, 2 * sqrt(p / 2))
  intercept = rnorm(K, 0, 1)
  site_intercept = rep(intercept, times = n_vec)
  source_delta = rnorm(K - 1, true_value, sqrt(true_effect_variance))
  site_effect = rep(c(true_value, source_delta), times = n_vec)
  tau = site_effect
  Y1 = site_intercept + X[, -1] %*% or_true_beta1 + tau + random_error
  Y0 = site_intercept + X[, -1] %*% or_true_beta0 + random_error
  ps_true_beta = seq(0.5, -0.5, length = p)
  pr = 1 / (1 + exp(-X[, -1] %*% ps_true_beta))
  set.seed(seed)
  A = rbinom(N, 1, pr)
  Y = Y1 * A + Y0 * (1 - A)
  data.frame(X, A, Y, tau)
}

# Used for model misspecification
generate_data_model_mis <- function(seed, n_source = 200, n_target = 200,
                                    K = 10, p = 5, true_value = 3,
                                    true_effect_variance = 1) {
  sparsity = 0.4
  set.seed(seed)
  n_nontarget = rep(n_source, K - 1)
  n_vec = c(n_target, n_nontarget)
  N = sum(n_vec)
  mu_list = list()
  alpha_list = list()
  for (k in 1:K) {
    if (k == 1) {
      mu_list[[k]] = (rep(0.5, p) + 2) * seq(0.6, 0.4, length = p)
      alpha_list[[k]] = 0
    } else {
      mu_list[[k]] = (rep(0.5, p) + 2) * seq(0.6, 0.4, length = p)
      alpha_list[[k]] = sparsity * 2 / p
    }
  }
  generate_X = function(n_vec, mu_list) {
    K = length(n_vec)
    p = length(mu_list[[1]])
    X_list = list()
    for (k in 1:K) {
      X_temp = do.call(rbind, lapply(1:n_vec[k], function(x)
        sn::rsn(n = p, xi = mu_list[[k]], omega = 1,
                alpha = alpha_list[[k]], tau = 0, dp = NULL)))
      colnames(X_temp) = paste0("X", seq(1:p))
      X_list[[k]] = cbind(Site = k, X_temp)
    }
    do.call(rbind, X_list)
  }
  X = generate_X(n_vec, mu_list)
  or_true_beta0 = seq(0.4, 1.2, length = p)
  or_true_beta1 = seq(0.4, 1.2, length = p)
  set.seed(seed)
  random_error = rnorm(N, 0, 2 * sqrt(p / 2))
  intercept = rnorm(K, 0, 1)
  site_intercept = rep(intercept, times = n_vec)
  source_delta = rnorm(K - 1, true_value, true_effect_variance)
  tau = rep(c(true_value, source_delta), times = n_vec)
  Xmat = as.matrix(X[, -1])
  Y1 = site_intercept + Xmat %*% or_true_beta1 + 7 * Xmat[, 1] * Xmat[, 2] + tau + random_error
  Y0 = site_intercept + Xmat %*% or_true_beta1 + 7 * Xmat[, 1] * Xmat[, 2] + random_error
  ps_true_beta = seq(0.5, -0.5, length = p)
  pr = 1 / (1 + exp(-X[, -1] %*% ps_true_beta))
  set.seed(seed)
  A = rbinom(N, 1, pr)
  Y = Y1 * A + Y0 * (1 - A)
  data.frame(X, A, Y, tau)
}
