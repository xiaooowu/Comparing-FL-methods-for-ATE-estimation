############################################################
# The function to calculate weights eta for the adaptive mu.
############################################################

Adaptive_mu = function(output, target_site = 1, method = "ss", lambda = 0.01) {
  # To withdraw the mean, se, IF for all the K sites
  ATE_mean = unlist(lapply(output, function(x) x[1]))
  ATE_se = unlist(lapply(output, function(x) x[2]))
  ATE_IF_k = lapply(output, function(x) as.vector(x[[3]][[1]]))
  ATE_IF_target = lapply(output, function(x) as.vector(x[[3]][[2]]))
  # To kill this seed if the influence functions contain infinite numbers
  if (abs(sum(unlist(ATE_IF_k)) + sum(unlist(ATE_IF_target))) == Inf) return(NULL)
  # To calculate the input for solving the weights eta
  delta = ATE_mean - ATE_mean[target_site]
  K = length(ATE_mean)
  n_vec = unlist(lapply(ATE_IF_k, function(x) length(x)))
  IF_diff = NULL
  for (k in 1:K) {
    IF_diff_k = matrix(0, n_vec[k], K)
    if (k == target_site) {
      IF_diff_k[,k] = as.vector(ATE_IF_k[[k]] + ATE_IF_target[[k]])
      IF_diff_k[,-k] = replicate(K-1, IF_diff_k[,k]) - do.call(cbind, ATE_IF_target[-k])
    } else IF_diff_k[,k] = - ATE_IF_k[[k]] - delta[k]
    IF_diff = rbind(IF_diff, IF_diff_k)
  }
  # To solve the weights eta by one of the three approaches
  #  SS, IVW, or FACE
  if (method == "ss") {
    eta = (n_vec/sum(n_vec))[-target_site]
  } else if (method == "ivw") {
    eta = ((1/ATE_se^2)/(sum(1/ATE_se^2)))[-target_site]
  } else if (method == "glmnet") {
    if (is.null(lambda)) {
      cvfit = cv.glmnet(x = IF_diff[,-target_site], y = IF_diff[,target_site])
      lambda = cvfit$lambda.min
    }
    fit = glmnet(x = IF_diff[,-target_site], y = IF_diff[,target_site], 
                 penalty.factor = delta[-target_site]^2,
                 intercept = FALSE,
                 alpha = 1,
                 lambda = lambda,
                 lower.limits = 0,
                 upper.limits = 1)
    eta = coef(fit, s = lambda)[2:K]
  }
  eta0 = rep(1-sum(eta), K)
  eta0[-target_site] = eta
  eta = eta0
  # To calculate variance for the combined estimator and the target-only estimator
  com_var = sum(eta^2*ATE_se^2)
  com_std = sqrt(com_var) + sum(eta^2*delta^2)
  tar_var = ATE_se[target_site]^2
  tar_std = sqrt(tar_var)
  
  list(est = c(mean_target = ATE_mean[target_site], mean_combined = ATE_mean[target_site] - sum(eta[-target_site]*(ATE_mean[target_site] - ATE_mean[-target_site])), 
               std_target = tar_std, 
               std_combined = com_std),
       lambda = lambda,
       eta = eta,
       ATE_mean = ATE_mean)
}


############################################################
# The function to calculate Q statistics for tuning lambda
############################################################

Calculate_Q = function(output, target_site = 1, eta) {
  # To withdraw the mean, se, IF for all the K sites
  ATE_mean = unlist(lapply(output, function(x) x[1]))
  ATE_se = unlist(lapply(output, function(x) x[2]))
  ATE_IF_k = lapply(output, function(x) as.vector(x[[3]][[1]]))
  ATE_IF_target = lapply(output, function(x) as.vector(x[[3]][[2]]))
  # To calculate the input for solving the weights eta
  delta = ATE_mean - ATE_mean[target_site]
  K = length(ATE_mean)
  n_vec = unlist(lapply(ATE_IF_k, function(x) length(x)))
  IF_diff = NULL
  for (k in 1:K) {
    IF_diff_k = matrix(0, n_vec[k], K)
    if (k == target_site) {
      IF_diff_k[,k] = as.vector(ATE_IF_k[[k]] + ATE_IF_target[[k]])
      IF_diff_k[,-k] = replicate(K-1, IF_diff_k[,k]) - do.call(cbind, ATE_IF_target[-k])
    } else IF_diff_k[,k] = - ATE_IF_k[[k]] - delta[k]
    IF_diff = rbind(IF_diff, IF_diff_k)
  }
  # Q = sum((IF_diff[,target_site] - IF_diff[,-target_site]%*%eta[-target_site])^2)
  Q = sum((IF_diff[,target_site] - IF_diff[,-target_site]%*%eta[-target_site])^2) + var(ATE_mean)*(sum(abs(IF_diff[,target_site] - IF_diff[,-target_site]%*%eta[-target_site])))
  Q
}
  
  