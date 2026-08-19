###################################################
# The function to get estimates for sparse setting II
###################################################

# Load the required packages
library(MASS)
# To generate skew-normal (SN) distributions
library(sn)
# To estimate the root of the equations
library(rootSolve)
# To estimate density ratio
library(densratio)
# To solve L1-norm penalized regression
library(glmnet)



# Input site name, target site, outcome name, treatment name, covariates name, data name
Get_estimates = function(site_name = "Site", target_site = 1, 
                         outcome_name = "Y", treatment_name = "A", covariate_name = paste0("X", 1:2), 
                         data = data, lambda = c(0, 1e-4, 1e-3, 1e-2, 0.1, 0.25, 0.5, 1), number_split = 3, train_size = 0.5) {
  data_K = split(data, f = data[, site_name])
  
  .split = function(x) {
    n = nrow(x)
    train_ind = sample(1:n, size = round(train_size*n))
    x_train = x[train_ind,]
    x_test = x[-train_ind,]
    return(list(x_train, x_test))
  }
  
  .estimate_split = function(s) {
    data_K_split = lapply(data_K, function(x) .split(x))
    data_K_train = lapply(data_K_split, function(x) x[[1]])
    data_K_test = lapply(data_K_split, function(x) x[[2]])
    
    # Fit outcome model in the training set
    or_model_train = lm(as.formula(paste0(paste(outcome_name, "~", treatment_name, "+"), 
                                          paste(covariate_name, collapse = "+"), collapse = "")), data = do.call(rbind,data_K_train))
    or_model_test = lm(as.formula(paste0(paste(outcome_name, "~", treatment_name, "+"), 
                                         paste(covariate_name, collapse = "+"), collapse = "")), data = do.call(rbind,data_K_train))
    # Get K
    K = length(data_K)
    
    glmnet_Q = NULL
    
    for (lambda_l in lambda) {
      output_train = list()
      output_test = list()
      for (k in 1:K) {
        output_train[[k]] = Mean_Se_k(ps_formula = paste0(paste(treatment_name, "~"), paste(covariate_name, collapse = "+"), collapse = ""),
                                      or_formula = paste0(paste(outcome_name, "~", treatment_name, "+"), paste(covariate_name, collapse = "+"), collapse = ""),
                                      omega_formula = paste0("~ ", paste(covariate_name, collapse = "+"), collapse = ""),
                                      data_K = data_K_train, 
                                      k = k,
                                      target_site = target_site,
                                      ratio = "p", or_model = or_model_train) 
        output_test[[k]] = Mean_Se_k(ps_formula = paste0(paste(treatment_name, "~"), paste(covariate_name, collapse = "+"), collapse = ""),
                                     or_formula = paste0(paste(outcome_name, "~", treatment_name, "+"), paste(covariate_name, collapse = "+"), collapse = ""),
                                     omega_formula = paste0("~ ", paste(covariate_name, collapse = "+"), collapse = ""),
                                     data_K = data_K_test, 
                                     k = k,
                                     target_site = target_site,
                                     ratio = "p", or_model = or_model_test) 
      }
      glmnet_train = tryCatch(Adaptive_mu(output_train, target_site = target_site, method = "glmnet", lambda = lambda_l), error = function(e) NULL)
      glmnet_Q = c(glmnet_Q, Calculate_Q(output_test, target_site = 1, eta =  glmnet_train$eta))
    }
    return(list(glmnet_Q = glmnet_Q))
  }
  
  glmnet_Q_mat = NULL
  
  count = 0
  for (s in 1:(number_split*2)) {
    Q_est = tryCatch(.estimate_split(s), error = function(e) NULL)
    if (is.null(Q_est)) {
      next
    } else count = count + 1
    if (count >= number_split) break
    glmnet_Q_mat = rbind(glmnet_Q_mat, Q_est$glmnet_Q)
  }
  
  glmnet_Q = colMeans(glmnet_Q_mat)
  
  or_model = lm(as.formula(paste0(paste(outcome_name, "~", treatment_name, "+"), 
                                  paste(covariate_name, collapse = "+"), collapse = "")), data = do.call(rbind,data_K))
  output = list()
  for (k in 1:K) {
    output[[k]] = tryCatch(Mean_Se_k(ps_formula = paste0(paste(treatment_name, "~"), paste(covariate_name, collapse = "+"), collapse = ""),
                                     or_formula = paste0(paste(outcome_name, "~", treatment_name, "+"), paste(covariate_name, collapse = "+"), collapse = ""),
                                     omega_formula = paste0("~ ", paste(covariate_name, collapse = "+"), collapse = ""),
                                     data_K = data_K, 
                                     k = k,
                                     target_site = target_site,
                                     ratio = "p", or_model = or_model), error = function(e) NULL)
  }
  glmnet_cv = tryCatch(Adaptive_mu(output, target_site = target_site, method = "glmnet", lambda = lambda[which.min(glmnet_Q)]), error = function(e) NULL)
  # ss = tryCatch(Adaptive_mu(output, target_site = target_site, method = "ss", lambda = NULL), error = function(e) NULL)
  # ivw = tryCatch(Adaptive_mu(output, target_site = target_site, method = "ivw", lambda = NULL), error = function(e) NULL)
  ss = NULL
  ivw = NULL
  
  output = list()
  for (k in 1:K) {
    output[[k]] = tryCatch(Mean_Se_k(ps_formula = paste0(paste(treatment_name, "~"), paste(covariate_name, collapse = "+"), collapse = ""),
                                     or_formula = paste0(paste(outcome_name, "~", treatment_name, "+"), paste(covariate_name, collapse = "+"), collapse = ""),
                                     omega_formula = paste0("~ ", paste(covariate_name, collapse = "+"), collapse = ""),
                                     data_K = data_K, 
                                     k = k,
                                     target_site = target_site,
                                     ratio = "one", or_model = or_model), error = function(e) NULL)
  }
  
  
  # ss_naive = tryCatch(Adaptive_mu(output, target_site = target_site, method = "ss", lambda = NULL), error = function(e) NULL)
  
  # list(glmnet_cv = glmnet_cv, ss = ss, ss_naive = ss_naive, ivw=ivw)
  list(glmnet_cv = glmnet_cv)
}
