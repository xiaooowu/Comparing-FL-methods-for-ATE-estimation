###################################################
# The functions to estimate target ATE mu
###################################################

expit = function(x) {
  1/(1+exp(-x))
}

# To estimate the parameters (by DR) for data with the information from the data_target
Par_DR = function(ps_formula, or_formula, omega, data, data_target, or_model) {
  # The parameters in propensity score model and outcome regression model
  ps_model = glm(as.formula(ps_formula), data = data, family = binomial)
  ps_par = ps_model$coef
  if (is.null(or_model)) {
    or_model = lm(as.formula(or_formula), data = data)
  }
  or_par = or_model$coef
 
  # The model matrices
  A_X = model.matrix(data, object = as.formula(ps_formula))
  Y_AX = model.matrix(data, object = as.formula(or_formula))
  Y_AX_target = model.matrix(data_target, object = as.formula(or_formula))
  
  # The treatment and outcome
  A = data[, all.vars(as.formula(ps_formula))[1]]
  Y = data[, all.vars(as.formula(or_formula))[1]]
 
  # The fitted propensity scores
  ps_predicted = predict(ps_model, type = "response")
  
  # The fitted m's
  Y_AX[,all.vars(as.formula(ps_formula))[1]] = 0
  m0 = predict(or_model, newdata = data.frame(Y_AX))
  
  Y_AX[,all.vars(as.formula(ps_formula))[1]]  = 1
  m1 = predict(or_model, newdata = data.frame(Y_AX))
  
  Y_AX_target[,all.vars(as.formula(ps_formula))[1]] = 0
  m0_target = predict(or_model, newdata = data.frame(Y_AX_target))
  
  Y_AX_target[,all.vars(as.formula(ps_formula))[1]]  = 1
  m1_target = predict(or_model, newdata = data.frame(Y_AX_target))

  # The DR-TATE with density ratio omega
  ate_par = mean(m1_target) + mean(A*omega*(Y-m1)/ps_predicted) - mean(m0_target) - mean((1-A)*omega*(Y-m0)/(1-ps_predicted))
  
  c(ps_par, or_par, ate_par)
}

# To calculate influence function for data with the information from the data_target
calculate_IF = function(ps_formula, or_formula, omega_formula, omega, data, data_target, ratio, or_model) {
  # The parameters in propensity score model and outcome regression model
  ps_model = glm(as.formula(ps_formula), data = data, family = binomial)
  ps_model_target = glm(as.formula(ps_formula), data = data_target, family = binomial)
  ps_par = ps_model$coef
  if (is.null(or_model)) {
    or_model = lm(as.formula(or_formula), data = data)
  }
  or_par = or_model$coef
  
  # The model matrices
  A_X = model.matrix(data, object = as.formula(ps_formula))
  Y_AX = model.matrix(data, object = as.formula(or_formula))
  Y_AX_target = model.matrix(data_target, object = as.formula(or_formula))
  
  # The treatment and outcome
  A = data[, all.vars(as.formula(ps_formula))[1]]
  Y = data[, all.vars(as.formula(or_formula))[1]]
  A_target = data_target[, all.vars(as.formula(ps_formula))[1]]
  Y_target = data_target[, all.vars(as.formula(or_formula))[1]]
  
  # The fitted propensity scores
  ps_predicted = predict(ps_model, type = "response")
  ps_predicted_target = predict(ps_model_target, type = "response")
  
  # The fitted m's
  Y_AX[,all.vars(as.formula(ps_formula))[1]] = 0
  m0 = predict(or_model, newdata = data.frame(Y_AX))
  
  Y_AX[,all.vars(as.formula(ps_formula))[1]]  = 1
  m1 = predict(or_model, newdata = data.frame(Y_AX))
  
  Y_AX_target[,all.vars(as.formula(ps_formula))[1]] = 0
  m0_target = predict(or_model, newdata = data.frame(Y_AX_target))
  
  Y_AX_target[,all.vars(as.formula(ps_formula))[1]]  = 1
  m1_target = predict(or_model, newdata = data.frame(Y_AX_target))
  
  X_k = model.matrix(data, object = as.formula(omega_formula))
  X_target = model.matrix(data_target, object = as.formula(omega_formula))
  
  # The DR-TATE with density ratio omega
  ate_par = mean(m1_target) + mean(A*omega*(Y-m1)/ps_predicted) - mean(m0_target) - mean((1-A)*omega*(Y-m0)/(1-ps_predicted))
  
  # Reviewer 2 "simple" estimator with density ratio omega multiplying the entire AIPW
  ate_reviewer2 = mean(omega*(m1_target + A*(Y-m1_target)/ps_predicted)) - mean(omega*(m0_target + (1-A)*(Y-m0)/(1-ps_predicted)))
  
  # The elements to calculate influence function
  D2_k1 = colMeans((A*omega/ps_predicted - 1)*X_k)
  D2_k0 = colMeans(((1-A)*omega/(1-ps_predicted) - 1)*X_k)
  I_k = solve(crossprod(X_k)*2/nrow(X_k))
  H1 = -t(X_k)%*%diag(omega)%*%X_k
  h = t(X_k)%*%diag(omega) - colMeans(X_k)
  
  IF = list()
  
  IF1 =  - (mean(m1_target) + mean(A_target*(Y_target-m1_target)/ps_predicted_target)) + 
    (Y - m1)*(A*omega/ps_predicted + 2*D2_k1%*%I_k%*%t(X_k)) +
    colMeans((Y - m1)*(A*omega*(ps_predicted-1)/ps_predicted)*X_k)%*%solve(t(X_k*ps_predicted*(1-ps_predicted))%*%X_k)%*%t(X_k)*(A - ps_predicted) +
    colMeans((Y - m1)*(A*omega/ps_predicted)*X_k)%*%(solve(H1)%*%h)
  
  IF0 =  - (mean(m0_target) + mean((1-A_target)*(Y_target-m0_target)/(1-ps_predicted_target))) + 
    (Y - m0)*((1-A)*omega/(1-ps_predicted) + 2*D2_k0%*%I_k%*%t(X_k)) +
    colMeans((Y - m0)*((1-A)*omega*(1-ps_predicted-1)/(1-ps_predicted))*X_k)%*%solve(t(X_k*(1-ps_predicted)*(1-(1-ps_predicted)))%*%X_k)%*%t(X_k)*(1-A - (1-ps_predicted)) +
    colMeans((Y - m0)*((1-A)*omega/(1-ps_predicted))*X_k)%*%(solve(H1)%*%h)
  
  IF[[1]] = IF1 - IF0
  
  IF1 = m1_target + colMeans((Y - m1)*(A*omega/ps_predicted)*X_k)%*%(sqrt(nrow(Y_AX)/nrow(Y_AX_target))*solve(H1)%*%(t(X_target) - colMeans(X_target)))
  
  IF0 = m0_target + colMeans((Y - m0)*((1-A)*omega/(1-ps_predicted))*X_k)%*%(sqrt(nrow(Y_AX)/nrow(Y_AX_target))*solve(H1)%*%(t(X_target) - colMeans(X_target)))
  
  IF[[2]] = IF1 - IF0
  
  return(IF)
}

# To combine the parameters (by DR) and the influence function
Mean_Se = function(ps_formula, or_formula, omega_formula, omega, data, data_target, ratio, or_model) {
  dr_par = Par_DR(ps_formula = as.formula(ps_formula),
                  or_formula = as.formula(or_formula),
                  omega = omega,
                  data = data, data_target = data_target,
                  or_model = or_model)

  IF = calculate_IF(ps_formula = as.formula(ps_formula), 
                    or_formula = as.formula(or_formula), 
                    omega_formula = as.formula(omega_formula),
                    omega = omega,
                    data = data, data_target = data_target, 
                    ratio = ratio,
                    or_model = or_model)
  
  ATE_var = sum(unlist(IF)^2)/nrow(data)^2
  ATE_sw_se = sqrt(ATE_var)
  
  list(tail(dr_par, 1), ATE_sw_se, IF)
}

# To preprocess and combine the parameters (by DR) and the influence function for site k
Mean_Se_k = function(ps_formula, or_formula, omega_formula, data_K, k, target_site, ratio, or_model) {
  # To calculate omega
  if (k == target_site) or_model = NULL
  X_k = model.matrix(data_K[[k]], object = as.formula(omega_formula))
  X_target = model.matrix(data_K[[target_site]], object = as.formula(omega_formula))
  if (ratio == "p") {
    omega = Estimate_omega_p(X_k[,-1], X_target[,-1])
  } else if (ratio == "np") {
    omega = Estimate_omega_np(X_k[,-1], X_target[,-1])
  } else if (ratio == "one") {
    omega = rep(1, nrow(X_k))
  }
  # To filter omega
  if (k == target_site) omega = rep(1, nrow(X_k))
  omega = as.vector(omega)
  if (is.na(sum(omega))) omega = as.vector(rep(1, nrow(X_k)))
  if (min(omega) == 0) omega = as.vector(rep(1, nrow(X_k)))
  
  Mean_Se(ps_formula = ps_formula,
          or_formula = or_formula,
          omega_formula = omega_formula,
          omega = omega,
          data = data_K[[k]], data_target = data_K[[target_site]],
          ratio = ratio,
          or_model = or_model)
}