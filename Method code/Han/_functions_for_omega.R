###################################################
# The function to solve gamma and omega 
###################################################

# The estimating equations to be solved for gamma
Eqn_gamma = function(gamma, x, xmean_target){
  x = data.matrix(x)
  x = cbind(1, x)
  n = nrow(x)
  eqn = (1/n)*(t(x) %*% (exp(x %*% gamma))) - c(1, xmean_target)
  eqn
}

# Solve the estimating equations to get gamma
Solve_gamma = function(x, xmean_target){
  Eqn_gamma_wrap = function(gamma){
    Eqn_gamma(gamma, x, xmean_target)
  }
  p = ncol(x)
  rootSolve::multiroot(Eqn_gamma_wrap, start = rep(0, p+1))$root
}

# Compute omega for each covariate at each site, f.T(x) / f.Tc(x)
Estimate_omega_p = function(x, x_target) {
  xmean_target = colMeans(x_target)
  gamma = Solve_gamma(x, xmean_target)
  omega = exp(cbind(1, data.matrix(x))%*%as.numeric(gamma))
  omega
}

# Another option to compute omega for each covariate at each site, f.T(x) / f.Tc(x)
Estimate_omega_np = function(x, x_target) {
  densratio_obj = densratio(x_target, x)
  omega = densratio_obj$compute_density_ratio(x)
  omega
}