# Code for each method

invisible(lapply(
  list.files(path = "Method code", pattern = "\\.[Rr]$", full.names = TRUE, recursive = TRUE),
  source
))

run_tan <- function(d, K_sites) {
  sim_dat <- d
  sim_dat$S <- sim_dat$Site
  sim_dat$W <- sim_dat$A
  K <- K_sites
  covars <- grep("^X", names(sim_dat), value = TRUE)
  honesty <- FALSE
  sim_dat_mod <- dplyr::mutate(sim_dat, Model_Site = factor(S))
  aug_data <- CausalForest_aug(K, sim_dat, covars, honesty)
  ef_fit <- EnsemForestAll(aug_data, "Model_Site", covars)
  tan_pred_tau_ef <- ef_fit$predictions[which(aug_data$S == aug_data$Model_Site)]
  mean(tan_pred_tau_ef[sim_dat$S == 1])
}

run_han <- function(d, K_sites, p_dim) {
  assign("K", length(unique(d$Site)), envir = .GlobalEnv)
  assign("p", p_dim, envir = .GlobalEnv)
  p <- p_dim
  K <- K_sites
  target_site <- 1
  results.han <- Get_estimates(site_name = "Site", target_site = target_site,
    outcome_name = "Y", treatment_name = "A", covariate_name = paste0("X", 1:p),
    data = d, lambda = c(0.05, 0.1, 0.25, 0.5, 1, 2, 5, 10),
    number_split = 5, train_size = 0.5)
  results.han[["glmnet_cv"]][["est"]][["mean_combined"]]
}

run_lmer <- function(d) {
  mdl <- lme4::lmer(Y ~ X1 + X2 + X3 + X4 + X5 + A + (1 + A | Site), data = d)
  lme4::fixef(mdl)["A"] + lme4::ranef(mdl)$Site["1", "A"]
}

run_lm <- function(d) {
  mdl2 <- lm(Y ~ X1 + X2 + X3 + X4 + X5 + A, data = d[d$Site == 1, ])
  coef(mdl2)["A"]
}

run_dlmm <- function(d) {
  X <- model.matrix(~ X1 + X2 + X3 + X4 + X5 + A, data = d)
  Z <- as.matrix(cbind(1, d$A))
  id.site <- d$Site
  SiXYZ <- lmm.get.summary(Y = d$Y, X = X, Z = Z, id.site = id.site)
  fit <- lmm.fit(SiXYZ = SiXYZ, pooled = FALSE, reml = TRUE, common.s2 = TRUE)
  as.numeric(fit[["b"]]["A", 1] + fit[["ui"]][[1]][2])
}

run_fedci <- function(d, data_path, fedci_py, site_sizes) {
  on.exit(if (file.exists(data_path)) unlink(data_path), add = TRUE)
  write.csv(d, data_path, row.names = FALSE)
  reticulate::source_python(fedci_py)
  res <- train_and_predict_site(data_path, site_sizes = as.integer(site_sizes),
    split_ratios = 0.7, test_ratios = 0.0, predict_site = 1)
  as.numeric(res[[1]])
}
