source("generate_data_models.R")
source("run_methods.R")

library(lme4)
library(dplyr)
library(sn)
library(reticulate)

# Generate data: different source-site size example
seed <- 1
n_source <- 50
K_sites <- 10
p_dim <- 5
d <- generate_data_base(
  seed = seed,
  n_source = n_source,
  K = K_sites,
  p = p_dim
)

# For a different treatment-effect variance example, use this instead:
# d <- generate_data_base(seed = seed, K = K_sites, p = p_dim,
#                         true_effect_variance = 5)

# For a covariate-shift example, use this instead:
# d <- generate_data_cov_shift(seed = seed, K = K_sites, p = p_dim, shift = 2)

# For an outcome-model-misspecification example, use this instead:
# d <- generate_data_model_mis(seed = seed, K = K_sites, p = p_dim, n_target = 50)

# Run each method
true_ATE <- mean(d$tau[d$Site == 1])
tan_ATE <- run_tan(d, K_sites)
Han_ATE <- run_han(d, K_sites, p_dim)
lmer_ATE <- run_lmer(d)
lm_ATE <- run_lm(d)
DLMM_ATE <- run_dlmm(d)

data_path <- file.path("dif_source_fedci_example.csv")
site_sizes <- c(200, rep(n_source, K_sites - 1))
fedci_ATE <- run_fedci(d, data_path, fedci_py, site_sizes)

results <- data.frame(
  true_ATE = true_ATE,
  tan_ATE = tan_ATE,
  Han_ATE = Han_ATE,
  lmer_ATE = lmer_ATE,
  lm_ATE = lm_ATE,
  DLMM_ATE = DLMM_ATE,
  fedci_ATE = fedci_ATE
)

print(results)
