for (package in c("JMbayes2", "jsonlite", "nlme", "survival")) {
  if (!requireNamespace(package, quietly = TRUE)) {
    stop("The package reference requires ", package, ".")
  }
}

set.seed(28131L)
id <- seq_len(72L)
x <- ((id * 17L) %% 31L - 15L) / 10
b0 <- rnorm(length(id), sd = 0.47)
b1 <- 0.28 * b0 + rnorm(length(id), sd = 0.16)
event <- 0.5 + rexp(length(id), rate = 0.45 * exp(0.3 * x + 0.8 * b0))
follow <- pmin(event, 3.8 + 1.2 * ((id * 53L) %% 67L) / 66)
status <- as.integer(event <= follow)
clinical <- data.frame(id = id, follow = follow, status = status, x = x)
long <- do.call(rbind, lapply(id, function(i) {
  time <- seq(0, 0.92 * follow[i], length.out = 5L)
  y <- 0.3 + 0.13 * time + b0[i] + b1[i] * time + rnorm(length(time), sd = 0.18)
  data.frame(id = i, time = time, y = y)
}))

long_fit <- nlme::lme(y ~ time, random = ~ time | id, data = long)
event_fit <- survival::coxph(survival::Surv(follow, status) ~ x, data = clinical, x = TRUE, model = TRUE)
fit <- JMbayes2::jm(
  event_fit, long_fit, time_var = "time", data_Surv = clinical, id_var = "id",
  control = list(Bsplines_degree = 0L, base_hazard_segments = 1L, diff = 0L,
                 GK_k = 15L, n_chains = 1L, n_iter = 1600L, n_burnin = 400L,
                 seed = 212L, cores = 1L)
)
new <- data.frame(id = 111L, time = c(0, 0.35, 0.8), y = c(0.68, 0.74, 0.77),
                  follow = 1, status = 0L, x = 0.4)
prediction <- predict(
  fit, newdata = new, times = c(1.5, 2, 3, 4), process = "event",
  control = list(n_samples = 1200L, n_mcmc = 120L, cores = 1L, seed = 536L,
                 return_params_mcmc = TRUE, return_mcmc = TRUE)
)
draws <- prediction$params_mcmc
stopifnot(ncol(draws$bs_gammas) == 1L, ncol(draws$alphas) == 1L, length(draws$betas) == 1L)

# The event predictor reports coefficients on the original design scale.
# The spline intercept retains the centering from its fitted design.
parameters <- unname(cbind(
  draws$betas[[1L]], draws$sigmas[, 1L],
  draws$D[1L, 1L, ], draws$D[1L, 2L, ], draws$D[2L, 2L, ],
  exp(draws$bs_gammas[, 1L]), draws$alphas[, 1L],
  draws$gammas[, 1L] * new$x[1L] - draws$W_std_gammas[, 1L] - draws$Wlong_std_alphas[, 1L],
  draws$b[1L, 1L, ], draws$b[1L, 2L, ]
))
cat(jsonlite::toJSON(list(
  version = as.character(packageVersion("JMbayes2")),
  measurements = new$y, measurement_times = new$time,
  landmark = new$follow[1L], horizons = prediction$times,
  parameters = parameters, risk = prediction$pred, sampled_risks = t(prediction$mcmc)
), digits = NA, auto_unbox = TRUE), "\n", sep = "")
