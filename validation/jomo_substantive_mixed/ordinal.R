set.seed(51439L)
groups <- 32L
site <- rep(seq_len(groups), rep(17:20, length.out = groups))
visit <- sequence(as.integer(table(site)))
n <- length(site)
site_exposure <- rnorm(groups, sd = .38)
site_adjustment <- rnorm(groups, sd = .31)
adjustment <- site_adjustment[site] + rnorm(n)
exposure <- .22 * adjustment + site_exposure[site] + rnorm(n, sd = .83)
arm <- factor(.39 * exposure - .21 * adjustment + rnorm(n) > 0,
              levels = c(FALSE, TRUE), labels = c("control", "active"))
treated <- arm == "active"
random_effect <- matrix(rnorm(groups * 2L), ncol = 2L) %*% rbind(c(.74, -.23), c(0, .88))
eta <- .47 * exposure + .38 * exposure^2 + .37 * treated - .29 * exposure * treated +
    .21 * adjustment + random_effect[site, 1L] + exposure * random_effect[site, 2L]
outcome <- cut(eta + rnorm(n), c(-Inf, -.93, -.12, .92, Inf),
               labels = c("low", "mild", "moderate", "high"), ordered_result = TRUE)
missing_y <- runif(n) < plogis(-2.35 + .32 * adjustment)
event <- ifelse(missing_y, 0, (as.integer(outcome) - 1) / 3)
missing_x <- runif(n) < plogis(-1.65 + .65 * event + .12 * adjustment)
missing_arm <- runif(n) < plogis(-1.72 + .52 * event - .18 * adjustment)
data <- data.frame(outcome = outcome, exposure = exposure, arm = arm, adjustment = adjustment, site = site)
data[missing_x, "exposure"] <- NA
data[missing_arm, "arm"] <- NA
data[missing_y, "outcome"] <- NA
formula <- outcome ~ exposure * arm + I(exposure^2) + adjustment + (1 + exposure | site)
probit_prior <- ordinal::clmm(formula, data = data, Hess = TRUE, link = "probit")
prior <- as.matrix(ordinal::VarCorr(probit_prior)$site)
if (kappa(prior) > 1e8) prior <- diag(ncol(prior))
statistics <- function(completed) {
    stopifnot(!anyNA(completed), identical(levels(completed$arm), levels(arm)),
              identical(levels(completed$outcome), levels(outcome)))
    for (column in names(data)) {
        known <- !is.na(data[[column]])
        stopifnot(all(as.character(completed[[column]][known]) == as.character(data[[column]][known])))
    }
    marker <- completed$exposure
    treated <- completed$arm == "active"
    event <- (as.integer(completed$outcome) - 1) / 3
    high <- completed$outcome == "high"
    c(mean(marker[missing_x]), mean(marker[missing_x]^2), mean((marker * event)[missing_x & !missing_y]),
      mean(treated[missing_arm]), mean((treated * marker)[missing_arm]), mean(event[missing_y]),
      mean((event * treated)[missing_y]), mean((event * marker)[missing_y]),
      mean(high[visit == 1L] & high[visit == 2L]), sapply(levels(outcome), function(level) mean(completed$outcome[missing_y] == level)))
}
draws <- 120L
seeds <- c(4127L, 7643L, 18233L, 59183L)
chains <- lapply(seeds, function(seed) {
    set.seed(seed)
    invisible(capture.output(imputed <- jomo::jomo.clmm(formula, data, nburn = 4500L,
                                                       nbetween = 65L, nimp = draws, output = 0L)))
    names(imputed)[names(imputed) == "clus"] <- "site"
    parts <- split(imputed[imputed$Imputation > 0L, names(data)], imputed$Imputation[imputed$Imputation > 0L])
    stopifnot(length(parts) == draws)
    predictive <- vapply(parts, statistics, numeric(13L))
    set.seed(seed + 10000L)
    iterations <- 4500L + seq_len(draws) * 65L
    invisible(capture.output(trace <- jomo::jomo.clmm.MCMCchain(formula, data,
                                                              nburn = max(iterations), output = 0L)))
    stopifnot(all(trace$collectvarY == 1))
    covariance <- trace$collectcovuY[, , iterations]
    rbind(predictive, trace$collectbetaY[1L, , iterations], covariance[1L, 1L, ],
          covariance[1L, 2L, ], covariance[2L, 2L, ])
})
moments <- do.call(cbind, chains)
chain_means <- vapply(chains, rowMeans, numeric(nrow(moments)))
batches <- vapply(split(seq_len(ncol(moments)), rep(seq_len(ncol(moments) / 30L), each = 30L)),
                  function(indices) rowMeans(moments[, indices]), numeric(nrow(moments)))
mcse <- pmax(apply(batches, 1L, sd) / sqrt(ncol(batches)), apply(chain_means, 1L, sd) / sqrt(ncol(chain_means)))
cat(jsonlite::toJSON(list(R = as.character(getRversion()), jomo = as.character(packageVersion("jomo")),
    ordinal = as.character(packageVersion("ordinal")), data = as.list(data), labels = levels(arm),
    outcome_labels = levels(outcome), visit = visit, formula = paste(deparse(formula), collapse = " "),
    substantive_random_prior = prior, substantive_fixed_initial = probit_prior$beta, substantive_threshold_initial = probit_prior$alpha,
    draws = ncol(moments), seeds = seeds, chain_means = t(chain_means), expected = rowMeans(moments), mcse = mcse),
    auto_unbox = TRUE, digits = 17, na = "null", null = "null", pretty = TRUE), "\n", sep = "")
