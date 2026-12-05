set.seed(46932L)
groups <- 42L
sizes <- rep(12:15, length.out = groups)
site <- rep(seq_len(groups), sizes)
visit <- sequence(sizes)
n <- length(site)
site_risk <- rnorm(groups)
site_x <- .46 * site_risk + rnorm(groups, sd = .42)
site_y <- .29 * site_risk + rnorm(groups, sd = .57)
adjustment <- .14 * site_risk[site] + rnorm(n)
exposure <- site_x[site] + .24 * adjustment + rnorm(n, sd = .79)
arm <- factor(.3 * exposure + .2 * site_risk[site] + rnorm(n) > 0,
              levels = c(FALSE, TRUE), labels = c("control", "active"))
active <- arm == "active"
random_slope <- rnorm(groups, sd = .34)
local_risk <- site_risk[site]
outcome <- .64 + .35 * exposure + .28 * exposure^2 + .44 * active + .21 * adjustment +
    .38 * local_risk + .24 * exposure * local_risk + site_y[site] + random_slope[site] * exposure + rnorm(n, sd = .65)
missing_y <- runif(n) < plogis(-2.75 + .2 * exposure)
observed_y <- ifelse(missing_y, 0, pmin(outcome, 5))
missing_x <- runif(n) < plogis(-1.56 + .24 * observed_y)
missing_arm <- runif(n) < plogis(-1.64 + .15 * observed_y + .23 * adjustment)
missing_site <- seq_len(groups) %% 5L == 2L
data <- data.frame(outcome, exposure, arm, adjustment, risk = local_risk, site)
data[missing_y, "outcome"] <- NA
data[missing_x, "exposure"] <- NA
data[missing_arm, "arm"] <- NA
data[missing_site[site], "risk"] <- NA
level <- c(1L, 1L, 1L, 1L, 2L, 2L)
formula <- outcome ~ exposure * risk + I(exposure^2) + arm + adjustment + (1 + exposure | site)
if ("--parameters" %in% commandArgs(trailingOnly = TRUE)) {
    seeds <- c(3571L, 19073L, 8429L, 9487L)
    keep <- 3500L + seq_len(96L) * 65L
    chains <- lapply(seeds, function(seed) {
        set.seed(seed)
        invisible(capture.output(fit <- jomo::jomo.lmer.MCMCchain(formula, data, level = level,
                                                                 nburn = max(keep), output = 0L)))
        stopifnot(all(fit$collectomega[3L, 3L, keep] == 1))
        omega <- fit$collectomega[, , keep]
        psi <- fit$collectcovu[, , keep]
        b <- fit$collectu[, , keep]
        rbind(fit$collectbeta[1L, , keep], fit$collectbeta2[1L, 1L, keep], omega[1L, 1L, ], omega[2L, 2L, ],
              omega[1L, 2L, ], psi[1L, 1L, ], psi[2L, 2L, ], psi[3L, 3L, ], psi[4L, 4L, ],
              psi[1L, 4L, ], psi[2L, 4L, ], colMeans(b[, 1L, ] * b[, 4L, ]))
    })
    moments <- do.call(cbind, chains)
    chain_means <- vapply(chains, rowMeans, numeric(nrow(moments)))
    batches <- vapply(split(seq_len(ncol(moments)), rep(seq_len(ncol(moments) / 24L), each = 24L)),
                      function(i) rowMeans(moments[, i]), numeric(nrow(moments)))
    mcse <- pmax(apply(batches, 1L, sd) / sqrt(ncol(batches)), apply(chain_means, 1L, sd) / sqrt(ncol(chain_means)))
    cat(jsonlite::toJSON(list(R = as.character(getRversion()), jomo = as.character(packageVersion("jomo")),
        formula = paste(deparse(formula), collapse = " "), draws = ncol(moments), seeds = seeds,
        expected = rowMeans(moments), mcse = mcse, chain_means = t(chain_means)),
        auto_unbox = TRUE, digits = 17, pretty = TRUE), "\n", sep = "")
    quit(save = "no")
}
fixed <- lme4::lmer(formula, data = data)
variance <- as.matrix(lme4::VarCorr(fixed)$site)
if (kappa(variance) > 1e8) variance <- diag(ncol(variance))
missing_risk <- missing_site[site]
statistics <- function(imp) {
    stopifnot(!anyNA(imp), all(vapply(split(imp$risk, imp$site), function(x) length(unique(x)) == 1L, logical(1))))
    for (name in names(data)) {
        known <- !is.na(data[[name]])
        stopifnot(all(as.character(imp[[name]][known]) == as.character(data[[name]][known])))
    }
    site_risk <- imp$risk[!duplicated(site)]
    site_exposure <- as.vector(tapply(imp$exposure, imp$site, mean))
    site_outcome <- as.vector(tapply(imp$outcome, imp$site, mean))
    treated <- imp$arm == "active"
    fit <- lme4::lmer(formula, data = imp, control = lme4::lmerControl(check.conv.singular = "ignore"))
    cov <- as.matrix(lme4::VarCorr(fit)$site)
    c(mean(site_risk[missing_site]), mean(site_risk[missing_site]^2),
      mean((site_risk * site_exposure)[missing_site]), mean((site_risk * site_outcome)[missing_site]),
      mean(imp$exposure[missing_x]), mean(imp$exposure[missing_x]^2),
      mean((imp$exposure * imp$risk)[missing_x & missing_risk]), mean(treated[missing_arm]),
      mean((treated * imp$risk)[missing_arm & missing_risk]), mean(imp$outcome[missing_y]),
      mean(imp$outcome[missing_y]^2), mean((imp$outcome * imp$risk)[missing_risk & !missing_y]),
      lme4::fixef(fit), sigma(fit)^2, cov[1L, 1L], cov[1L, 2L], cov[2L, 2L])
}
draws <- 120L
seeds <- c(76219L, 9623L, 8429L, 47387L)
chains <- lapply(seeds, function(seed) {
    set.seed(seed)
    invisible(capture.output(result <- jomo::jomo.lmer(formula, data, level = level, nburn = 5000L,
                                                       nbetween = 85L, nimp = draws, output = 0L)))
    names(result)[names(result) == "clus"] <- "site"
    complete <- result[result$Imputation > 0L, ]
    parts <- split(complete[names(data)], complete$Imputation)
    stopifnot(length(parts) == draws)
    vapply(parts, statistics, numeric(23L))
})
moments <- do.call(cbind, chains)
chain_means <- vapply(chains, rowMeans, numeric(nrow(moments)))
batches <- vapply(split(seq_len(ncol(moments)), rep(seq_len(ncol(moments) / 30L), each = 30L)),
                  function(i) rowMeans(moments[, i]), numeric(nrow(moments)))
mcse <- pmax(apply(batches, 1L, sd) / sqrt(ncol(batches)), apply(chain_means, 1L, sd) / sqrt(ncol(chain_means)))
cat(jsonlite::toJSON(list(R = as.character(getRversion()), jomo = as.character(packageVersion("jomo")),
    lme4 = as.character(packageVersion("lme4")), data = as.list(data), visit = visit,
    formula = paste(deparse(formula), collapse = " "), substantive_random_prior = variance,
    substantive_residual_prior = sigma(fixed)^2, draws = ncol(moments), seeds = seeds,
    chain_means = t(chain_means), expected = rowMeans(moments), mcse = mcse),
    auto_unbox = TRUE, digits = 17, na = "null", null = "null", pretty = TRUE), "\n", sep = "")
