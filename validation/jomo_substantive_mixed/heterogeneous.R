set.seed(42919L)
groups <- 32L
sizes <- rep(13:16, length.out = groups)
site <- rep(seq_len(groups), sizes)
visit <- sequence(sizes)
n <- length(site)
covariate_effect <- matrix(rnorm(groups * 3L), ncol = 3L) %*%
    rbind(c(.46, .13, -.13), c(0, .32, .12), c(0, 0, .3))
adjustment <- covariate_effect[site, 2L] + rnorm(n)
high <- site %% 2L == 0L
exposure <- .28 * adjustment + covariate_effect[site, 1L] + rnorm(n, sd = ifelse(high, 1.36, .47))
arm <- factor(.36 * exposure + covariate_effect[site, 3L] + rnorm(n) > 0,
              levels = c(FALSE, TRUE), labels = c("control", "active"))
treated <- as.integer(arm == "active")
random_effect <- matrix(rnorm(groups * 2L), ncol = 2L) %*% rbind(c(.8, .32), c(0, .49))
outcome <- .55 + .46 * exposure + .52 * exposure^2 + .4 * treated + .55 * exposure * treated + .28 * adjustment +
    random_effect[site, 1L] + exposure * random_effect[site, 2L] + rnorm(n, sd = .58)
missing_y <- runif(n) < plogis(-2.6 + .21 * adjustment)
observed_y <- ifelse(missing_y, 0, pmin(outcome, 5))
missing_x <- runif(n) < plogis(-1.35 + .24 * observed_y - .15 * adjustment)
missing_arm <- runif(n) < plogis(-1.42 + .23 * observed_y + .25 * adjustment)
data <- data.frame(outcome = outcome, exposure = exposure, arm = arm, adjustment = adjustment, site = site)
data[missing_x, "exposure"] <- NA
data[missing_arm, "arm"] <- NA
data[missing_y, "outcome"] <- NA
formula <- outcome ~ exposure * arm + I(exposure^2) + adjustment + (1 + exposure | site)
complete_case_fit <- lme4::lmer(formula, data = data, na.action = na.omit)
substantive_prior <- as.matrix(lme4::VarCorr(complete_case_fit)$site)
if (kappa(substantive_prior) > 1e8) substantive_prior <- diag(ncol(substantive_prior))

if ("--check-alias" %in% commandArgs(trailingOnly = TRUE)) {
    sample_method <- function(method) {
        set.seed(9839L)
        invisible(capture.output(result <- jomo::jomo.lmer(formula, data, nburn = 100L, nbetween = 35L,
                                                           nimp = 3L, meth = method, output = 0L)))
        result
    }
    stopifnot(identical(sample_method("fixed"), sample_method("random")))
    cat("Identical fixed and random draws\n")
    quit(save = "no")
}

statistics <- function(completed) {
    stopifnot(!anyNA(completed), identical(levels(completed$arm), levels(data$arm)))
    for (column in names(data)) {
        known <- !is.na(data[[column]])
        stopifnot(all(as.character(completed[[column]][known]) == as.character(data[[column]][known])))
    }
    marker <- completed$exposure
    treatment <- completed$arm == "active"
    y <- completed$outcome
    fit <- lme4::lmer(formula, data = completed, control = lme4::lmerControl(check.conv.singular = "ignore"))
    covariance <- as.matrix(lme4::VarCorr(fit)$site)
    residual <- y - (.55 + .46 * marker + .52 * marker^2 + .4 * treatment + .55 * marker * treatment +
                     .28 * completed$adjustment)
    first <- which(visit == 1L)
    second <- which(visit == 2L)
    c(mean(marker[missing_x]), mean(marker[missing_x]^2),
      mean((marker * y)[missing_x & !missing_y]), mean(treatment[missing_arm]),
      mean((treatment * marker)[missing_arm]), mean(y[missing_y]), mean(y[missing_y]^2),
      mean(residual[first] * residual[second]), lme4::fixef(fit), sigma(fit)^2,
      covariance[1L, 1L], covariance[1L, 2L], covariance[2L, 2L],
      mean(marker[missing_x & high]^2), mean(marker[missing_x & !high]^2),
      mean((marker * y)[missing_x & high & !missing_y]), mean((marker * y)[missing_x & !high & !missing_y]))
}
draws <- 120L
seeds <- c(7581L, 11981L, 18613L, 24919L)
chains <- lapply(seeds, function(seed) {
    set.seed(seed)
    invisible(capture.output(imputed <- jomo::jomo.lmer(formula, data, nburn = 5500L, nbetween = 85L,
                                                      nimp = draws, meth = "random", output = 0L)))
    names(imputed)[names(imputed) == "clus"] <- "site"
    parts <- split(imputed[imputed$Imputation > 0L, names(data)], imputed$Imputation[imputed$Imputation > 0L])
    stopifnot(length(parts) == draws)
    vapply(parts, statistics, numeric(22L))
})
moments <- do.call(cbind, chains)
batch_ids <- rep(seq_len(ncol(moments) / 40L), each = 40L)
batches <- vapply(split(seq_len(ncol(moments)), batch_ids), function(indices) rowMeans(moments[, indices]),
                  numeric(nrow(moments)))
chain_means <- vapply(chains, rowMeans, numeric(nrow(moments)))
batch_mcse <- apply(batches, 1L, sd) / sqrt(ncol(batches))
chain_mcse <- apply(chain_means, 1L, sd) / sqrt(ncol(chain_means))
cat(jsonlite::toJSON(list(R = as.character(getRversion()), jomo = as.character(packageVersion("jomo")),
    lme4 = as.character(packageVersion("lme4")), data = as.list(data), labels = levels(arm), visit = visit,
    formula = paste(deparse(formula), collapse = " "), substantive_random_prior = substantive_prior,
    substantive_residual_prior = sigma(complete_case_fit)^2, draws = ncol(moments), seeds = seeds,
    chain_means = unname(split(t(chain_means), row(t(chain_means)))), expected = rowMeans(moments),
    batch_mcse = batch_mcse, chain_mcse = chain_mcse, mcse = pmax(batch_mcse, chain_mcse)),
    auto_unbox = TRUE, digits = 17, na = "null", null = "null", pretty = TRUE), "\n", sep = "")
