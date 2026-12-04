set.seed(71493L)
groups <- 29L
sizes <- rep(12:15, length.out = groups)
site <- rep(seq_len(groups), sizes)
visit <- sequence(sizes)
n <- length(site)
covariate_effect <- matrix(rnorm(groups * 3L), ncol = 3L) %*%
    rbind(c(.46, .13, -.13), c(0, .32, .12), c(0, 0, .3))
adjustment <- covariate_effect[site, 2L] + rnorm(n)
exposure <- .28 * adjustment + covariate_effect[site, 1L] + rnorm(n, sd = .81)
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

draws <- 240L
set.seed(7581L)
invisible(capture.output(imputed <- jomo::jomo.lmer(formula, data, nburn = 2900L, nbetween = 45L, nimp = draws, output = 0L)))
names(imputed)[names(imputed) == "clus"] <- "site"
parts <- split(imputed[imputed$Imputation > 0L, names(data)], imputed$Imputation[imputed$Imputation > 0L])
stopifnot(length(parts) == draws)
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
      covariance[1L, 1L], covariance[1L, 2L], covariance[2L, 2L])
}
moments <- vapply(parts, statistics, numeric(18L))
batches <- vapply(split(seq_len(draws), rep(1:12, each = draws / 12L)),
                  function(indices) rowMeans(moments[, indices]), numeric(nrow(moments)))
cat(jsonlite::toJSON(list(R = as.character(getRversion()), jomo = as.character(packageVersion("jomo")),
    lme4 = as.character(packageVersion("lme4")), data = as.list(data), labels = levels(arm), visit = visit,
    formula = paste(deparse(formula), collapse = " "), substantive_random_prior = substantive_prior,
    substantive_residual_prior = sigma(complete_case_fit)^2, draws = draws, expected = rowMeans(moments),
    mcse = apply(batches, 1L, sd) / sqrt(ncol(batches))),
    auto_unbox = TRUE, digits = 17, na = "null", null = "null", pretty = TRUE), "\n", sep = "")
