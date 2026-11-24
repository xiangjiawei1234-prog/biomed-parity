args <- commandArgs(trailingOnly = TRUE)
stopifnot(length(args) == 1L)
specs <- jsonlite::fromJSON(args[1], simplifyVector = FALSE)
suppressPackageStartupMessages(library(rms))
`%||%` <- function(x, default) if (is.null(x)) default else x

compare <- function(spec) {
    set.seed(spec$seed)
    n <- 400L
    d <- data.frame(x = rnorm(n), z = rnorm(n), mild = rnorm(n),
                    noise = rnorm(n), site = factor(sample(letters[1:3], n, TRUE)))
    signal <- with(d, .65 * z + .13 * x^2 + .059 * mild + .09 * (site == "c"))
    d$y <- switch(spec$fit, ols = signal + rnorm(n),
                  lrm = rbinom(n, 1, plogis(signal)), cph = rexp(n, exp(signal)))
    terms <- ~ z + rcs(x, 4) + site + mild + noise
    fit <- switch(spec$fit,
                  ols = ols(update(terms, y ~ .), d, x = TRUE, y = TRUE),
                  lrm = lrm(update(terms, y ~ .), d, x = TRUE, y = TRUE),
                  cph = {
                      d$censor <- rexp(n, .7)
                      cph(update(terms, Surv(pmin(y, censor), y <= censor) ~ .), d)
                  })
    groups <- setNames(lapply(unname(fit$assign), function(x) x - 1L), fit$Design$name)
    force <- unlist(groups[unlist(spec$force)], use.names = FALSE)
    if (length(force)) force <- force + 1L - num.intercepts(fit)
    ans <- fastbw(fit, rule = spec$rule, type = spec$type, force = force,
                  sls = spec$sls %||% .05, k.aic = spec$k_aic %||% 2, aics = spec$aics %||% 0)
    count <- length(ans$factors.deleted)
    path <- ans$Coefficients[seq_len(count), , drop = FALSE]
    coefficient <- as.numeric(ans$coefficients)
    if (!length(ans$parms.kept)) coefficient <- numeric(0)
    refits <- NULL
    if (spec$fit == "ols" && count) {
        x <- cbind(1, fit$x)
        sst <- sum((fit$y - mean(fit$y))^2)
        kept <- seq_len(ncol(path))
        refits <- lapply(seq_len(count), function(i) {
            kept <<- setdiff(kept, groups[[rownames(ans$result)[i]]] + 1L)
            reduced <- lm.fit(x[, kept, drop = FALSE], fit$y)
            beta <- numeric(ncol(path))
            beta[kept] <- reduced$coefficients
            list(coefficients = beta, r_squared = 1 - sum(reduced$residuals^2) / sst)
        })
    }
    list(id = spec$id, coefficients = unname(coef(fit)),
         covariance = unname(vcov(fit, regcoef.only = TRUE, intercepts = "all")), terms = groups,
         full_r_squared = if (spec$fit == "ols") unname(fit$stats["R2"]) else NULL,
         residual_df = if (spec$fit == "ols") n - length(coef(fit)) else NULL, refits = refits,
         expected = list(steps = if (count) unname(ans$result) else list(),
                         deleted_terms = as.character(rownames(ans$result)),
                         kept_terms = as.character(ans$names.kept),
                         kept_indices = as.integer(ans$parms.kept) - 1L,
                         deleted_indices = as.integer(ans$parms.deleted) - 1L,
                         coefficients = coefficient, covariance = unname(ans$var),
                         path = if (count) unname(path) else list()))
}

cat(jsonlite::toJSON(list(rms_version = as.character(packageVersion("rms")),
                         cases = lapply(specs, compare)), auto_unbox = TRUE,
                     digits = NA, na = "null", null = "null", pretty = TRUE))
