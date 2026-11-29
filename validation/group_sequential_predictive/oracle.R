args <- commandArgs(trailingOnly = TRUE)
if (length(args) != 1L) stop("expected one fixture path")
cases <- jsonlite::read_json(args[[1L]])
suppressPackageStartupMessages(library(gsDesign))

evaluate <- function(spec) {
    timing <- unlist(spec$information)
    design <- gsDesign(k = length(timing), test.type = spec$test_type, timing = timing,
        alpha = 0.025, beta = 0.16, sfu = sfHSD, sfupar = -4,
        sfl = sfHSD, sflpar = -2, r = 80, tol = 1e-8)
    lower <- if (is.null(design$lower$bound)) rep(-Inf, length(timing)) else design$lower$bound
    i <- spec$look + 1L
    theta <- unlist(spec$effects) / sqrt(tail(design$n.I, 1))
    weights <- if (is.null(spec$prior_weights)) rep(1, length(theta)) else unlist(spec$prior_weights)
    posterior <- dnorm(spec$z, sqrt(design$n.I[i]) * theta) * weights
    posterior <- posterior / sum(posterior)
    if (isFALSE(spec$respect_lower)) design$test.type <- 1L
    probabilities <- gsCP(design, theta = theta, i = i, zi = spec$z, r = 80)
    upper <- as.numeric(gsPP(design, theta = theta, wgts = weights, i = i, zi = spec$z, r = 80, total = FALSE))
    lower_prob <- as.numeric(probabilities$lower$prob %*% posterior)
    list(id = spec$id, information = I(design$timing), lower = I(lower), upper = I(design$upper$bound),
        predictive_upper = I(upper), predictive_lower = I(lower_prob),
        continuing = I(1 - cumsum(upper + lower_prob)), posterior_weights = I(posterior),
        upper_total = gsPP(design, theta = theta, wgts = weights, i = i, zi = spec$z, r = 80))
}

versions <- list(R = as.character(getRversion()), gsDesign = as.character(packageVersion("gsDesign")))
tail_case <- function() {
    design <- gsDesign(k = 2L, timing = c(0.01, 1), test.type = 1L)
    design$upper$bound <- c(80, 6.5)
    effects <- c(-1, 0, 1)
    theta <- effects / sqrt(tail(design$n.I, 1))
    weights <- c(1, 0.5, 2)
    raw <- gsPP(design, i = 1L, zi = 65, theta = theta, wgts = weights, r = 80)
    log_weights <- dnorm(65, sqrt(0.01) * effects, log = TRUE) + log(weights)
    posterior <- exp(log_weights - max(log_weights))
    posterior <- posterior / sum(posterior)
    upper <- sum(posterior * pnorm((6.5 - 65 * sqrt(0.01) - 0.99 * effects) / sqrt(0.99), lower.tail = FALSE))
    list(gsPP = raw, stable_upper = upper, posterior_weights = I(posterior))
}
cat(jsonlite::toJSON(list(versions = versions, results = lapply(cases, evaluate), tail_case = tail_case()),
    auto_unbox = TRUE, digits = NA, na = "string", pretty = TRUE), "\n", sep = "")
