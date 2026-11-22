# Public flexsurvspline fits and independent relative-survival log likelihood.
args <- commandArgs(trailingOnly = TRUE)
if (length(args) != 1L) stop("Usage: Rscript oracle.R cases.json")
suppressPackageStartupMessages(library(flexsurv))
cases <- jsonlite::read_json(args[1], simplifyVector = FALSE)
version <- packageVersion("flexsurv")

values <- function(x) {
    vapply(x, function(y) {
        if (is.null(y)) return(Inf)
        if (identical(y, "neg-inf")) return(-Inf)
        as.numeric(y)
    }, numeric(1))
}

distribution <- function(case, time, log = FALSE) {
    options <- list(q = time, knots = values(case$knots), scale = case$scale,
                    timescale = case$timescale, lower.tail = FALSE, log.p = log)
    function(gamma) do.call(psurvspline, c(options, list(gamma = gamma)))
}

individual_likelihood <- function(case, gamma) {
    left <- pmax(0, values(case$left))
    right <- values(case$right)
    entry <- if (is.null(case$entry)) rep(0, length(left)) else values(case$entry)
    background <- values(case$background)
    exact <- left == right
    left <- pmax(left, entry)
    vapply(seq_along(left), function(i) {
        row <- gamma[i, ]
        low <- distribution(case, left[i])(row)
        if (exact[i]) {
            excess_hazard <- hsurvspline(left[i], gamma = row, knots = values(case$knots),
                                         scale = case$scale, timescale = case$timescale)
            numerator <- low * (excess_hazard + background[i])
        } else if (is.infinite(right[i])) {
            numerator <- low
        } else {
            high <- distribution(case, right[i])(row)
            numerator <- low - high * (1 - background[i])
        }
        log(numerator) - distribution(case, entry[i], log = TRUE)(row)
    }, numeric(1))
}

parameter_rows <- function(case, estimate) {
    n <- length(case$left)
    k <- length(case$knots)
    gamma <- matrix(estimate[1:k], n, k, byrow = TRUE)
    if (!is.null(case$design)) gamma[, 1] <- gamma[, 1] + values(case$design) * estimate[k + 1L]
    if (!is.null(case$ancillary)) gamma[, 2] <- gamma[, 2] + values(case$ancillary) * estimate[k + 2L]
    gamma
}

prediction <- function(case, profile, estimate) {
    k <- length(case$knots)
    gamma <- estimate[1:k]
    if (!is.null(case$design)) gamma[1] <- gamma[1] + profile$design * estimate[k + 1L]
    if (!is.null(case$ancillary)) gamma[2] <- gamma[2] + profile$ancillary * estimate[k + 2L]
    time <- values(profile$time)
    before <- time < profile$entry
    base <- list(gamma = gamma, knots = values(case$knots), scale = case$scale, timescale = case$timescale)
    survival <- distribution(case, time)(gamma)
    initial <- distribution(case, profile$entry)(gamma)
    survival <- ifelse(before, 1, survival / initial)
    density <- ifelse(before, 0, do.call(dsurvspline, c(list(x = time), base)) / initial)
    hazard <- ifelse(before, 0, do.call(hsurvspline, c(list(x = time), base)))
    list(survival = survival, cdf = 1 - survival, hazard = hazard, density = density,
         cumulative_hazard = -log(survival))
}

fit_reference <- function(case) {
    left <- pmax(0, values(case$left))
    right <- values(case$right)
    data <- data.frame(left = left, right = right,
                       x = values(case$design), bh = values(case$background),
                       weight = values(case$weights))
    if (case$response == "counting") {
        data$entry <- values(case$entry)
        data$event <- as.integer(left == right)
        formula <- Surv(entry, left, event) ~ x
    } else {
        formula <- Surv(left, right, type = "interval2") ~ x
    }
    knots <- values(case$knots)
    initial <- values(case$initial)
    arguments <- list(formula = formula, data = data, bhazard = data$bh, weights = data$weight,
                      knots = knots[-c(1L, length(knots))], bknots = knots[c(1L, length(knots))],
                      scale = case$scale, timescale = case$timescale, inits = initial,
                      # The interval-censored likelihood uses a numerical gradient and
                      # Hessian. This step balances optimizer bias and Hessian roundoff.
                      control = list(reltol = 1e-14, maxit = 5000, ndeps = rep(1e-5, length(initial))))
    if (!is.null(case$ancillary)) {
        arguments$data$z <- values(case$ancillary)
        arguments$anc <- list(gamma1 = ~z)
    }
    fit <- do.call(flexsurvspline, arguments)
    estimate <- unname(fit$res[, "est"])
    loglik <- function(theta) sum(values(case$weights) * individual_likelihood(case, parameter_rows(case, theta)))
    covariance_independent <- solve(-numDeriv::hessian(loglik, estimate))
    list(names = rownames(fit$res), estimate = estimate, log_likelihood = as.numeric(logLik(fit)),
         vcov = unname(vcov(fit)), vcov_independent = covariance_independent,
         log_likelihood_independent = loglik(estimate),
         predictions = lapply(case$predict, function(spec) prediction(case, spec, estimate)))
}

result <- list()
for (case in cases) {
    if (case$kind == "fit" && (case$response != "counting" || version >= "2.4.0")) {
        result[[case$id]] <- fit_reference(case)
    } else {
        gamma <- if (case$kind == "fit") parameter_rows(case, values(case$initial)) else
            do.call(rbind, lapply(case$gamma, values))
        individual <- individual_likelihood(case, gamma)
        result[[case$id]] <- list(individual = individual,
                                  log_likelihood = sum(values(case$weights) * individual))
    }
}
cat(jsonlite::toJSON(list(R = as.character(getRversion()), flexsurv = as.character(version),
                          results = result), auto_unbox = TRUE, digits = 17, pretty = TRUE), "\n", sep = "")
