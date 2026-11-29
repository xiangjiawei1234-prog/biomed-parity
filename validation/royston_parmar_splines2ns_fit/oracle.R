args <- commandArgs(trailingOnly = TRUE)
stopifnot(length(args) == 1L)
if (packageVersion("flexsurv") < "2.4.0") quit(status = 77L)
suppressPackageStartupMessages(library(flexsurv))
specs <- jsonlite::read_json(args[[1]], simplifyVector = FALSE)

baseline <- function(knots, coefficients) {
    ns <- splines2::naturalSpline(knots, knots = knots[-c(1, length(knots))],
        Boundary.knots = range(knots), intercept = FALSE)
    rp <- getFromNamespace("basis_original", "flexsurv")(knots, knots)
    as.numeric(solve(cbind(1, ns), rp %*% coefficients))
}

log_likelihood <- function(coef, knots, scale, left, right, entry, design, ancillary, weights) {
    n_baseline <- length(knots)
    gamma <- matrix(coef[seq_len(n_baseline)], nrow(design), n_baseline, byrow = TRUE)
    gamma[, 1] <- gamma[, 1] + design %*% coef[n_baseline + seq_len(ncol(design))]
    offset <- n_baseline + ncol(design)
    for (index in names(ancillary)) {
        block <- ancillary[[index]]
        column <- as.integer(index) + 1L
        gamma[, column] <- gamma[, column] + block %*% coef[offset + seq_len(ncol(block))]
        offset <- offset + ncol(block)
    }
    spline <- "splines2ns"
    probability <- -Hsurvspline(left, gamma, knots = knots, scale = scale, spline = spline)
    exact <- left == right
    interval <- is.finite(right) & !exact
    probability[exact] <- dsurvspline(left[exact], gamma[exact, , drop = FALSE], knots = knots,
        scale = scale, spline = spline, log = TRUE)
    if (any(interval)) {
        log_overlap <- -Hsurvspline(right[interval], gamma[interval, , drop = FALSE], knots = knots,
            scale = scale, spline = spline) - probability[interval]
        probability[interval] <- probability[interval] + log(-expm1(log_overlap))
    }
    entry_adjustment <- Hsurvspline(entry, gamma, knots = knots, scale = scale, spline = spline)
    sum(weights * (probability + entry_adjustment))
}

run_case <- function(spec) {
    set.seed(spec$seed)
    n <- spec$n
    i <- seq_len(n)
    d <- data.frame(x = runif(n, -.95, .95), z = (i %% 3 == 0) * 1, w = runif(n, -.9, .9))
    knots <- unlist(spec$knots)
    initial <- baseline(knots, unlist(spec$rp_gamma))
    gamma <- matrix(initial, nrow = n, ncol = length(knots), byrow = TRUE)
    gamma[, 1] <- gamma[, 1] + .32 * d$x - .26 * d$z
    initial <- c(initial, .32, -.26)
    anc <- NULL
    if (isTRUE(spec$ancillary)) {
        gamma[, 2] <- gamma[, 2] + .22 * d$x - .13 * d$w
        gamma[, 3] <- gamma[, 3] + .16 * d$x
        initial <- c(initial, .22, -.13, .16)
        anc <- list(gamma1 = ~ x + w, gamma2 = ~ x)
    }
    d$entry <- if (spec$kind == "counting") .12 + .13 * (i %% 6) else rep(0, n)
    truncated <- psurvspline(d$entry, gamma, knots = knots, scale = spec$scale, spline = "splines2ns")
    p <- truncated + (1 - truncated) * runif(n, .003, .997)
    event <- qsurvspline(p, gamma, knots = knots, scale = spec$scale, spline = "splines2ns")
    if (spec$kind == "interval") {
        spacing <- .45 + .17 * (i %% 3)
        censor <- spacing * (3 + i %% 8)
        exact <- i %% 3 == 0
        d$left <- ifelse(event > censor, censor, ifelse(exact, event, floor(event / spacing) * spacing))
        right <- ifelse(event > censor, Inf, ifelse(exact, event, ceiling(event / spacing) * spacing))
        d$limit_left <- ifelse(d$left == 0, NA_real_, d$left)
        d$limit_right <- ifelse(is.infinite(right), NA_real_, right)
        formula <- Surv(limit_left, limit_right, type = "interval2") ~ x + z
    } else {
        censor <- d$entry + runif(n, .45, 6.8)
        d$status <- event <= censor
        d$left <- pmin(censor, event)
        right <- ifelse(d$status, d$left, Inf)
        formula <- if (spec$kind == "counting") Surv(entry, left, status) ~ x + z else Surv(left, status) ~ x + z
    }
    d$weight <- .6 + .15 * (i %% 7)
    parameters <- list(formula = formula, data = d, knots = knots[-c(1, length(knots))],
        bknots = range(knots), scale = spec$scale, spline = "splines2ns", inits = initial,
        control = list(reltol = 1e-14, maxit = 3000, ndeps = rep(1e-4, length(initial))))
    if (!is.null(anc)) parameters$anc <- anc
    if (isTRUE(spec$weighted)) parameters$weights <- quote(weight)
    invalid_trials <- 0L
    fit <- withCallingHandlers(do.call(flexsurvspline, parameters), warning = function(warning) {
        if (identical(conditionMessage(warning), "NaNs produced") &&
            identical(conditionCall(warning), quote(log(pmax - pmin)))) {
            invalid_trials <<- invalid_trials + 1L
            invokeRestart("muffleWarning")
        }
    })
    stopifnot(fit$opt$convergence == 0L, is.finite(as.numeric(logLik(fit))))
    covariance <- vcov(fit)
    stopifnot(all(is.finite(covariance)), all(eigen(covariance, symmetric = TRUE, only.values = TRUE)$values > 0))
    time <- c(.2, .64, 1.5, 3.1, 4.8, 8.3)
    profiles <- data.frame(x = c(-.46, .58), z = c(0, 1))
    if (!is.null(anc)) profiles$w <- c(.66, -.42)
    predicted <- lapply(c(survival = "survival", hazard = "hazard", cumulative_hazard = "cumhaz"), function(kind) {
        results <- summary(fit, newdata = profiles, t = time, type = kind, ci = FALSE)
        t(vapply(results, function(x) x$est, numeric(length(time))))
    })
    ancillary_rows <- function(data) {
        if (!is.null(anc)) list("1" = as.matrix(data[c("x", "w")]), "2" = as.matrix(data["x"]))
    }
    prediction <- c(list(times = time, design = as.matrix(profiles[c("x", "z")]),
                         ancillary = ancillary_rows(profiles)), predicted)
    design <- as.matrix(d[c("x", "z")])
    ancillary <- ancillary_rows(d)
    weights <- if (isTRUE(spec$weighted)) d$weight
    audit <- function(coef) log_likelihood(coef, knots, spec$scale, d$left, right, d$entry, design, ancillary,
        if (is.null(weights)) 1 else weights)
    fitted <- unname(fit$res[, "est"])
    fitted_log_likelihood <- as.numeric(logLik(fit))
    independent_log_likelihood <- audit(fitted)
    stopifnot(abs(independent_log_likelihood - fitted_log_likelihood) < 2e-9)
    # Use Richardson extrapolation on the interval-safe likelihood above,
    # independently of the optimizer's finite-difference Hessian. Work on
    # standardized coefficient increments to resolve curvature around zero.
    scale <- pmax(1, abs(fitted))
    origin <- numeric(length(fitted))
    centered <- function(delta) audit(fitted + scale * delta)
    step <- list(eps = 0.02)
    information <- -numDeriv::hessian(centered, origin, method.args = step) / tcrossprod(scale)
    independent_covariance <- chol2inv(chol(information))
    independent_score <- numDeriv::grad(centered, origin, method.args = step) / scale
    stopifnot(all(is.finite(independent_covariance)), all(is.finite(independent_score)))
    list(id = spec$id, left = d$left, right = right, entry = if (spec$kind == "counting") d$entry,
         weights = weights, design = design, ancillary = ancillary,
         knots = knots, scale = spec$scale, timescale = "log", initial = initial,
         expected = list(parameter_names = rownames(fit$res), parameters = fitted,
                         # All flexsurv spline and covariate transforms are identity.
                         covariance = unname(covariance), log_likelihood = fitted_log_likelihood,
                         independent_covariance = unname(independent_covariance),
                         independent_log_likelihood = independent_log_likelihood,
                         independent_score = unname(independent_score),
                         initial_log_likelihood = audit(initial), convergence = fit$opt$convergence,
                         invalid_interval_trials = invalid_trials), prediction = prediction)
}

cat(jsonlite::toJSON(list(flexsurv_version = as.character(packageVersion("flexsurv")),
                         splines2_version = as.character(packageVersion("splines2")),
                         cases = lapply(specs, run_case)),
                     digits = NA, auto_unbox = TRUE, pretty = TRUE, na = "string", null = "null"), "\n", sep = "")
