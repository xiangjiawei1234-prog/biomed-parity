# Independent adaptive integration and public JM::jointModel comparisons.
args <- commandArgs(trailingOnly = TRUE)
cases <- jsonlite::fromJSON(args[[1]], simplifyVector = FALSE)
suppressPackageStartupMessages(library(JM))

marker <- function(time, b, fixed) {
    local_slope <- fixed[[2L]] + if (length(b) == 2L) b[2L] else 0
    fixed[[1L]] + b[1L] + local_slope * time
}

cumulative <- function(time, log_relative_hazard, breaks, rates) {
    left <- c(0, breaks)
    right <- c(breaks, Inf)
    sum(vapply(which(left < time & rates > 0), function(k) {
        rates[k] * integrate(function(t) exp(log_relative_hazard(t)), left[k],
                             min(time, right[k]), rel.tol = 1e-10)$value
    }, numeric(1)))
}

subject_marginal <- function(case) {
    p <- case$parameters
    breaks <- unlist(case$breakpoints)
    rates <- unlist(p$baseline_rates)
    covariance <- do.call(rbind, lapply(p$random_effect_covariance, unlist))
    dimension <- ncol(covariance)
    root <- t(chol(covariance))
    size <- length(case$exit_time)
    design <- function(rows, coefficients) {
        if (is.null(rows)) return(numeric(size))
        drop(do.call(rbind, lapply(rows, unlist)) %*% unlist(coefficients))
    }
    intercept <- p$longitudinal_intercept + design(case$longitudinal_design, p$longitudinal_coefficients)
    offset <- design(case$survival_design, p$survival_coefficients)
    integrate_std <- function(f) {
        outer <- function(z) vapply(z, function(value) {
            if (dimension == 1L) return(dnorm(value) * f(drop(root %*% value)))
            dnorm(value) * integrate(function(u) vapply(u, function(other) {
                dnorm(other) * f(drop(root %*% c(value, other)))
            }, numeric(1)), -10, 10, rel.tol = 4e-9, abs.tol = 1e-12)$value
        }, numeric(1))
        integrate(outer, -10, 10, rel.tol = 4e-9, abs.tol = 1e-12)$value
    }
    individual <- longitudinal <- numeric(size)
    for (i in seq_len(size)) {
        fixed <- c(intercept[i], p$longitudinal_slope)
        time <- unlist(case$times[[i]])
        observed <- unlist(case$measurements[[i]])
        exit <- case$exit_time[[i]]
        entry <- case$entry[[i]]
        event <- case$event[[i]]
        log_relative <- function(t, b) offset[i] + p$association * marker(t, b, fixed)
        marker_density <- function(b) {
            if (!length(observed)) return(1)
            prod(dnorm(observed, marker(time, b, fixed), p$residual_sd))
        }
        numerator <- function(b) {
            density <- exp(-cumulative(exit, function(t) log_relative(t, b), breaks, rates))
            if (event) density <- density * rates[findInterval(exit, breaks) + 1L] * exp(log_relative(exit, b))
            marker_density(b) * density
        }
        denominator <- function(b) exp(-cumulative(entry, function(t) log_relative(t, b), breaks, rates))
        individual[i] <- log(integrate_std(numerator)) - log(integrate_std(denominator))
        longitudinal[i] <- log(integrate_std(marker_density))
    }
    list(individual = individual, longitudinal = longitudinal, log_likelihood = sum(individual))
}

jm_fit <- function(case) {
    set.seed(case$seed)
    n <- case$subjects
    random_slope <- case$random_slope
    breaks <- unlist(case$breakpoints)
    rates <- c(0.16, 0.34, 0.24)[seq_len(length(breaks) + 1L)]
    x <- rbinom(n, 1, 0.5)
    z <- rnorm(n)
    first <- rnorm(n)
    b0 <- 0.63 * first
    b1 <- if (random_slope) 0.22 * (0.28 * first + sqrt(1 - 0.28^2) * rnorm(n)) else numeric(n)
    censor <- runif(n, 2.3, 5.5)
    target <- rexp(n)
    time <- censor
    event <- integer(n)
    times <- measurements <- vector("list", n)
    for (i in seq_len(n)) {
        fixed <- c(0.9 + 0.38 * x[i], 0.12)
        b <- c(b0[i], b1[i])
        d <- function(t) 0.76 * marker(t, b, fixed) - 0.40 * z[i]
        cum <- function(t) cumulative(t, d, breaks, rates)
        if (cum(censor[i]) > target[i]) {
            time[i] <- uniroot(function(t) cum(t) - target[i], c(0, censor[i]), tol = 1e-12)$root
            event[i] <- 1L
        }
        times[[i]] <- c(0, seq(0.3, 5.3, by = 0.42)[seq(0.3, 5.3, by = 0.42) < time[i]])
        measurements[[i]] <- marker(times[[i]], b, fixed) + rnorm(length(times[[i]]), sd = 0.32)
    }
    visits <- data.frame(id = rep(seq_len(n), lengths(times)), time = unlist(times),
                         marker = unlist(measurements), x = rep(x, lengths(times)))
    subjects <- data.frame(id = seq_len(n), time = time, event = event, z = z)
    mixed <- nlme::lme(marker ~ time + x, data = visits,
                       random = if (random_slope) ~ time | id else ~ 1 | id)
    survival <- survival::coxph(survival::Surv(time, event) ~ z, data = subjects, x = TRUE)
    # JM adds 1e-6 to user-supplied knots before constructing exposure.
    jm_knots <- breaks - 1e-6
    joint <- JM::jointModel(mixed, survival, timeVar = "time", method = "piecewise-PH-GH",
                            parameterization = "value",
                            control = list(knots = jm_knots, GHk = if (random_slope) 23L else 35L,
                                           typeGH = "adaptive", iter.EM = 1L, iter.qN = 250L,
                                           optimizer = "nlminb", parscale = 1))
    b <- joint$coefficients
    raw_covariance <- vcov(joint)
    parameters <- c(b$betas, log(b$sigma), b$gammas, b$alpha, log(b$xi),
                    if (random_slope) JM:::chol.transf(b$D) else log(b$D[1, 1]))
    natural_parameters <- function(v) {
        end <- 6L + length(b$xi)
        latent <- v[seq.int(end + 1L, length(v))]
        covariance <- if (random_slope) JM:::chol.transf(latent) else matrix(exp(latent))
        c(v[1:3], v[5:6], exp(v[4L]), covariance[lower.tri(covariance, diag = TRUE)],
          exp(v[seq.int(7L, end)]))
    }
    transform <- numDeriv::jacobian(natural_parameters, parameters)
    expected <- list(
        longitudinal_intercept = unname(b$betas[[1L]]),
        longitudinal_slope = unname(b$betas[[2L]]),
        longitudinal_coefficients = I(unname(b$betas[3L])),
        residual_sd = unname(b$sigma),
        random_effect_covariance = b$D,
        baseline_rates = unname(b$xi),
        association = unname(b$alpha),
        survival_coefficients = I(unname(b$gammas)),
        log_likelihood = as.numeric(logLik(joint)),
        converged = joint$convergence == 0,
        covariance = transform %*% raw_covariance %*% t(transform)
    )
    list(times = lapply(times, I), measurements = lapply(measurements, I), exit_time = time,
         event = event, longitudinal_design = x, survival_design = z, expected = expected)
}

delayed_fit <- function(case, source) {
    breaks <- unlist(case$breakpoints)
    entry <- ifelse((seq_along(source$exit_time) - 1L) %% 4L == 0L, 0.35, 0.95)
    keep <- source$exit_time > entry
    data <- lapply(source[names(source) != "expected"], function(x) x[keep])
    data$entry <- entry[keep]
    times <- data$times
    measurements <- data$measurements
    n <- length(times)
    sizes <- lengths(times)
    nodes <- statmod::gauss.quad.prob(61L, "normal")
    node <- nodes$nodes
    log_weight <- log(nodes$weights)
    log_sum <- function(x) {
        shift <- max(x)
        shift + log(sum(exp(x - shift)))
    }
    event_period <- findInterval(data$exit_time, breaks) + 1L
    left <- c(0, breaks)
    right <- c(breaks, Inf)
    exposures <- function(time) {
        stop <- outer(time, right, pmin)
        start <- outer(time, left, pmin)
        list(start = start, duration = stop - start)
    }
    exit_data <- exposures(data$exit_time)
    entry_data <- exposures(data$entry)
    negative_log_lik <- function(param) {
        sd <- exp(param[6L])
        variance <- exp(param[7L])
        rates <- exp(param[8:10])
        marker_mean <- param[1L] + param[3L] * data$longitudinal_design
        offset <- param[4L] * data$survival_design
        alpha <- param[5L]
        hazard_slope <- alpha * param[2L]
        scaled_exposure <- function(scenario) {
            weights <- scenario$duration
            if (hazard_slope != 0) weights <- expm1(hazard_slope * weights) / hazard_slope
            drop((exp(hazard_slope * scenario$start) * weights) %*% rates)
        }
        h_exit <- scaled_exposure(exit_data)
        h_entry <- scaled_exposure(entry_data)
        post_variance <- 1 / (1 / variance + sizes / sd^2)
        prior_random <- sqrt(variance) * node
        contributions <- vapply(seq_len(n), function(i) {
            residual <- measurements[[i]] - marker_mean[i] - param[2L] * times[[i]]
            posterior_mean <- post_variance[i] / sd^2 * sum(residual)
            posterior_random <- posterior_mean + sqrt(post_variance[i]) * node
            marginal_marker <- -0.5 * (
                sizes[i] * log(2 * pi * sd^2) + log(variance / post_variance[i]) +
                sum(residual^2) / sd^2 - posterior_mean^2 / post_variance[i]
            )
            centered <- offset[i] + alpha * marker_mean[i]
            posterior_effect <- alpha * posterior_random + centered
            log_failure <- if (data$event[i]) log(rates[event_period[i]]) +
                posterior_effect + hazard_slope * data$exit_time[i] else 0
            numerator <- log_sum(log_weight + log_failure - h_exit[i] * exp(posterior_effect))
            denominator <- log_sum(log_weight - h_entry[i] * exp(alpha * prior_random + centered))
            marginal_marker + numerator - denominator
        }, numeric(1))
        -sum(contributions)
    }
    b <- source$expected
    start <- c(b$longitudinal_intercept, b$longitudinal_slope, b$longitudinal_coefficients,
               b$survival_coefficients, b$association, log(b$residual_sd),
               log(b$random_effect_covariance[1L, 1L]), log(c(2, b$baseline_rates)))
    fit <- optim(start, negative_log_lik, method = "BFGS",
                 control = list(reltol = 1e-13, maxit = 500L, ndeps = rep(1e-5, 10L)))
    v <- fit$par
    natural <- c(v[1:5], exp(v[6:10]))
    jacobian <- diag(c(rep(1, 5), exp(v[6:10])))
    information <- numDeriv::hessian(negative_log_lik, v)
    data$expected <- list(
        longitudinal_intercept = natural[1L],
        longitudinal_slope = natural[2L],
        longitudinal_coefficients = I(natural[3L]),
        survival_coefficients = I(natural[4L]),
        association = natural[5L],
        residual_sd = natural[6L],
        random_effect_covariance = matrix(natural[7L]),
        baseline_rates = natural[8:10],
        log_likelihood = -fit$value,
        converged = fit$convergence == 0,
        covariance = jacobian %*% solve(information) %*% jacobian
    )
    data
}

set_names <- function(values, fun) {
    setNames(lapply(values, fun), vapply(values, function(x) x$id, character(1)))
}
fit_cases <- Filter(function(x) is.null(x$source), cases$fit)
delayed_cases <- Filter(function(x) !is.null(x$source), cases$fit)
fitted <- set_names(fit_cases, jm_fit)
fitted <- c(fitted, set_names(delayed_cases, function(case) delayed_fit(case, fitted[[case$source]])))
result <- list(r = as.character(getRversion()), JM = as.character(packageVersion("JM")),
               likelihood = set_names(cases$likelihood, subject_marginal),
               fit = fitted)
cat(jsonlite::toJSON(result, auto_unbox = TRUE, digits = NA, pretty = TRUE), "\n", sep = "")
