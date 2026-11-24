# Synthetic cause-specific regression and independent conditional risk integrals.
args <- commandArgs(trailingOnly = TRUE)
if (length(args) != 1L) stop("usage: Rscript oracle.R cases.json")
suppressPackageStartupMessages(library(flexsurv))
cases <- jsonlite::read_json(args[[1L]], simplifyVector = FALSE)
num <- function(x) as.numeric(unlist(x))
words <- function(x) as.character(unlist(x))

make_data <- function(case) {
    set.seed(case$seed)
    n <- case$size
    i <- seq_len(n)
    x <- 0.65 * sin(i * .23) + (i %% 9 - 4) / 6
    z <- as.numeric(i %% 7 < 3)
    shape <- 1.4 + .1 * z
    first <- rexp(n)^(1 / shape) * exp((1.7 - .35 * x) / shape)
    second <- exp((qlogis(runif(n)) + 1.6 + .25 * x - .28 * z) / 1.2)
    latent <- cbind(first, second)
    if (length(case$causes) == 3L)
        latent <- cbind(latent, exp((qnorm(runif(n)) + 1.1) / 1.45))
    followup <- 1 + 7 * runif(n)
    time <- pmin(followup, apply(latent, 1L, min))
    status <- max.col(-cbind(followup, latent), ties.method = "first") - 1L
    data.frame(time, status, x, z)
}

model <- function(cause, index, data, fixed) {
    columns <- words(cause$location)
    data$event <- data$status == index
    formula <- if (length(columns))
        reformulate(columns, response = "Surv(time, event)") else Surv(time, event) ~ 1
    knots <- num(cause$knots)
    auxiliaries <- lapply(cause$ancillary, function(values) reformulate(words(values)))
    names(auxiliaries) <- if (length(auxiliaries)) paste0("gamma", names(cause$ancillary)) else NULL
    settings <- list(
        formula = formula, data = data, scale = cause$scale, timescale = "log",
        knots = knots[-c(1L, length(knots))], bknots = knots[c(1L, length(knots))],
        inits = num(cause$initial), anc = auxiliaries,
        control = list(reltol = 1e-14, maxit = 2000, ndeps = rep(1e-5, length(cause$initial)))
    )
    if (fixed) settings$fixedpars <- seq_along(cause$initial)
    do.call(flexsurvspline, settings)
}

get_parameters <- function(fit, cause) {
    coefficients <- unname(fit$res[, "est"])
    k <- length(cause$knots)
    n <- length(cause$location)
    ancillary <- list()
    position <- k + n
    for (name in names(cause$ancillary)) {
        count <- length(cause$ancillary[[name]])
        ancillary[[name]] <- I(coefficients[position + seq_len(count)])
        position <- position + count
    }
    list(gamma = I(coefficients[seq_len(k)]),
         coefficients = I(coefficients[k + seq_len(n)]), ancillary = ancillary,
         knots = I(num(cause$knots)), scale = cause$scale, timescale = "log",
         log_likelihood = as.numeric(logLik(fit)), covariance = unname(vcov(fit)), n_observations = fit$N)
}

conditional_reference <- function(models, causes, profile, start, times, population, index) {
    gamma <- lapply(seq_along(models), function(j) {
        m <- models[[j]]
        specification <- causes[[j]]
        result <- num(m$gamma)
        if (length(specification$location)) {
            result[1L] <- result[1L] + sum(num(profile[words(specification$location)]) * num(m$coefficients))
        }
        for (name in names(m$ancillary)) {
            at <- as.integer(name) + 1L
            result[at] <- result[at] +
                sum(num(profile[words(specification$ancillary[[name]])]) * num(m$ancillary[[name]]))
        }
        result
    })
    survival_modes <- lapply(seq_along(models), function(j) {
        m <- models[[j]]
        function(t) flexsurv::psurvspline(t, gamma = gamma[[j]], knots = m$knots,
                                        scale = m$scale, lower.tail = FALSE, log.p = TRUE)
    })
    hazard_modes <- lapply(seq_along(models), function(j) {
        m <- models[[j]]
        function(t) flexsurv::hsurvspline(t, gamma = gamma[[j]], knots = m$knots, scale = m$scale)
    })
    split_points <- sort(unique(exp(unlist(lapply(models, function(m) m$knots)))))
    if (!is.null(population)) {
        cuts <- num(population$cutpoints)
        rates <- num(population$hazards[[index]])
        cumulative <- function(t) {
            vapply(t, function(u) {
                sum(rates * pmax(0, pmin(u, c(cuts, Inf)) - c(0, cuts)))
            }, numeric(1))
        }
        survival_modes[[length(survival_modes) + 1L]] <- function(t) -cumulative(t)
        hazard_modes[[length(hazard_modes) + 1L]] <- function(t) rates[1L + findInterval(t, cuts)]
        split_points <- sort(unique(c(split_points, cuts)))
    }
    log_survival <- function(t) Reduce("+", lapply(survival_modes, function(f) f(t)))
    log_at_landmark <- log_survival(start)
    survival <- function(t) exp(log_survival(t) - log_at_landmark)

    quadrature <- function(f, end) {
        if (end == start) return(0)
        points <- c(start, split_points[split_points > start & split_points < end], end)
        sum(vapply(seq_len(length(points) - 1L), function(j) {
            integrate(f, points[j], points[j+1L], subdivisions = 500L,
                      rel.tol = 1e-10, abs.tol = 1e-12)$value
        }, numeric(1)))
    }
    state_count <- length(hazard_modes) + 1L
    occupancy <- t(vapply(times, function(t) {
        c(survival(t), vapply(hazard_modes, function(h) {
            quadrature(function(u) survival(u) * h(u), t)
        }, numeric(1)))
    }, numeric(state_count)))
    time_in_state <- t(vapply(times, function(t) {
        c(quadrature(survival, t), vapply(hazard_modes, function(h) {
            quadrature(function(u) (t-u) * survival(u) * h(u), t)
        }, numeric(1)))
    }, numeric(state_count)))
    stopifnot(max(abs(rowSums(occupancy) - 1)) < 2e-10)
    stopifnot(max(abs(rowSums(time_in_state) - (times - start))) < 2e-10)
    list(occupancy = occupancy, time_in_state = time_in_state)
}

matrix_list <- function(x) if (is.matrix(x)) list(x) else x
public_reference <- function(ms, profile, start, times, nstates) {
    nonzero <- times > start
    horizons <- times[nonzero]
    occupancy <- time_in_state <- raw_time <- matrix(0, nrow = length(times), ncol = nstates)
    occupancy[, 1] <- 1
    if (!length(horizons)) {
        return(list(occupancy = occupancy, time_in_state = time_in_state, raw_time_in_state = raw_time))
    }
    controls <- list(newdata = as.data.frame(profile), atol = 1e-10, rtol = 1e-10)
    settings <- c(list(x = ms, t = horizons), controls)
    if (start > 0) settings$t0 <- start
    transition <- matrix_list(do.call(flexsurv::pmatrix.fs, settings))
    stays <- matrix_list(do.call(flexsurv::totlos.fs, settings))
    occupancy[nonzero, ] <- t(vapply(transition, function(m) m[1, ], numeric(nstates)))
    raw_time[nonzero, ] <- t(vapply(stays, function(m) m[1, ], numeric(nstates)))
    time_in_state <- raw_time
    if (start > 0) {
        initial <- do.call(flexsurv::pmatrix.fs, c(list(x = ms, t = start), controls))[1, ]
        # totlos.fs starts at zero even when limiting occupancy to [start,t].
        # Remove prior absorbing mass and condition on the event-free state.
        carried <- initial
        carried[1] <- 0
        time_in_state <- (raw_time - outer(times - start, carried)) / initial[1L]
    }
    list(occupancy = occupancy, time_in_state = time_in_state, raw_time_in_state = raw_time)
}

cohort_mean <- function(results, weights, field) {
    Reduce("+", Map(function(item, weight) weight * item[[field]], results, weights / sum(weights)))
}

closed_constant <- function(models, causes, profile, start, times) {
    rates <- vapply(seq_along(models), function(j) {
        exp(models[[j]]$gamma[1L] + sum(num(profile[words(causes[[j]]$location)]) * num(models[[j]]$coefficients)))
    }, numeric(1))
    duration <- times - start
    all_rates <- sum(rates)
    survival <- exp(-all_rates * duration)
    event_free_time <- -expm1(-all_rates * duration) / all_rates
    list(occupancy = cbind(survival, outer(1 - survival, rates / all_rates)),
         time_in_state = cbind(event_free_time, outer(duration - event_free_time, rates / all_rates)))
}

bootstrap_constant <- function(case, models, weights, start, times) {
    draws <- case$bootstrap$draws
    alpha <- (1 - case$bootstrap$confidence_level) / 2
    components <- lapply(seq_along(draws[[1L]]), function(i) {
        sampled <- Map(function(m, draw) {
            draw <- num(draw[[i]])
            m$gamma <- draw[seq_along(m$gamma)]
            m$coefficients <- draw[length(m$gamma) + seq_along(m$coefficients)]
            m
        }, models, draws)
        predictions <- lapply(case$profiles, function(p) {
            closed_constant(sampled, case$causes, p, start, times)
        })
        list(occupancy = cohort_mean(predictions, weights, "occupancy"),
             time_in_state = cohort_mean(predictions, weights, "time_in_state"))
    })
    summarize <- function(field) {
        curves <- lapply(components, function(d) d[[field]])
        values <- simplify2array(curves)
        list(draws = curves, standard_error = apply(values, 1:2, sd),
             lower = apply(values, 1:2, quantile, probs = alpha),
             upper = apply(values, 1:2, quantile, probs = 1 - alpha))
    }
    list(occupancy = summarize("occupancy"), time_in_state = summarize("time_in_state"))
}

verify_case <- function(case) {
    data <- make_data(case)
    fixed <- isTRUE(case$fixed_parameters)
    fits <- lapply(seq_along(case$causes), function(j) model(case$causes[[j]], j, data, fixed))
    estim <- Map(get_parameters, fits, case$causes)
    cause_names <- vapply(case$causes, function(x) x$name, character(1))
    names(estim) <- cause_names
    states <- c("event_free", cause_names)
    if (!is.null(case$population)) states <- c(states, case$population$cause)
    nstates <- length(states)
    ms <- NULL
    if (is.null(case$population)) {
        trans <- matrix(NA_integer_, nstates, nstates, dimnames = list(states, states))
        trans[1, -1] <- seq_along(fits)
        ms <- do.call(flexsurv::fmsm, c(fits, list(trans = trans)))
    }
    weights <- num(case$weights)
    newer <- all(vapply(list(flexsurv::pmatrix.fs, flexsurv::totlos.fs),
                        function(f) "t0" %in% names(formals(f)), logical(1)))
    landmarks <- lapply(case$landmarks, function(s) {
        option <- list(entry = s$entry, times = I(num(s$times)))
        reference <- lapply(seq_along(case$profiles), function(j) {
            conditional_reference(estim, case$causes, case$profiles[[j]], s$entry, num(s$times),
                                  case$population, j)
        })
        option$individual <- reference
        option$occupancy <- cohort_mean(reference, weights, "occupancy")
        option$time_in_state <- cohort_mean(reference, weights, "time_in_state")
        if (fixed && is.null(case$population)) {
            identities <- lapply(case$profiles, function(profile) {
                closed_constant(estim, case$causes, profile, s$entry, num(s$times))
            })
            for (j in seq_along(reference)) {
                stopifnot(max(abs(reference[[j]]$occupancy - identities[[j]]$occupancy)) < 3e-11)
                stopifnot(max(abs(reference[[j]]$time_in_state - identities[[j]]$time_in_state)) < 3e-11)
            }
        }
        if (!is.null(case$bootstrap)) {
            option$bootstrap <- bootstrap_constant(case, estim, weights, s$entry, num(s$times))
        }
        if (!is.null(ms) && (s$entry == 0 || newer)) {
            public <- lapply(case$profiles, function(p) public_reference(ms, p, s$entry, num(s$times), nstates))
            option$public <- list(
                individual = public,
                occupancy = cohort_mean(public, weights, "occupancy"),
                time_in_state = cohort_mean(public, weights, "time_in_state"),
                raw_time_in_state = cohort_mean(public, weights, "raw_time_in_state")
            )
        }
        option
    })
    training <- list(time = I(data$time), status = I(data$status), x = I(data$x), z = I(data$z))
    list(id = case$id, states = I(states), models = estim, training = training, landmarks = landmarks)
}

output <- list(R = as.character(getRversion()), flexsurv = as.character(packageVersion("flexsurv")),
               cases = lapply(cases, verify_case))
cat(jsonlite::toJSON(output, auto_unbox = TRUE, digits = 17, pretty = TRUE,
                     na = "string", null = "null"), "\n", sep = "")
