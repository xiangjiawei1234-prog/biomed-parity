args <- commandArgs(trailingOnly = TRUE)
stopifnot(length(args) == 1L)
suppressPackageStartupMessages(library(flexsurv))
cases <- jsonlite::read_json(args[[1]])$cases
nonlinear <- Filter(function(case) is.null(case$public), cases)[[1L]]

time_matrices <- function(a) lapply(seq_len(dim(a)[1L]), function(t) a[t, , ])
bound_matrices <- function(a) lapply(seq_len(dim(a)[1L]), function(t) {
    lapply(seq_len(dim(a)[2L]), function(s) a[t, s, , ])
})

serialise <- function(result) lapply(result, time_matrices)

profile_gamma <- function(edge, coefficients) {
    baseline <- length(edge$gamma)
    adjusted <- coefficients[seq_len(baseline)]
    if (!is.null(edge$design)) {
        offset <- baseline + length(edge$design)
        adjusted[1L] <- adjusted[1L] + sum(edge$design * coefficients[seq.int(baseline + 1L, offset)])
        for (key in names(edge$ancillary_profile)) {
            profile <- edge$ancillary_profile[[key]]
            positions <- offset + seq_along(profile)
            adjusted[as.integer(key) + 1L] <- adjusted[as.integer(key) + 1L] + sum(profile * coefficients[positions])
            offset <- max(positions)
        }
    }
    adjusted
}

follow_paths <- function(edges, coefficients, times, ages, uniforms) {
    edges_gamma <- Map(profile_gamma, edges, coefficients)
    starts <- seq_along(ages)
    paths <- seq_len(dim(uniforms)[1L])
    horizon <- max(times)
    dims <- c(length(times), length(ages), length(ages))
    probability <- state_time <- probability_mc <- time_mc <- array(0, dims)
    from <- vapply(edges, function(edge) edge$source + 1L, 1L)
    for (start in starts) {
        occ <- dwell <- array(0, c(length(paths), length(times), length(ages)))
        for (path in paths) {
            age <- ages[start]
            state <- start
            arrival <- 0
            for (step in seq_len(dim(uniforms)[2L])) {
                outgoing <- which(from == state)
                waits <- vapply(outgoing, function(index) {
                    edge <- edges[[index]]
                    gamma <- edges_gamma[[index]]
                    log_s <- -Hsurvspline(age, gamma, knots = edge$knots, scale = edge$scale) +
                        log1p(-uniforms[path, step, index])
                    qsurvspline(log_s, gamma, knots = edge$knots, scale = edge$scale,
                        lower.tail = FALSE, log.p = TRUE) - age
                }, numeric(1))
                departure <- if (length(waits)) arrival + min(waits) else Inf
                occ[path, times >= arrival & times < departure, state] <- 1
                dwell[path, , state] <- dwell[path, , state] + pmax(0, pmin(times, departure) - arrival)
                if (departure > horizon) break
                stopifnot(step < dim(uniforms)[2L])
                state <- edges[[outgoing[which.min(waits)]]]$destination + 1L
                arrival <- departure
                age <- 0
            }
        }
        probability[, start, ] <- apply(occ, c(2L, 3L), mean)
        state_time[, start, ] <- apply(dwell, c(2L, 3L), mean)
        probability_mc[, start, ] <- apply(occ, c(2L, 3L), sd) / sqrt(length(paths))
        time_mc[, start, ] <- apply(dwell, c(2L, 3L), sd) / sqrt(length(paths))
    }
    list(occupancy = probability, time_in_state = state_time,
         probability_monte_carlo_error = probability_mc, time_monte_carlo_error = time_mc)
}

correlated_replay <- function(source) {
    edges <- lapply(source$edges, function(edge) lapply(edge, unlist))
    edges[[1L]]$coefficients <- 0.35
    edges[[1L]]$ancillary_coefficients <- list("1" = c(-0.19, 0.08), "2" = 0.025)
    edges[[1L]]$design <- 0.44
    edges[[1L]]$ancillary_profile <- list("1" = c(0.3, -0.6), "2" = 0.14)
    base <- lapply(edges, function(edge) c(edge$gamma, edge$coefficients, unlist(edge$ancillary_coefficients)))
    latent <- c(-.49, -.21, 0, .31, .57)
    paired <- Map(function(b, sign) {
        matrix(rep(b, each = length(latent)), nrow = length(latent)) +
            outer(latent, c(sign, -0.16, rep(0.016, length(b) - 2L)))
    }, base, c(1, -0.8, .9, -1.1))
    paired[[1L]][3L, 2L] <- -0.35
    valid <- c(TRUE, TRUE, FALSE, TRUE, TRUE)
    times <- unlist(source$times)[c(1L, 2L, 4L, 5L)]
    ages <- unlist(source$replay$initial_durations)
    u <- source$replay$uniforms
    uniforms <- array(0, c(length(u), length(u[[1L]]), length(u[[1L]][[1L]])))
    for (i in seq_along(u)) uniforms[i, , ] <- do.call(rbind, lapply(u[[i]], unlist))
    point <- follow_paths(edges, base, times, ages, uniforms)
    draws <- lapply(seq_along(valid), function(b) {
        if (valid[b]) follow_paths(edges, lapply(paired, function(matrix) matrix[b, ]), times, ages, uniforms)
        else lapply(point, function(x) x * NA_real_)
    })
    confidence_level <- .68
    tail <- (1 - confidence_level) / 2
    summaries <- lapply(c("occupancy", "time_in_state"), function(measure) {
        values <- simplify2array(lapply(draws[valid], `[[`, measure))
        bounds <- apply(values, c(1L, 2L, 3L), quantile, probs = c(tail, 1 - tail))
        list(standard_error = time_matrices(apply(values, c(1L, 2L, 3L), sd)),
             intervals = bound_matrices(aperm(bounds, c(2L, 3L, 4L, 1L))))
    })
    names(summaries) <- c("occupancy", "time_in_state")
    list(states = unlist(source$states), times = times, edges = edges, initial_durations = ages,
         coefficient_draws = paired, confidence_level = confidence_level, valid_draws = valid,
         point = serialise(point), draws = lapply(draws, serialise), summaries = summaries)
}

public_intervals <- function() {
    # These fitted exponential laws are also linear RP log-hazard splines.
    count <- 56L
    rates <- c(.6, .23, .43, .27)
    fits <- lapply(rates, function(rate) {
        t <- qexp((seq_len(count) - .5) / count, rate)
        flexsurvreg(Surv(t, rep(TRUE, length(t))) ~ 1, dist = "exp")
    })
    trans <- matrix(c(NA, 1L, 2L, 3L, NA, 4L, NA, NA, NA), 3L, byrow = TRUE)
    n_paths <- 6000L
    n_resamples <- 24L
    confidence_level <- .8
    time <- 2.4
    normboot <- getFromNamespace("normboot.flexsurvreg", "flexsurv")
    replay <- function(fn, seed, bounds) {
        set.seed(seed)
        public <- fn(fits, TRUE)
        set.seed(seed)
        point <- fn(fits, FALSE)
        samples <- lapply(fits, function(fit) normboot(fit, B = n_resamples, raw = TRUE, transform = TRUE))
        simulated <- sapply(seq_len(n_resamples), function(b) {
            adjusted <- Map(function(fit, coefficients) {
                fit$res.t[, "est"] <- coefficients[b, ]
                fit
            }, fits, samples)
            as.numeric(fn(adjusted, FALSE))
        })
        tail <- (1 - confidence_level) / 2
        reference <- t(apply(simulated, 1L, quantile, probs = c(tail, 1 - tail)))
        stopifnot(isTRUE(all.equal(bounds(public), reference, tolerance = 1e-14, check.attributes = FALSE)))
        list(coefficients = lapply(samples, function(x) as.numeric(x[, 1L])), bounds = reference, point = point)
    }
    occupancy <- replay(function(models, ci) pmatrix.simfs(models, trans, t = time, M = n_paths,
        B = n_resamples, ci = ci, cl = confidence_level), 9871L,
        function(result) cbind(as.numeric(attr(result, "lower")), as.numeric(attr(result, "upper"))))
    state_time <- replay(function(models, ci) totlos.simfs(models, trans, t = time, start = 1L, M = n_paths,
        B = n_resamples, ci = ci, cl = confidence_level), 7819L,
        function(result) result[, c("L", "U")])
    edges <- lapply(seq_along(fits), function(i) {
        pos <- which(trans == i, arr.ind = TRUE)
        list(source = pos[1L, 1L] - 1L, destination = pos[1L, 2L] - 1L,
             gamma = c(unname(fits[[i]]$res.t[1L, "est"]), 1))
    })
    occupancy$bounds <- bound_matrices(aperm(array(occupancy$bounds, c(3L, 3L, 1L, 2L)), c(3L, 1L, 2L, 4L)))
    list(time = time, n_paths = n_paths, confidence_level = confidence_level,
         edges = edges, occupancy = occupancy, time_in_state = state_time)
}

RNGkind("Mersenne-Twister", "Inversion", "Rejection")
result <- list(flexsurv_version = as.character(packageVersion("flexsurv")),
               replay = correlated_replay(nonlinear), public = public_intervals())
cat(jsonlite::toJSON(result, digits = NA, auto_unbox = TRUE, pretty = TRUE, na = "null"), "\n", sep = "")
