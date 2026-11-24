# Reversible clock-forward model, actual flexsurv and separate block ODE.
args <- commandArgs(trailingOnly = TRUE)
if (length(args) != 1L) stop("usage: Rscript oracle.R cases.json")
suppressPackageStartupMessages(library(flexsurv))
cases <- jsonlite::read_json(args[[1L]], simplifyVector = FALSE)
version <- packageVersion("flexsurv")
num <- function(value) as.numeric(unlist(value))
matrix_list <- function(value) if (is.matrix(value)) list(value) else value

make_fit <- function(edge, transition) {
    ancillary_keys <- as.character(sort(as.integer(names(edge$ancillary_coefficients))))
    location <- paste0("x", transition, "_", seq_along(edge$coefficients), recycle0 = TRUE)
    auxiliary <- setNames(lapply(ancillary_keys, function(key) {
        paste0("z", transition, "_", key, "_", seq_along(edge$ancillary_coefficients[[key]]))
    }), ancillary_keys)
    profile <- as.list(setNames(c(num(edge$design), num(edge$ancillary[ancillary_keys])),
                               c(location, unlist(auxiliary))))
    i <- seq_len(40L)
    data <- data.frame(time = .1 + i / 8, event = i %% 4 != 0)
    for (name in names(profile)) data[[name]] <- sin(i * .31 + nchar(name))
    formula <- if (length(location)) {
        reformulate(location, response = "Surv(time, event)")
    } else Surv(time, event) ~ 1
    ancillary <- setNames(lapply(auxiliary, reformulate), paste0("gamma", ancillary_keys, recycle0 = TRUE))
    knots <- num(edge$knots)
    initial <- c(num(edge$gamma), num(edge$coefficients), num(edge$ancillary_coefficients[ancillary_keys]))
    fit <- flexsurvspline(
        formula, data = data, anc = ancillary, scale = edge$scale, timescale = edge$timescale,
        bknots = knots[c(1L, length(knots))], knots = knots[-c(1L, length(knots))],
        inits = initial, fixedpars = seq_along(initial)
    )
    stopifnot(identical(unname(fit$res.t[, "est"]), initial))
    list(fit = fit, profile = profile)
}

hazard_function <- function(edge) {
    gamma <- num(edge$gamma)
    gamma[1L] <- gamma[1L] + sum(num(edge$coefficients) * num(edge$design))
    for (key in names(edge$ancillary_coefficients)) {
        index <- as.integer(key) + 1L
        gamma[index] <- gamma[index] + sum(num(edge$ancillary_coefficients[[key]]) * num(edge$ancillary[[key]]))
    }
    function(time) hsurvspline(time, gamma, knots = num(edge$knots),
                               scale = edge$scale, timescale = edge$timescale)
}

independent <- function(edges, count, start, times) {
    size <- count^2
    positions <- cbind(
        vapply(edges, `[[`, integer(1), "from"),
        vapply(edges, `[[`, integer(1), "to")
    ) + 1L
    hazards <- lapply(edges, hazard_function)
    # Changing t = u^4 removes the integrable singularity in the first transition.
    from_zero <- start == 0
    derivative <- function(u, state, ignored) {
        if (from_zero && u == 0) return(list(numeric(2 * size)))
        time <- if (from_zero) u^4 else u
        jacobian <- if (from_zero) 4 * u^3 else 1
        p <- matrix(state[seq_len(size)], count)
        generator <- matrix(0, count, count)
        generator[positions] <- vapply(hazards, function(h) h(time), numeric(1))
        diag(generator) <- -rowSums(generator)
        list(jacobian * c(p %*% generator, p))
    }
    knots <- sort(unique(unlist(lapply(edges, function(edge) {
        values <- num(edge$knots)
        if (edge$timescale == "log") exp(values) else values
    }))))
    physical <- sort(unique(c(start, times, knots[knots > start & knots < max(times)])))
    grid <- if (from_zero) physical^(1 / 4) else physical
    initial <- c(diag(count), rep(0, size))
    solved <- deSolve::ode(initial, grid, derivative, parms = NULL, method = "ode45",
                           rtol = 1e-12, atol = 1e-13, maxsteps = 20000L)
    take <- match(times, physical)
    list(
        transition_probabilities = lapply(take, function(i) matrix(solved[i, 1L + seq_len(size)], count)),
        time_in_state = lapply(take, function(i) matrix(solved[i, 1L + size + seq_len(size)], count))
    )
}

public <- function(model, profile, count, start, times) {
    horizon <- times[times > start]
    controls <- list(newdata = profile, atol = 2e-11, rtol = 2e-11)
    newer <- "t0" %in% names(formals(flexsurv::pmatrix.fs))
    options <- c(list(x = model, t = horizon), controls)
    origin <- if (start == 0) diag(count) else do.call(flexsurv::pmatrix.fs,
        c(list(x = model, t = start), controls))
    if (newer) {
        probabilities <- matrix_list(do.call(flexsurv::pmatrix.fs, c(options, list(t0 = start))))
        raw_stay <- matrix_list(do.call(flexsurv::totlos.fs, c(options, list(t0 = start))))
    } else if (start == 0) {
        probabilities <- matrix_list(do.call(flexsurv::pmatrix.fs, options))
        raw_stay <- matrix_list(do.call(flexsurv::totlos.fs, options))
    } else {
        origin_options <- c(list(x = model, t = c(start, horizon)), controls)
        original <- matrix_list(do.call(flexsurv::pmatrix.fs, origin_options))
        stays <- matrix_list(do.call(flexsurv::totlos.fs, origin_options))
        probabilities <- lapply(original[-1L], function(p) solve(origin, p))
        raw_stay <- lapply(stays[-1L], function(b) b - stays[[1L]])
    }
    corrected <- lapply(raw_stay, function(b) solve(origin, b))
    origin_gap <- 0
    if (newer && start > 0) {
        origin_p <- matrix_list(do.call(flexsurv::pmatrix.fs, options))
        transformed <- lapply(origin_p, function(p) solve(origin, p))
        origin_gap <- max(abs(unlist(transformed) - unlist(probabilities)))
    }
    result_p <- lapply(times, function(t) if (t == start) diag(count) else probabilities[[match(t, horizon)]])
    result_b <- lapply(times, function(t) if (t == start) matrix(0, count, count) else corrected[[match(t, horizon)]])
    list(public_probabilities = result_p, public_time_in_state = result_b,
         public_origin_probability_gap = origin_gap,
         raw_time_in_state_gap = max(abs(unlist(corrected) - unlist(raw_stay))))
}

verify <- function(case) {
    states <- unlist(case$states)
    count <- length(states)
    edges <- case$transitions
    transit <- matrix(NA_integer_, count, count, dimnames = list(states, states))
    from <- vapply(edges, `[[`, integer(1), "from") + 1L
    to <- vapply(edges, `[[`, integer(1), "to") + 1L
    transit[cbind(from, to)] <- seq_along(edges)
    models <- Map(make_fit, edges, seq_along(edges))
    fits <- lapply(models, `[[`, "fit")
    newdata <- as.data.frame(do.call(c, lapply(models, `[[`, "profile")))
    model <- do.call(flexsurv::fmsm, c(fits, list(trans = transit)))
    output_edges <- lapply(edges, function(edge) {
        width <- length(edge$gamma) + length(edge$coefficients) + length(unlist(edge$ancillary_coefficients))
        edge$covariance <- diag(case$covariance_diagonal, width)
        if (!length(edge$ancillary)) {
            edge$ancillary <- as.list(setNames(character(), character()))
            edge$ancillary_coefficients <- edge$ancillary
        }
        edge
    })
    landmarks <- lapply(case$landmarks, function(landmark) {
        start <- landmark$entry
        times <- num(landmark$times)
        target <- independent(edges, count, start, times)
        reference <- public(model, newdata, count, start, times)
        for (i in seq_along(times)) {
            p <- target$transition_probabilities[[i]]
            b <- target$time_in_state[[i]]
            stopifnot(max(abs(rowSums(p) - 1)) < 1e-11,
                      max(abs(rowSums(b) - (times[i] - start))) < 1e-11,
                      max(abs(p - reference$public_probabilities[[i]])) < 2e-8,
                      max(abs(b - reference$public_time_in_state[[i]])) < 2e-8)
        }
        stopifnot(reference$public_origin_probability_gap < 2e-8)
        c(list(entry = start, times = I(times)), target, reference)
    })
    list(id = case$id, states = I(states), transitions = output_edges, landmarks = landmarks)
}

cat(jsonlite::toJSON(list(flexsurv_version = as.character(version), cases = lapply(cases, verify)),
                     auto_unbox = TRUE, digits = 16, pretty = TRUE, null = "null"), "\n", sep = "")
