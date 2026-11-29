args <- commandArgs(trailingOnly = TRUE)
stopifnot(length(args) == 1L)
suppressPackageStartupMessages(library(flexsurv))
cases <- jsonlite::read_json(args[[1]])

fit_edge <- function(edge) {
    # Fit independent synthetic duration data for each directed transition.
    n <- 90L
    p <- (seq_len(n) - 0.5) / n
    parameters <- unlist(edge$parameters)
    latent <- switch(edge$dist, exp = qexp(p, parameters[1]),
        weibull = qweibull(p, parameters[1], parameters[2]),
        lnorm = qlnorm(p, parameters[1], parameters[2]),
        llogis = qllogis(p, parameters[1], parameters[2]))
    cens <- 2.3 + (seq_len(n) %% 17L) / 4
    data <- data.frame(time = pmin(latent, cens), status = latent <= cens)
    fit <- flexsurvreg(Surv(time, status) ~ 1, data = data, dist = edge$dist)
    stopifnot(is.null(fit$opt$convergence) || fit$opt$convergence == 0)
    fit
}

spline_edge <- function(edge, fit) {
    c(list(source = edge$source, destination = edge$destination, timescale = "log"),
        if (is.null(fit)) {
            list(gamma = unlist(edge$gamma), knots = unlist(edge$knots), scale = edge$scale)
        } else {
            params <- fit$res[, "est"]
            gamma <- switch(edge$dist, exp = c(log(params[[1]]), 1),
                weibull = c(-params[["shape"]] * log(params[["scale"]]), params[["shape"]]),
                llogis = c(-params[["shape"]] * log(params[["scale"]]), params[["shape"]]),
                lnorm = c(-params[["meanlog"]] / params[["sdlog"]], 1 / params[["sdlog"]]))
            list(gamma = gamma, knots = c(-4, 4),
                 scale = switch(edge$dist, llogis = "odds", lnorm = "normal", "hazard"))
        })
}

time_first <- function(values) lapply(seq_len(dim(values)[3L]), function(i) values[, , i])

replay_paths <- function(edges, times, durations, uniforms) {
    n_states <- length(durations)
    n <- dim(uniforms)[1L]
    steps <- dim(uniforms)[2L]
    horizon <- max(times)
    occupancy <- stay <- array(0, c(n_states, n_states, length(times)))
    origin <- vapply(edges, function(edge) edge$source + 1L, integer(1))
    maximum_jumps <- 0L
    for (start in seq_len(n_states)) for (draw in seq_len(n)) {
        arrivals <- 0
        visited <- start
        clock <- 0
        state <- start
        age <- durations[start]
        for (step in seq_len(steps)) {
            possible <- which(origin == state)
            if (!length(possible)) break
            residual <- vapply(possible, function(i) {
                edge <- edges[[i]]
                options <- list(gamma = edge$gamma, knots = edge$knots, scale = edge$scale)
                cumulative <- do.call(Hsurvspline, c(list(age), options))
                log_survival <- -cumulative + log1p(-uniforms[draw, step, i])
                age_at_exit <- do.call(qsurvspline, c(list(log_survival), options, list(lower.tail = FALSE, log.p = TRUE)))
                age_at_exit - age
            }, numeric(1))
            winner <- which.min(residual)
            clock <- clock + residual[winner]
            if (clock > horizon) break
            state <- edges[[possible[winner]]]$destination + 1L
            arrivals <- c(arrivals, clock)
            visited <- c(visited, state)
            age <- 0
        }
        stops <- c(arrivals[-1L], horizon)
        maximum_jumps <- max(maximum_jumps, length(arrivals) - 1L)
        stopifnot(length(arrivals) <= steps || !any(origin == state))
        occupancy[cbind(start, visited[findInterval(times, arrivals)], seq_along(times))] <-
            occupancy[cbind(start, visited[findInterval(times, arrivals)], seq_along(times))] + 1
        for (segment in seq_along(visited)) {
            state <- visited[segment]
            stay[start, state, ] <- stay[start, state, ] + pmax(0, pmin(stops[segment], times) - arrivals[segment])
        }
    }
    list(initial_durations = durations, uniforms = lapply(seq_len(n), function(i) uniforms[i, , ]),
         occupancy = time_first(occupancy / n), time_in_state = time_first(stay / n), max_jumps = maximum_jumps)
}

analytic_exponential <- function(edges, times, n_states) {
    generator <- matrix(0, n_states, n_states)
    for (edge in edges) generator[edge$source + 1L, edge$destination + 1L] <- exp(edge$gamma[1L])
    diag(generator) <- -rowSums(generator)
    eig <- eigen(generator)
    inverses <- solve(eig$vectors)
    calc <- function(diagonal) Re(eig$vectors %*% (diagonal * inverses))
    occupancy <- lapply(times, function(time) calc(exp(eig$values * time)))
    stay <- lapply(times, function(time) {
        nonzero <- abs(eig$values) > 1e-10
        integral <- rep(time, n_states)
        integral[nonzero] <- expm1(eig$values[nonzero] * time) / eig$values[nonzero]
        calc(integral)
    })
    list(occupancy = occupancy, time_in_state = stay)
}

run_case <- function(spec) {
    edge_specs <- spec$edges
    times <- unlist(spec$times)
    states <- unlist(spec$states)
    n_states <- length(states)
    fits <- if (is.null(spec$n_paths)) vector("list", length(edge_specs)) else lapply(edge_specs, fit_edge)
    edges <- Map(spline_edge, edge_specs, fits)
    set.seed(spec$seed)
    uniforms <- array(runif(12L * 10L * length(edges), .03, .97), c(12L, 10L, length(edges)))
    replay <- replay_paths(edges, times, unlist(spec$initial_durations), uniforms)
    public <- analytic <- NULL
    if (!is.null(spec$n_paths)) {
        trans <- matrix(NA_integer_, n_states, n_states, dimnames = list(states, states))
        for (i in seq_along(edges)) trans[edges[[i]]$source + 1L, edges[[i]]$destination + 1L] <- i
        set.seed(spec$seed + 1L)
        occupancy <- pmatrix.simfs(fits, trans, t = times, M = spec$n_paths)
        set.seed(spec$seed + 2L)
        stay <- lapply(times, function(time) {
            t(vapply(seq_len(n_states), function(start) {
                as.numeric(totlos.simfs(fits, trans, t = time, start = start, M = spec$n_paths))
            }, numeric(n_states)))
        })
        public <- list(n_paths = spec$n_paths, occupancy = time_first(occupancy), time_in_state = stay)
        if (all(vapply(edge_specs, function(edge) edge$dist == "exp", logical(1)))) {
            analytic <- analytic_exponential(edges, times, n_states)
        }
    }
    list(id = spec$id, states = states, edges = edges, times = times,
         public = public, replay = replay, analytic = analytic)
}

RNGkind("Mersenne-Twister", "Inversion", "Rejection")
cat(jsonlite::toJSON(list(flexsurv_version = as.character(packageVersion("flexsurv")), cases = lapply(cases, run_case)),
                     digits = NA, auto_unbox = TRUE, pretty = TRUE, null = "null"), "\n", sep = "")
