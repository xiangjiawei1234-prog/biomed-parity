suppressPackageStartupMessages(library(flexsurv))

states <- c("well", "ill", "death")
times <- c(0, .8, 2, 4, 6.5)
edges <- rbind(c(1, 2), c(1, 3), c(2, 1), c(2, 3))
transition <- matrix(NA_integer_, 3L, 3L, dimnames = list(states, states))
transition[edges] <- seq_len(nrow(edges))
profile <- c(age = .6, arm = 1)
rate <- c(age = 1, arm = 0)

fit_exponential <- function(i) {
    set.seed(912L + i)
    d <- data.frame(age = seq(-1.6, 11, length.out = 240), arm = sample(0:1, 240, TRUE))
    rate <- c(.25, .12, .19, .09)[i] * exp(c(.18, .13, -.065, .24)[i] * d$age + .18 * d$arm)
    e <- rexp(nrow(d), rate)
    c <- runif(nrow(d), 2, 9)
    d$time <- pmin(e, c)
    d$event <- e <= c
    flexsurvreg(Surv(time, event) ~ age + arm, data = d, dist = "exp")
}

make_edge <- function(i, gamma, location, knots = c(-3, 3), scale = "hazard", ancillary = list()) {
    list(source = edges[i,1] - 1L, destination = edges[i,2] - 1L, gamma = gamma, coefficients = location,
         knots = knots, scale = scale, ancillary_coefficients = ancillary, design = unname(profile),
         design_rates = unname(rate), ancillary = lapply(ancillary, function(...) .35),
         ancillary_rates = lapply(ancillary, function(...) .12))
}

fits <- lapply(seq_len(nrow(edges)), fit_exponential)
exp_edges <- lapply(seq_len(nrow(edges)), function(i) {
    parameters <- coef(fits[[i]])
    make_edge(i, c(unname(parameters[1]), 1), unname(parameters[c("age", "arm")]))
})
nonlinear <- list(
    make_edge(1L, c(-1.6, 1.1, .009), c(.2, .1), c(-2, .35, 2), ancillary = list("1" = .06, "2" = .003)),
    make_edge(2L, c(-2.4, 1.15), c(.31, -.11), scale = "odds", ancillary = list("1" = -.08)),
    make_edge(3L, c(-.9, .9, .015), c(-.08, .15), c(-2, .1, 2), scale = "normal", ancillary = list("2" = .002)),
    make_edge(4L, c(-2.2, 1.05), c(.16, .06))
)

replay <- function(fitted_edges, initial, seed, transform = FALSE) {
    set.seed(seed)
    M <- 14L
    steps <- 11L
    uniforms <- array(runif(M * steps * nrow(edges)), c(M, steps, nrow(edges)))
    probability <- dwell <- array(0, dim = c(length(times), 3L, 3L))
    for (start in 1:3) for (path in seq_len(M)) {
        now <- 0
        state <- start
        for (step in seq_len(steps)) {
            outgoing <- which(edges[, 1] == state)
            duration <- if (step == 1L) initial[start] else 0
            event <- Inf
            next_state <- state
            for (e in outgoing) {
                edge <- fitted_edges[[e]]
                gamma <- edge$gamma
                elapsed <- if (transform) log1p(now) + .4 * (now >= 2) else now
                gamma[1] <- gamma[1] + sum(edge$coefficients * (edge$design + elapsed * edge$design_rates))
                for (key in names(edge$ancillary_coefficients)) {
                    k <- as.integer(key) + 1L
                    gamma[k] <- gamma[k] + edge$ancillary_coefficients[[key]] *
                        (edge$ancillary[[key]] + (if (transform) sqrt(now) else now) * edge$ancillary_rates[[key]])
                }
                base_hazard <- if (duration == 0) 0 else Hsurvspline(duration, gamma, knots = edge$knots, scale = edge$scale)
                wait <- qsurvspline(-base_hazard + log1p(-uniforms[path, step, e]), gamma,
                                   knots = edge$knots, scale = edge$scale, log.p = TRUE, lower.tail = FALSE) - duration
                if (now + wait < event) {
                    event <- now + wait
                    next_state <- edges[e,2]
                }
            }
            probability[, start, state] <- probability[, start, state] + (now <= times & times < event)
            dwell[, start, state] <- dwell[, start, state] + pmax(0, pmin(times, event) - now)
            if (event > max(times)) break
            now <- event
            state <- next_state
            stopifnot(step < steps)
        }
    }
    list(initial_durations = initial, uniforms = lapply(seq_len(M), function(i) unname(uniforms[i,,])),
         probabilities = lapply(seq_along(times), function(i) unname(probability[i,,]/M)),
         time_in_state = lapply(seq_along(times), function(i) unname(dwell[i,,]/M)))
}

M <- 20000L
set.seed(6172)
public <- pmatrix.simfs(fits, trans = transition, t = times, newdata = as.data.frame(as.list(profile)),
                        tcovs = "age", M = M)
set.seed(6173)
stay <- lapply(times, function(h) t(vapply(seq_len(3L), function(s) {
    as.numeric(totlos.simfs(fits, trans = transition, t = h, start = s,
                            newdata = as.data.frame(as.list(profile)), tcovs = "age", M = M))
}, numeric(3))))
result <- list(flexsurv_version = as.character(packageVersion("flexsurv")), states = states, times = times,
               cases = list(list(id = "event_updated_age", edges = exp_edges,
                                 public = list(n_paths = M,
                                               probabilities = lapply(seq_along(times), function(i) unname(public[,,i])),
                                               time_in_state = stay),
                                 replay = replay(exp_edges, c(0, 0, 0), 1821L)),
                            list(id = "elapsed_ancillary_effects", edges = nonlinear,
                                 replay = replay(nonlinear, c(.4, .9, 0), 226L)),
                            list(id = "nonlinear_entry", edges = nonlinear,
                                 replay = replay(nonlinear, c(.4, .9, 0), 226L, TRUE))))
cat(jsonlite::toJSON(result, auto_unbox = TRUE, digits = NA, pretty = TRUE, na = "null"))
