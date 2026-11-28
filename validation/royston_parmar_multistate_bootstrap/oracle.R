# Replay aligned coefficients in the independent block ODE and public flexsurv.
args <- commandArgs(trailingOnly = TRUE)
if (length(args) != 1L) stop("usage: Rscript oracle.R cases.json")
suppressPackageStartupMessages(library(flexsurv))
settings <- jsonlite::read_json(args[[1L]], simplifyVector = FALSE)
script <- sub("^--file=", "", grep("^--file=", commandArgs(), value = TRUE))
point_dir <- file.path(dirname(script), "..", "royston_parmar_multistate")
point <- new.env()
point$commandArgs <- function(trailingOnly = FALSE) file.path(point_dir, "cases.json")
invisible(capture.output(sys.source(file.path(point_dir, "oracle.R"), envir = point)))
case <- Filter(function(case) case$id == settings$case_id, point$cases)[[1L]]
version <- as.character(packageVersion("flexsurv"))
modern <- "t0" %in% names(formals(flexsurv::pmatrix.fs))
num <- point$num
matrix_list <- point$matrix_list
edges <- case$transitions
count <- length(case$states)
trans <- matrix(NA_integer_, count, count, dimnames = list(unlist(case$states), unlist(case$states)))
positions <- cbind(vapply(edges, `[[`, integer(1), "from"), vapply(edges, `[[`, integer(1), "to")) + 1L
trans[positions] <- seq_along(edges)
models <- Map(point$make_fit, edges, seq_along(edges))
profile <- as.data.frame(do.call(c, lapply(models, `[[`, "profile")))
fits <- lapply(models, function(model) {
    fit <- model$fit
    fit$cov <- diag(case$covariance_diagonal, nrow(fit$res.t))
    fit
})
model <- do.call(flexsurv::fmsm, c(fits, list(trans = trans)))
n_draws <- length(settings$multipliers)
confidence <- settings$confidence_level
tail <- (1 - confidence) / 2
draws <- Map(function(fit, direction) {
    coefficients <- fit$res.t[, "est"]
    stopifnot(length(direction) == length(coefficients))
    out <- tcrossprod(num(settings$multipliers), num(direction)) + rep(coefficients, each = n_draws)
    colnames(out) <- names(coefficients)
    out
}, fits, settings$directions)
key <- vapply(fits, function(fit) paste(rownames(fit$res.t), collapse = "/"), character(1))
stopifnot(!anyDuplicated(key))
aligned_spline_draws <- setNames(draws, key)

replace_edge <- function(edge, coefficients) {
    baseline <- seq_along(edge$gamma)
    location <- length(baseline) + seq_along(edge$coefficients)
    stop <- length(baseline) + length(location)
    edge$gamma <- coefficients[baseline]
    edge$coefficients <- coefficients[location]
    for (j in names(edge$ancillary_coefficients)) {
        width <- length(edge$ancillary_coefficients[[j]])
        edge$ancillary_coefficients[[j]] <- coefficients[stop + seq_len(width)]
        stop <- stop + width
    }
    edge
}

summaries <- function(replicates) {
    by_cell <- function(fun, ...) {
        lapply(seq_along(replicates[[1L]]), function(t) {
            matrices <- simplify2array(lapply(replicates, `[[`, t))
            apply(matrices, c(1L, 2L), fun, ...)
        })
    }
    list(standard_error = by_cell(sd), lower = by_cell(quantile, probs = tail),
         upper = by_cell(quantile, probs = 1 - tail))
}

maximum_gap <- function(left, right) max(abs(unlist(left) - unlist(right)))

replay_ci <- function(entry, times, probability, raw_stay) {
    if (!modern && entry > 0) return(list(probability = NULL, raw_stay = NULL))
    tracer <- quote({
        if (isTRUE(raw) && isTRUE(transform) && is.null(rawsim)) {
            draw_key <- paste(rownames(x$res.t), collapse = "/")
            rawsim <- get("aligned_spline_draws", envir = .GlobalEnv)[[draw_key]]
            stopifnot(is.matrix(rawsim), nrow(rawsim) == B)
        }
    })
    suppressMessages(invisible(capture.output(trace("normboot.flexsurvreg", tracer,
        print = FALSE, where = asNamespace("flexsurv")))))
    on.exit(suppressMessages(invisible(capture.output(untrace("normboot.flexsurvreg",
        where = asNamespace("flexsurv"))))), add = TRUE)
    use <- times > entry
    options <- list(x = model, t = times[use], newdata = profile, ci = TRUE, B = n_draws,
                    cl = confidence, atol = 2e-11, rtol = 2e-11)
    if (modern) options$t0 <- entry
    p <- matrix_list(do.call(flexsurv::pmatrix.fs, options))
    b <- matrix_list(do.call(flexsurv::totlos.fs, options))
    bound_gap <- function(result, target) {
        max(maximum_gap(lapply(result, attr, "lower"), target$lower[use]),
            maximum_gap(lapply(result, attr, "upper"), target$upper[use]))
    }
    list(probability = bound_gap(p, probability), raw_stay = bound_gap(b, raw_stay))
}

verify <- function(landmark) {
    entry <- landmark$entry
    times <- num(landmark$times)
    replicates <- lapply(seq_len(n_draws), function(draw) {
        sampled_edges <- Map(replace_edge, edges, lapply(draws, function(values) values[draw, ]))
        simulate <- model
        for (j in seq_along(simulate)) simulate[[j]]$res.t[, "est"] <- draws[[j]][draw, ]
        independent <- point$independent(sampled_edges, count, entry, times)
        public <- point$public(simulate, profile, count, entry, times)
        origin <- if (entry == 0) diag(count) else flexsurv::pmatrix.fs(
            simulate, t = entry, newdata = profile, atol = 2e-11, rtol = 2e-11)
        list(independent = independent, public = public,
             raw_stay = lapply(public$public_time_in_state, function(stay) origin %*% stay))
    })
    fields <- function(engine, field) lapply(replicates, function(rep) rep[[engine]][[field]])
    probability <- fields("independent", "transition_probabilities")
    state_time <- fields("independent", "time_in_state")
    public_p <- fields("public", "public_probabilities")
    public_b <- fields("public", "public_time_in_state")
    raw <- lapply(replicates, `[[`, "raw_stay")
    probability_gap <- maximum_gap(probability, public_p)
    state_time_gap <- maximum_gap(state_time, public_b)
    direct <- replay_ci(entry, times, summaries(public_p), summaries(raw))
    stopifnot(probability_gap < 2e-8, state_time_gap < 2e-8, all(unlist(direct) < 2e-8))
    corrected <- summaries(state_time)
    raw_summary <- summaries(raw)
    raw_gap <- max(maximum_gap(corrected$lower, raw_summary$lower),
                   maximum_gap(corrected$upper, raw_summary$upper))
    list(entry = entry, times = I(times), transition_probability_draws = probability,
         time_in_state_draws = state_time, transition_probability = summaries(probability),
         time_in_state = corrected, public_probability_draw_gap = probability_gap,
         public_time_in_state_draw_gap = state_time_gap, public_probability_ci_gap = direct$probability,
         public_raw_time_in_state_ci_gap = direct$raw_stay, raw_time_in_state_interval_gap = raw_gap)
}

result <- list(flexsurv_version = version, case_id = case$id, confidence_level = confidence,
               coefficient_draws = draws, landmarks = lapply(case$landmarks, verify))
cat(jsonlite::toJSON(result, auto_unbox = TRUE, digits = 16, pretty = TRUE, null = "null"), "\n", sep = "")
