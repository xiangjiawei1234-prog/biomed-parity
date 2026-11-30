suppressPackageStartupMessages(library(gsDesign))
args <- commandArgs(trailingOnly = TRUE)
stopifnot(length(args) == 1L, packageVersion("gsDesign") >= "4.0.0")
cases <- jsonlite::read_json(args[[1]])
value <- function(x, default) if (is.null(x)) default else x
rate <- function(x) if (is.list(x) && length(x) && is.list(x[[1L]])) do.call(rbind, lapply(x, unlist)) else unlist(x)
family <- function(name) switch(value(name, "hsd"), hsd = sfHSD, ldof = sfLDOF, ldpocock = sfLDPocock)

reference <- function(case) {
    t <- case$trial
    p <- case$options
    solve <- value(p$solve, "accrual_rate")
    durations <- unlist(value(t$accrual_durations, 12.))
    followup <- value(p$minimum_followup, 6.)
    fit <- gsSurv(k = length(case$fractions), timing = unlist(case$fractions), test.type = p$test_type,
                  alpha = value(p$alpha, .025), beta = value(p$beta, .1), astar = value(p$astar, 0.),
                  sided = value(p$sided, 1), hr = value(t$hazard_ratio, .6), hr0 = value(t$null_hazard_ratio, 1.),
                  lambdaC = rate(value(t$control_hazards, log(2)/6)), S = unlist(t$hazard_durations),
                  gamma = rate(value(t$accrual_rates, 1.)), R = durations, ratio = value(t$allocation_ratio, 1.),
                  eta = rate(value(t$control_dropout, 0.)), etaE = rate(value(t$experimental_dropout, value(t$control_dropout, 0.))),
                  T = if (solve == "accrual_rate") sum(durations) + followup else NULL,
                  minfup = if (solve == "followup_duration") NULL else followup,
                  sfu = family(p$spending), sfupar = value(p$parameter, if (identical(p$spending, "ldof")) 1 else -4),
                  sfl = family(p$futility_spending), sflpar = value(p$futility_parameter, -2),
                  sfharm = family(value(p$harm_spending, "ldpocock")), sfharmparam = value(p$harm_parameter, -2),
                  tol = 1e-9, r = 40)
    counts <- list(control_events = unname(fit$eDC), experimental_events = unname(fit$eDE),
                   control_enrollment = unname(fit$eNC), experimental_enrollment = unname(fit$eNE))
    exact <- NULL
    if (case$id %in% c("type6-close-final", "type8-pocock-harm")) {
        observed <- as.integer(floor(fit$n.I + .5))
        timing <- observed / tail(observed, 1)
        converted <- suppressMessages(toBinomialExact(fit, observedEvents = observed, usTime = timing,
                                                        lsTime = timing, maxSpend = FALSE))
        exact <- list(sample_sizes = observed, efficacy_boundaries = converted$lower$bound,
            futility_boundaries = if (p$test_type == 8L) converted$futility$bound else converted$upper$bound,
            harm_boundaries = if (p$test_type == 8L) converted$harm$bound else observed + 1L,
            power = sum(converted$lower$prob[, 2]))
    }
    list(id = case$id, counts = counts, analysis_times = fit$T, minimum_followup = fit$minfup,
         accrual_rates = unname(fit$gamma), accrual_durations = fit$R, event_targets = fit$n.I, fixed_events = fit$n.fix,
         power = sum(fit$upper$prob[, 2]), alternative_effect = fit$theta[2] * sqrt(tail(fit$n.I, 1L)), astar = fit$astar,
         upper_boundaries = fit$upper$bound, lower_boundaries = fit$lower$bound, harm_boundaries = fit$harm$bound,
         upper_probability = unname(fit$upper$prob), lower_probability = unname(fit$lower$prob),
         harm_probability = unname(fit$harm$prob), exact = exact)
}

out <- lapply(cases, reference)
encode <- function(value) jsonlite::toJSON(value, auto_unbox = TRUE, digits = NA, null = "null", na = "null")
cat('{"gsDesign":', encode(as.character(packageVersion("gsDesign"))), ', "cases":[\n',
    paste(vapply(out, encode, character(1)), collapse = ',\n'), '\n]}\n', sep = "")
