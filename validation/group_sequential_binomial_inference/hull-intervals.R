suppressPackageStartupMessages(library(gsDesign))

cases <- list(
    list(id = "returns_to_acceptance", sizes = c(16, 18, 37, 42), counts = c(7, 8, 16, 17),
         spending_times = c(.664, .696, .7757, 1), allocation_ratio = 1, confidence_level = .95,
         spending = "hsd", parameter = -4),
    list(id = "zero_and_repeated_counts", sizes = c(0, 4, 4, 9, 18), counts = c(0, 0, 0, 5, 9),
         spending_times = c(0, .3, .45, .65, 1), allocation_ratio = 2, confidence_level = .85,
         spending = "ldpocock"),
    list(id = "planned_event_clock", sizes = c(6, 18, 27), counts = c(1, 4, 5),
         planned_final_events = 42, allocation_ratio = 1.5, confidence_level = .90,
         spending = "ldof", parameter = 1),
    list(id = "reviews_after_spending_ends", sizes = c(7, 11, 16, 16), counts = c(6, 10, 11, 11),
         spending_times = c(.4, .65, .8, .8), final_review = 2, allocation_ratio = .75,
         confidence_level = .90, spending = "hsd", parameter = -2)
)

evaluate <- function(case) {
    design <- gsSurv(k = 3, test.type = 4, timing = c(.45, .7), ratio = case$allocation_ratio, hr = .3, hr0 = .7)
    if (!is.null(case$planned_final_events)) design$maxn.IPlan <- case$planned_final_events
    spend <- switch(case$spending, hsd = sfHSD, ldof = sfLDOF, ldpocock = sfLDPocock)
    inputs <- list(gsD = design, n.I = case$sizes, x = case$counts, conf.level = case$confidence_level,
                   tol = 1e-12, usTime = case$spending_times, finalReview = case$final_review,
                   sfu = spend, sfupar = case$parameter)
    extract <- function(output) unclass(output[, c("estimate", "conf.low", "conf.high")])
    case$repeated <- extract(do.call(repeatedCIBinomialExact, inputs))
    case$sequential <- extract(do.call(sequentialCIBinomialExact, inputs))
    case
}

pvalue_cases <- list(
    list(id = "later_alpha_accepted", sizes = c(6, 8, 15, 24), counts = c(2, 3, 4, 9),
         spending_times = c(.291, .553, .735, 1), probability = .43, spending = "hsd", parameter = -4,
         direction = "lower"),
    list(id = "no_events_and_repeated_review", sizes = c(0, 0, 7, 7, 18), counts = c(0, 0, 2, 2, 3),
         spending_times = c(0, 0, .55, .7, .9), final_review = 4, probability = .46, spending = "ldpocock",
         direction = "lower"),
    list(id = "reflected_tail", sizes = c(4, 13, 25), counts = c(3, 8, 15),
         planned_final_events = 30, probability = .35, spending = "ldof", parameter = 1.4, direction = "upper"),
    list(id = "custom_cumulative_spend", sizes = c(10, 15, 22), counts = c(3, 4, 6),
         spending_times = c(.4, .62, .9), probability = .55, spending = "power", parameter = 1.75,
         direction = "lower")
)

evaluate_pvalues <- function(case) {
    reflected <- case$direction == "upper"
    p <- if (reflected) 1 - case$probability else case$probability
    hr0 <- p / (1 - p)
    design <- gsSurv(k = 3, test.type = 4, timing = c(.45, .7), ratio = 1, hr = .45 * hr0, hr0 = hr0)
    if (!is.null(case$planned_final_events)) design$maxn.IPlan <- case$planned_final_events
    spend <- switch(case$spending, hsd = sfHSD, ldof = sfLDOF, ldpocock = sfLDPocock,
                    power = function(alpha, t, param) list(spend = alpha * t^param))
    counts <- if (reflected) case$sizes - case$counts else case$counts
    arguments <- list(gsD = design, n.I = case$sizes, x = counts, tol = 1e-10, usTime = case$spending_times,
                      finalReview = case$final_review, sfu = spend, sfupar = case$parameter)
    repeated <- do.call(repeatedPValueBinomialExact, arguments)
    bounds <- repeated$bound_at_repeated_p_value
    case$repeated <- repeated$repeated_p_value
    case$sequential <- do.call(sequentialPValueBinomialExact, arguments)
    case$bounds <- if (reflected) case$sizes - bounds else bounds
    case
}

cat(jsonlite::toJSON(list(cases = lapply(cases, evaluate), pvalues = lapply(pvalue_cases, evaluate_pvalues)),
                     auto_unbox = TRUE, digits = 17, na = "string", pretty = TRUE), "\n", sep = "")
