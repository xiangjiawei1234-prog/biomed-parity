suppressPackageStartupMessages(library(gsDesign))

cases <- list(
    list(id = "fixed", counts = I(19L), events = I(6L), allocation_ratio = 3, planned_final_events = 19,
         spending = "hsd", parameter = -4, scale = "HR"),
    list(id = "hsd_interim", counts = c(12L, 25L, 38L), events = c(3L, 11L, 12L), allocation_ratio = 2,
         planned_final_events = 60, spending = "hsd", parameter = -2, scale = "efficacy"),
    list(id = "zero_repeated", counts = c(0L, 0L, 6L, 6L, 12L), events = c(0L, 0L, 0L, 0L, 6L),
         allocation_ratio = 1, spending_times = c(0, .1, .5, .7, 1), spending = "ldpocock", scale = "HR"),
    list(id = "no_further_spend", counts = c(5L, 11L, 22L, 22L), events = c(5L, 11L, 15L, 15L),
         allocation_ratio = 1, spending_times = c(.3, .6, .8, .85), final_review = 2L,
         spending = "ldof", parameter = 1, scale = "efficacy"),
    list(id = "pocock_final_review", counts = c(10L, 22L, 35L), events = c(2L, 9L, 14L),
         allocation_ratio = 2, spending_times = c(.25, .6, .9), final_review = 3L,
         spending = "ldpocock", scale = "HR"),
    list(id = "nonmonotone_bounds", counts = c(14L, 16L, 26L, 27L), events = c(7L, 8L, 12L, 12L),
         allocation_ratio = 1, spending_times = c(.344, .538, .557, 1), spending = "hsd", parameter = -4,
         scale = "HR"),
    list(id = "custom_spending", counts = c(2L, 11L, 11L, 20L), events = c(1L, 2L, 2L, 8L),
         allocation_ratio = .8, spending_times = c(0, .35, .35, .85), spending = "power", parameter = 1.7,
         scale = "efficacy")
)

evaluate <- function(case) {
    design <- if (length(case$counts) == 1L) {
        gsSurv(k = 1, test.type = 1, ratio = case$allocation_ratio, hr = .3, hr0 = .7)
    } else {
        gsSurv(k = 3, test.type = 4, timing = c(.45, .7), ratio = case$allocation_ratio, hr = .3, hr0 = .7)
    }
    if (!is.null(case$planned_final_events)) design$maxn.IPlan <- case$planned_final_events
    spend <- switch(case$spending, hsd = sfHSD, ldof = sfLDOF, ldpocock = sfLDPocock,
                    power = function(alpha, t, param) list(spend = alpha * t^param))
    arguments <- list(gsD = design, n.I = case$counts, x = case$events, scale = case$scale, tol = 1e-10,
                      usTime = case$spending_times, finalReview = case$final_review, sfu = spend, sfupar = case$parameter)
    case$repeated <- do.call(repeatedMedianEstimateBinomialExact, arguments)
    case$sequential <- do.call(sequentialMedianEstimateBinomialExact, arguments)
    case
}
cat(jsonlite::toJSON(list(gsDesign = as.character(packageVersion("gsDesign")), cases = lapply(cases, evaluate)),
                     auto_unbox = TRUE, digits = 17, na = "string", pretty = TRUE), "\n", sep = "")
