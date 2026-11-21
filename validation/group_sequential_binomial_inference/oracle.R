args <- commandArgs(trailingOnly = TRUE)
if (length(args) != 1L) stop("usage: Rscript oracle.R cases.json")
cases <- jsonlite::read_json(args[1], simplifyVector = FALSE)
suppressPackageStartupMessages(library(gsDesign))

has_ci <- "repeatedCIBinomialExact" %in% getNamespaceExports("gsDesign")

sequential <- lapply(cases$sequential, function(case) {
    sizes <- unlist(case$sizes)
    events <- unlist(case$events)
    interval <- if (is.null(case$search_interval)) c(1e-20, 0.9999) else unlist(case$search_interval)
    level <- if (is.null(case$confidence_level)) .95 else case$confidence_level
    spend <- switch(case$spending, hsd = sfHSD, ldof = sfLDOF, power = sfPower)
    design <- gsSurv(
        k = 3, test.type = case$test_type, alpha = .025, beta = .1,
        timing = c(.35, .65), sfu = spend, sfupar = case$parameter,
        hr = .35, hr0 = case$null_hazard_ratio, ratio = case$allocation_ratio,
        lambdaC = .001, gamma = 10, R = 16, T = 24, minfup = 8
    )
    design$maxn.IPlan <- case$planned_final_events
    repeated <- repeatedPValueBinomialExact(design, n.I = sizes, x = events, interval = interval)
    sequential_p <- sequentialPValueBinomialExact(design, n.I = sizes, x = events, interval = interval)
    if (length(sizes) == 1 && nrow(repeated) == 2) {
        stopifnot(identical(unlist(repeated[1, ]), unlist(repeated[2, ])))
        repeated <- repeated[1, ]
    }
    stopifnot(nrow(repeated) == length(sizes))
    out <- list(
        id = case$id, repeated = I(repeated$repeated_p_value),
        boundaries = I(repeated$bound_at_repeated_p_value), sequential = sequential_p
    )
    if (has_ci) {
        repeated_ci <- repeatedCIBinomialExact(design, n.I = sizes, x = events, conf.level = level)
        sequential_ci <- sequentialCIBinomialExact(design, n.I = sizes, x = events, conf.level = level)
        out$estimate <- I(repeated_ci$estimate)
        out$repeated_lower <- I(repeated_ci$conf.low)
        out$repeated_upper <- I(repeated_ci$conf.high)
        out$sequential_lower <- I(sequential_ci$conf.low)
        out$sequential_upper <- I(sequential_ci$conf.high)
    }
    out
})

fixed <- lapply(cases$fixed, function(case) {
    events <- case$events
    total <- case$total_events
    ratio <- if (is.null(case$allocation_ratio)) 1 else case$allocation_ratio
    level <- if (is.null(case$confidence_level)) .95 else case$confidence_level
    side <- if (is.null(case$alternative)) "two.sided" else case$alternative
    efficacy <- function(p) 1 - (p / (1 - p)) / ratio
    interval <- binom.test(events, total, conf.level = level, alternative = switch(
        side, lower = "less", upper = "greater", two.sided = "two.sided"
    ))$conf.int
    if (has_ci) {
        reference <- ciBinomialExact(events, total, ratio, level, side)
        stopifnot(isTRUE(all.equal(c(reference$conf.low, reference$conf.high), efficacy(rev(interval)))))
    }
    list(id = case$id, estimate = efficacy(events / total), lower = efficacy(interval[2]),
         upper = efficacy(interval[1]))
})

cat(jsonlite::toJSON(list(R = as.character(getRversion()), gsDesign = as.character(packageVersion("gsDesign")),
    has_direct_ci = has_ci, sequential = sequential, fixed = fixed), auto_unbox = TRUE, pretty = TRUE,
    digits = 17, na = "string"), "\n", sep = "")
