args <- commandArgs(trailingOnly = TRUE)
directory <- dirname(args[[1L]])
source(file.path(directory, "..", "group_sequential_weighted_logrank", "oracle.R"))
cases <- jsonlite::read_json(args[[1L]])

spending_spec <- function(rule, budget, parameter, timing) {
    list(sf = switch(rule, hsd = gsDesign::sfHSD, ldof = gsDesign::sfLDOF, power = gsDesign::sfPower),
         total_spend = budget, param = parameter, timing = unlist(timing))
}

bounds <- function(case, null, alternative, theta) {
    use_h1 <- case$futility$hypothesis == "alternative"
    fixed <- !is.null(case$upper_boundaries)
    upar <- if (fixed) unlist(case$upper_boundaries) else
        spending_spec(case$spending, case$alpha, case$parameter, case$efficacy_timing)
    lpar <- spending_spec(case$futility$spending, case$futility$total, case$futility$parameter, case$futility$timing)
    z <- gsDesign2::gs_power_npe(
        info = alternative, info0 = null, info1 = if (use_h1) alternative else null,
        theta = theta, theta1 = if (use_h1) theta else 0,
        upper = if (fixed) gsDesign2::gs_b else gsDesign2::gs_spending_bound, upar = upar,
        lower = gsDesign2::gs_spending_bound, lpar = lpar, binding = case$binding,
        test_upper = if (is.null(case$test_efficacy)) TRUE else unlist(case$test_efficacy),
        test_lower = if (is.null(case$test_futility)) TRUE else unlist(case$test_futility), r = 55L, tol = 1e-9
    )
    list(upper = z$z[z$bound == "upper"], lower = z$z[z$bound == "lower"])
}

crossing <- function(info, theta, z) {
    p <- gsDesign2::gs_power_npe(theta = theta, info = info, info0 = info, info1 = info,
                                 upper = gsDesign2::gs_b, upar = z$upper,
                                 lower = gsDesign2::gs_b, lpar = z$lower, r = 55L, tol = 1e-9)
    upper <- diff(c(0, p$probability[p$bound == "upper"]))
    lower <- diff(c(0, p$probability[p$bound == "lower"]))
    list(information_fractions = info / max(info), upper = upper, lower = lower, continuing = 1 - cumsum(upper + lower))
}

reference <- function(case) {
    if (!isTRUE(case$design)) {
        null <- if (case$scale == "alternative") unlist(case$alternative) else unlist(case$null)
        alt <- if (case$scale == "null") null else unlist(case$alternative)
        theta <- unlist(case$theta)
        limit <- bounds(case, null, alt, theta)
        stopifnot(all(limit$lower <= limit$upper))
        return(list(bounds = limit, null = crossing(null, 0, limit), alternative = crossing(alt, theta, limit)))
    }
    spec <- jsonlite::read_json(file.path(directory, "..", "group_sequential_weighted_logrank_design", "cases.json"))[[1L]]
    trajectory <- independent_moments(spec)
    theta <- trajectory$theta
    evaluate <- function(multiplier) {
        info <- multiplier * trajectory$info
        bounds(case, info, info, theta)
    }
    meet <- function(multiplier) {
        z <- evaluate(multiplier)
        tail(z$lower - z$upper, 1L)
    }
    high <- 1.
    while (meet(high) < 0) high <- high * 1.4
    multiplier <- uniroot(meet, c(.15, high), tol = 1e-10)$root
    limit <- evaluate(multiplier)
    stopifnot(abs(tail(limit$lower - limit$upper, 1L)) < 1e-7)
    limit$lower <- pmin(limit$upper, limit$lower)
    info <- multiplier * trajectory$info
    list(multiplier = multiplier, bounds = limit, null = crossing(info, 0, limit),
         alternative = crossing(info, theta, limit), enrollment = trajectory$n * multiplier,
         events = trajectory$event * multiplier)
}

out <- setNames(lapply(cases, reference), vapply(cases, "[[", "", "id"))
cat(jsonlite::toJSON(list(R = as.character(getRversion()), gsDesign2 = as.character(packageVersion("gsDesign2")),
    results = out), auto_unbox = TRUE, digits = NA, na = "string", null = "null", pretty = TRUE), "\n", sep = "")
