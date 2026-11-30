args <- commandArgs(trailingOnly = TRUE)
cases <- jsonlite::read_json(args[[1L]])
suppressPackageStartupMessages(library(gsDesign2))

reference <- function(case) {
    null <- if (case$scale == "alternative") unlist(case$alternative) else unlist(case$null)
    alt <- if (case$scale == "null") null else unlist(case$alternative)
    theta <- unlist(case$theta)
    fixed_upper <- !is.null(case$upper)
    fixed_lower <- is.null(case$beta_spend)
    fixed_harm <- !is.null(case$harm)
    calibration <- gs_power_npe(
        theta = theta, theta1 = theta, info = alt, info0 = null, info1 = alt,
        upper = if (fixed_upper) gs_b else gs_spending_bound,
        upar = if (fixed_upper) as.numeric(unlist(case$upper)) else list(sf = gsDesign::sfLDOF, total_spend = .025),
        lower = if (fixed_lower) gs_b else gs_spending_bound,
        lpar = if (fixed_lower) as.numeric(unlist(case$lower)) else
            list(sf = gsDesign::sfHSD, total_spend = case$beta_spend, param = -2),
        binding = isTRUE(case$binding), harm = if (fixed_harm) gs_b else gs_spending_bound,
        hpar = if (fixed_harm) as.numeric(unlist(case$harm)) else
            list(sf = gsDesign::sfHSD, total_spend = case$harm_total, param = case$harm_parameter,
                 timing = unlist(case$harm_timing)),
        test_harm = unlist(case$test_harm), r = 55L, tol = 1e-9
    )
    z <- setNames(lapply(c("upper", "lower", "harm"), function(side) calibration$z[calibration$bound == side]),
                   c("upper", "lower", "harm"))
    stopifnot(all(z$harm <= z$lower), all(z$lower <= z$upper))
    evaluate <- function(info, theta) {
        p <- gs_power_npe(
            theta = theta, info = info, info0 = info, info1 = info,
            upar = z$upper, lpar = z$lower, hpar = z$harm, test_harm = unlist(case$test_harm), r = 55L, tol = 1e-9
        )
        first <- function(side) diff(c(0, p$probability[p$bound == side]))
        drift <- theta * sqrt(info)
        joint_harm <- vapply(seq_along(info), function(i) {
            if (!is.finite(z$harm[i])) return(0.)
            indices <- seq_len(i)
            prior <- seq_len(i - 1L)
            lo <- c(z$lower[prior], -Inf) - drift[indices]
            hi <- c(z$upper[prior], z$harm[i]) - drift[indices]
            if (i == 1L) return(pnorm(hi))
            if (any(lo >= hi)) return(0.)
            corr <- outer(info[indices], info[indices], function(a, b) sqrt(pmin(a, b) / pmax(a, b)))
            suppressWarnings(as.numeric(mvtnorm::pmvnorm(pmax(lo, -12), pmin(hi, 12), corr = corr,
                algorithm = mvtnorm::Miwa(steps = 384L))))
        }, numeric(1))
        upper <- first("upper")
        lower <- first("lower")
        list(upper = upper, lower = lower, continuing = 1 - cumsum(upper + lower),
             harm = joint_harm, futility = lower - joint_harm, harm_monitoring = first("harm"))
    }
    list(bounds = z, null = evaluate(null, rep(0., length(null))), alternative = evaluate(alt, theta))
}

out <- setNames(lapply(cases, reference), vapply(cases, "[[", "", "id"))
cat(jsonlite::toJSON(list(R = as.character(getRversion()), gsDesign2 = as.character(packageVersion("gsDesign2")), results = out),
    auto_unbox = TRUE, digits = NA, na = "string", null = "null", pretty = TRUE), "\n", sep = "")
