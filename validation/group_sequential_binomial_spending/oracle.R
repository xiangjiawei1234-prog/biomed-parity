args <- commandArgs(trailingOnly = TRUE)
cases <- jsonlite::read_json(args[[1L]])
suppressPackageStartupMessages(library(gsDesign))
stopifnot(utils::packageVersion("gsDesign") == "4.0.0")
exact_harm <- getFromNamespace("gsBinomialExactHarm", "gsDesign")

reference <- function(case) {
    alpha <- case$alpha
    beta <- case$beta
    k <- case$k
    lower <- if (is.null(case$test_futility)) rep(TRUE, k) else unlist(case$test_futility)
    harm <- if (is.null(case$test_harm)) rep(TRUE, k) else unlist(case$test_harm)
    planned <- suppressMessages(gsSurv(k = k, test.type = case$test_type, alpha = alpha, beta = beta,
        astar = if (is.null(case$astar)) 0 else case$astar, timing = if (k == 1L) 1 else c(.35, .68),
        lambdaC = .09, hr = case$hr, hr0 = 1, eta = .015, gamma = 16, R = 12, T = 27, ratio = case$ratio,
        sfu = if (case$spending == "hsd") sfHSD else sfLDOF, sfupar = if (case$spending == "hsd") -4 else NULL,
        sfl = sfHSD, sflpar = -2, sfharm = sfHSD, sfharmparam = -3, testLower = lower, testHarm = harm))
    sizes <- as.integer(round(planned$n.I * if (k == 1L) .91 else c(.93, .97, .94)))
    exact <- suppressMessages(toBinomialExact(planned, observedEvents = sizes, usTime = unlist(case$efficacy_timing),
                    lsTime = unlist(case$lower_timing), maxSpend = isTRUE(case$max_spend)))
    p0 <- case$ratio / (1 + case$ratio)
    p1 <- case$hr * case$ratio / (1 + case$hr * case$ratio)
    a <- exact$lower$bound
    b <- if (case$test_type == 8) exact$futility$bound else exact$upper$bound
    h <- if (case$test_type == 8) exact$harm$bound else sizes + 1L
    low <- unname(matrix(exact$lower$prob, nrow = k))
    high <- unname(matrix(exact$upper$prob, nrow = k))
    fut <- if (case$test_type == 8) unname(matrix(exact$futility$prob, nrow = k)) else high
    hit <- if (case$test_type == 8) unname(matrix(exact$harm$prob, nrow = k)) else matrix(0, k, 2)
    survival <- matrix(1 - apply(low + high, 2L, cumsum), nrow = k)
    calibration <- gsBinomialExact(k = k, theta = p0, n.I = sizes, a = a, b = sizes + 1L)
    achieved_harm <- if (case$test_type == 8) cumsum(exact_harm(
        theta = p0, n.I = sizes, a = a, futility = sizes + 1L, harm = h, testLower = rep(FALSE, k), testHarm = harm
    )$harm$prob[, 1]) else NULL
    list(input = list(sample_sizes = I(sizes), null_probability = p0, alternative_probability = p1,
         test_type = case$test_type, alpha = alpha, beta = beta, astar = case$astar,
         efficacy_spending = case$spending, efficacy_parameter = if (case$spending == "hsd") -4 else NULL,
         harm_parameter = -3, max_spend = isTRUE(case$max_spend),
         efficacy_timing = I(unlist(case$efficacy_timing)),
         lower_timing = if (is.null(case$lower_timing)) NULL else I(unlist(case$lower_timing)),
         test_futility = I(lower), test_harm = I(harm)),
         efficacy_boundaries = I(a), futility_boundaries = I(b), harm_boundaries = I(h),
         achieved_alpha = I(cumsum(calibration$lower$prob[, 1])),
         achieved_lower_spending = if (case$test_type == 1) NULL else I(cumsum(high[, if (case$test_type == 6) 1L else 2L])),
         achieved_harm_spending = achieved_harm,
         operating = list(lower = low, upper = high, futility = fut, harm = hit, continuing = survival,
                          expected_sample_size = unname(exact$en), probabilities = c(p0, p1)))
}

reference_sample_size <- function() {
    fractions <- c(.3, .64, 1)
    range <- 40:65
    design <- suppressMessages(gsSurv(k = 3L, test.type = 4L, alpha = .025, beta = .15, timing = fractions[1:2],
        lambdaC = .09, hr = .3 / .7, hr0 = 1, eta = .015, gamma = 16, R = 12, T = 27, ratio = 1,
        sfu = sfLDOF, sfl = sfHSD, sflpar = -2))
    evaluate <- function(events) {
        sizes <- floor(fractions * events + .5)
        counts <- suppressMessages(toBinomialExact(design, observedEvents = sizes, usTime = sizes / events,
                                             lsTime = sizes / events, maxSpend = TRUE))
        sum(counts$lower$prob[, 2L])
    }
    power <- vapply(range, evaluate, numeric(1))
    stopifnot(any(power >= .85), any(diff(power) < 0))
    list(fractions = fractions, events = range, power = power, target = .85, minimum = range[which(power >= .85)[1L]])
}

out <- setNames(lapply(cases, reference), vapply(cases, "[[", "", "id"))
cat(jsonlite::toJSON(list(R = as.character(getRversion()), gsDesign = as.character(packageVersion("gsDesign")),
    results = out, sample_size = reference_sample_size()),
    auto_unbox = TRUE, digits = NA, na = "string", null = "null", pretty = TRUE), "\n", sep = "")
