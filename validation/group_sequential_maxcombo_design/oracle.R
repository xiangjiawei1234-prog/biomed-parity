# Continuous accrual sizing using independent score and Gaussian integrations.
args <- commandArgs(trailingOnly = TRUE)
if (!length(args) || length(args) > 2L) stop("usage: Rscript oracle.R cases.json [integer-targets.json]")
validation <- dirname(dirname(args[1L]))
source(file.path(validation, "group_sequential_weighted_logrank", "oracle.R"))
source(file.path(validation, "group_sequential_maxcombo", "oracle.R"))

scale_rates <- function(rates, multiplier) {
    if (is.list(rates)) lapply(rates, scale_rates, multiplier = multiplier) else rates * multiplier
}

independent_design <- function(case) {
    initial_case <- case
    initial_projection <- project_combination(initial_case)
    initial_bounds <- independent_crossings(initial_case, initial_projection, case$convention)
    initial_case$upper <- initial_bounds$upper_boundaries
    # With fixed calendar looks all enrollment, event and score moments are
    # proportional to a common accrual multiplier. The scaled model is applied
    # independently by R's probability calculator at each candidate size.
    evaluate <- function(multiplier) {
        scaled_case <- initial_case
        scaled_case$accrual_rates <- scale_rates(initial_case$accrual_rates, multiplier)
        projection <- initial_projection
        for (name in setdiff(names(projection), "time"))
            projection[[name]] <- projection[[name]] * multiplier
        operating <- independent_crossings(scaled_case, projection, case$convention)
        list(projection = projection, power = operating)
    }
    target <- 1 - case$beta
    delta <- function(multiplier) sum(evaluate(multiplier)$power$alternative$upper) - target
    high <- 1
    while (delta(high) < 0) high <- high * 2
    fit <- uniroot(delta, c(1e-4, high), tol = 1e-9)$root
    integer <- NULL
    if (!is.null(case$enrollment_multiple)) {
        unit <- case$enrollment_multiple / as.numeric(tail(initial_projection$n, 1L))
        steps <- ceiling(fit / unit)
        fit <- steps * unit
        integer <- list(enrollment = steps * case$enrollment_multiple, previous_power = delta((steps - 1L) * unit) + target)
    }
    scaled_case <- initial_case
    scaled_case$accrual_rates <- scale_rates(initial_case$accrual_rates, fit)
    # Recompute at the fitted enrollment, checking the linear scaling against
    # the original R score integrals rather than only against the shortcut.
    projection <- project_combination(scaled_case)
    operating <- independent_crossings(scaled_case, projection, case$convention)
    stratum_count <- if (is.list(scaled_case$control_hazards[[1L]]))
        length(scaled_case$control_hazards[[1L]]) else 1L
    accrual_rates <- vapply(seq_len(stratum_count), function(stratum) {
        rates <- scaled_case$accrual_rates
        if (stratum_count > 1) as_matrix(rates)[, stratum] else as_vector(rates)
    }, numeric(length(as_vector(case$accrual_durations))))
    result <- list(multiplier = fit, target_power = target, accrual_rates = accrual_rates,
                   information = projection, operating_characteristics = operating)
    if (!is.null(integer)) result$integer <- integer
    result
}

public_design <- function(case) {
    components <- as_matrix(case$weights)
    active <- do.call(rbind, lapply(case$active, unlist))
    cell <- which(active, arr.ind = TRUE)
    calendar <- as_vector(case$analysis_times)
    tests <- data.frame(
        rho = components[cell[, 2], 1], gamma = components[cell[, 2], 2],
        tau = -1, test = cell[, 2], analysis = cell[, 1], analysis_time = calendar[cell[, 1]]
    )
    enroll_rate <- define_enroll_rate(
        duration = as_vector(case$accrual_durations), rate = as_vector(case$accrual_rates)
    )
    fail_rate <- define_fail_rate(
        duration = c(as_vector(case$hazard_durations), 2000), fail_rate = as_vector(case$control_hazards),
        hr = as_vector(case$hazard_ratios), dropout_rate = as_vector(case$control_dropout)
    )
    set.seed(5401L)
    fit <- gs_design_combo(
        enroll_rate = enroll_rate, fail_rate = fail_rate, fh_test = tests, ratio = case$allocation_ratio,
        beta = case$beta, binding = isTRUE(case$binding), upper = gs_b, upar = as_vector(case$upper),
        lower = gs_b, lpar = as_vector(case$lower), n_upper_bound = 5000,
        algorithm = mvtnorm::GenzBretz(maxpts = 2e6, abseps = 1e-7), seed = 5401L
    )
    list(analysis = fit$analysis, bounds = fit$bounds, accrual_rates = I(fit$enroll_rate$rate))
}

cases <- jsonlite::read_json(args[1], simplifyVector = FALSE)
if (length(args) == 2L) {
    targets <- jsonlite::read_json(args[2L])
    cases <- lapply(Filter(function(case) case$id %in% names(targets), cases), function(case) {
        case$enrollment_multiple <- targets[[case$id]]
        case$public <- FALSE
        case
    })
}
results <- lapply(cases, function(case) {
    result <- independent_design(case)
    result$id <- case$id
    if (isTRUE(case$public)) result$gsDesign2 <- public_design(case)
    result
})
output <- list(R = as.character(getRversion()), gsDesign2 = as.character(packageVersion("gsDesign2")),
               mvtnorm = as.character(packageVersion("mvtnorm")), cases = results)
cat(jsonlite::toJSON(output, auto_unbox = TRUE, digits = 17, pretty = TRUE, na = "string"), "\n", sep = "")
