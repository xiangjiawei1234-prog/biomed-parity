# Independent calendar and sample-size equations, plus public gsDesign2 checks.
args <- commandArgs(trailingOnly = TRUE)
if (!length(args) || length(args) > 2L) stop("usage: Rscript oracle.R cases.json [integer-targets.json]")
base_oracle <- file.path(dirname(args[1]), "..", "group_sequential_weighted_logrank", "oracle.R")
source(base_oracle)
cases <- jsonlite::read_json(args[1], simplifyVector = FALSE)
if (length(args) == 2L) {
    targets <- jsonlite::read_json(args[2L])
    cases <- lapply(Filter(function(case) case$id %in% names(targets), cases), function(case) {
        case$enrollment_multiple <- targets[[case$id]]
        case$compare_upstream <- FALSE
        case
    })
}

schedule <- function(case) {
    times <- unlist(case$analysis_times)
    targets <- unlist(case$information_fractions)
    if (length(targets) < 2L) return(times)
    measure <- if (case$power$scale == "alternative") "info" else "info0"
    information <- function(time) {
        if (time == 0) return(0)
        local <- case
        local$analysis_times <- time
        independent_moments(local)[[measure]][1]
    }
    maximum <- information(tail(times, 1))
    if (length(times) == 1L) times <- c(rep(0, length(targets) - 1L), times)
    for (i in seq_len(length(targets) - 1L)) {
        target <- maximum * targets[i]
        if (information(times[i]) < target) {
            times[i] <- uniroot(function(t) information(t) - target,
                                c(times[i], tail(times, 1)), tol = 1e-10)$root
        }
    }
    times
}

independent_design <- function(case) {
    case$analysis_times <- schedule(case)
    base <- independent_moments(case)
    settings <- case$power
    settings$upper <- independent_power(base, settings)$upper$z
    scale <- function(multiplier) {
        scaled <- base
        columns <- c("n", "event", "info", "info0")
        scaled[columns] <- scaled[columns] * multiplier
        scaled
    }
    efficacy <- function(multiplier) {
        tail(independent_power(scale(multiplier), settings)$upper$alternative, 1)
    }
    upper <- 1
    while (efficacy(upper) < 1 - case$beta) upper <- 2 * upper
    factor <- uniroot(function(f) efficacy(f) - (1 - case$beta), c(1e-9, upper), tol = 1e-11)$root
    integer <- NULL
    if (!is.null(case$enrollment_multiple)) {
        unit <- case$enrollment_multiple / tail(base$n, 1L)
        steps <- ceiling(factor / unit)
        factor <- steps * unit
        integer <- list(enrollment = steps * case$enrollment_multiple, previous_power = as.numeric(efficacy((steps - 1L) * unit)))
    }
    information <- scale(factor)
    result <- list(multiplier = factor, information = information, power = independent_power(information, settings))
    if (!is.null(integer)) result$integer <- integer
    result
}

package_design <- function(case) {
    inputs <- design_inputs(case)
    inputs$event <- NULL
    settings <- case$power
    n <- length(case$analysis_times)
    lower <- if (is.null(settings$lower)) rep(-Inf, n) else as.numeric(unlist(settings$lower))
    upper <- if (is.null(settings$upper)) {
        list(upper = gs_spending_bound, upar = list(sf = gsDesign::sfLDOF, total_spend = 0.025, param = 1))
    } else list(upper = gs_b, upar = as.numeric(unlist(settings$upper)))
    result <- do.call(gs_design_wlr, c(inputs, upper, list(
        lower = gs_b, lpar = lower, beta = case$beta, info_scale = "h1_info", tol = 1e-8, r = 24
    )))
    list(information = result$analysis, bounds = result$bounds,
         multiplier = sum(result$enroll_rate$rate) / sum(inputs$enroll_rate$rate))
}

results <- lapply(cases, function(case) {
    result <- c(list(id = case$id), independent_design(case))
    if (isTRUE(case$compare_upstream)) result$gsDesign2 <- package_design(case)
    result
})
cat(jsonlite::toJSON(list(R = as.character(getRversion()),
                          gsDesign2 = as.character(packageVersion("gsDesign2")),
                          mvtnorm = as.character(packageVersion("mvtnorm")), cases = results),
                     auto_unbox = TRUE, digits = 17, pretty = TRUE, na = "string"), "\n", sep = "")
