args <- commandArgs(trailingOnly = TRUE)
if (length(args) != 1L) stop("usage: Rscript mixed-drift.R validation_directory")
base <- dirname(args[1L])
source(file.path(base, "group_sequential_weighted_logrank", "oracle.R"))
source(file.path(base, "group_sequential_maxcombo", "oracle.R"))

# The source's deterministic Miwa reference truncates the lower limit at -11.
# An upper limit below that point makes the retained rectangle empty.
miwa_probability <- max_probability
max_probability <- function(limit, active, correlation, mean) {
    upper <- limit[active] - mean
    if (any(upper <= -11)) return(0)
    miwa_probability(limit, active, correlation, mean)
}

evaluate <- function(name, active, convention, ratios, times, target, multiples) {
    two_looks <- length(times) > 1L
    upper <- if (two_looks) c(Inf, 2.2) else 2.2
    lower <- if (two_looks) c(-2.2, -Inf) else -Inf
    settings <- list(control_hazards = c(.07, .09), hazard_durations = 4, accrual_rates = 15,
                     accrual_durations = 12, control_dropout = c(0, 0), allocation_ratio = 1,
                     weights = list(c(0, 0), c(0, 1)), active = active, analysis_times = times,
                     hazard_ratios = ratios, upper = upper, lower = lower)
    projection <- project_combination(settings)
    enrollment <- tail(projection$n, 1)

    probabilities <- function(multiplier) {
        scaled <- projection
        for (name in setdiff(names(projection), "time")) scaled[[name]] <- scaled[[name]] * multiplier
        settings$accrual_rates <- 15 * multiplier
        independent_crossings(settings, scaled, convention)$alternative
    }
    efficacy <- function(multiplier) sum(probabilities(multiplier)$upper)
    difference <- function(multiplier) efficacy(multiplier) - target
    if (two_looks) {
        peak <- optimize(efficacy, c(.25, 30), maximum = TRUE, tol = 1e-9)
        search <- peak$maximum
        last <- uniroot(difference, c(search, 100), tol = 1e-10)$root
        peak_power <- peak$objective
        stopifnot(1 - probabilities(100)$lower[1] < target)
    } else {
        search <- 100
        last <- peak_power <- NA_real_
    }
    first <- uniroot(difference, c(1e-6, search), tol = 1e-10)$root
    integer <- lapply(multiples, function(multiple) {
        unit <- multiple / enrollment
        for (index in seq_len(ceiling(100 / unit))) {
            achieved <- efficacy(index * unit)
            if (achieved >= target) {
                return(list(multiple = multiple, enrollment = multiple * index, power = achieved))
            }
        }
        list(multiple = multiple, enrollment = NA, power = NA)
    })
    list(id = name, active = active, convention = convention, ratios = ratios, times = I(times), target = target,
         first = first, last = last, peak_power = peak_power, probe = efficacy(100), integer = integer)
}

cases <- list(
    evaluate("switch_weights", list(c(TRUE, FALSE), c(FALSE, TRUE)), "separate",
             c(1.5, .4), c(3, 25), .9, c(10, 900)),
    evaluate("two_weights_each_look", list(c(TRUE, TRUE), c(TRUE, TRUE)), "gsdesign2",
             c(1.5, .4), c(3, 25), .9, c(25, 1000)),
    evaluate("opposite_signs_same_look", list(c(TRUE, TRUE)), "separate",
             c(2, .4), 15, .8, 100)
)
cat(jsonlite::toJSON(list(cases = cases), auto_unbox = TRUE, digits = 17, pretty = TRUE, na = "null"),
    "\n", sep = "")
