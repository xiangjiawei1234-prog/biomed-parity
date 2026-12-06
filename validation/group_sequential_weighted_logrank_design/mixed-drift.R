args <- commandArgs(trailingOnly = TRUE)
if (length(args) != 1L) stop("usage: Rscript mixed-drift.R validation_directory")
source(file.path(args[1L], "..", "group_sequential_weighted_logrank", "oracle.R"))

evaluate <- function(ratios, target, multiples) {
    case <- list(control_hazards = c(.07, .09), hazard_durations = 4, accrual_rates = 15,
                 accrual_durations = 12, allocation_ratio = 1, hazard_ratios = ratios,
                 control_dropout = c(0, 0), analysis_times = c(3, 25), weight = list(method = "logrank"))
    moments <- independent_moments(case)
    rho <- sqrt(moments$info0[1] / moments$info0[2])
    drift <- moments$theta * sqrt(moments$info0)
    enrollment <- tail(moments$n, 1)

    efficacy <- function(multiplier) {
        shifted <- drift * sqrt(multiplier)
        integrate(function(z) dnorm(z) * pnorm((rho * z + shifted[2] - 2) / sqrt(1 - rho^2)),
                  lower = -2.2 - shifted[1], upper = Inf, rel.tol = 1e-12)$value
    }
    peak <- optimize(efficacy, interval = c(1, 80), maximum = TRUE, tol = 1e-10)
    difference <- function(multiplier) efficacy(multiplier) - target
    first <- uniroot(difference, interval = c(0, peak$maximum), tol = 1e-11)$root
    last <- uniroot(difference, interval = c(peak$maximum, 300), tol = 1e-11)$root
    # For this plan the first look has only futility. Once reaching the final
    # look is itself less likely than the target, further enrollment cannot help.
    reach_limit <- ((-2.2 - qnorm(target, lower.tail = FALSE)) / drift[1])^2
    integer <- lapply(multiples, function(multiple) {
        candidates <- multiple * seq_len(ceiling(reach_limit * enrollment / multiple))
        powers <- vapply(candidates / enrollment, efficacy, numeric(1))
        feasible <- which(powers >= target)
        list(multiple = multiple, enrollment = if (length(feasible)) candidates[feasible[1]] else NA,
             power = if (length(feasible)) powers[feasible[1]] else NA)
    })
    list(hazard_ratios = ratios, target = target, drift = drift, first = first, last = last,
         peak_power = peak$objective, probe_power = efficacy(100), integer = integer)
}

result <- list(cases = list(evaluate(c(1.5, .4), .9, c(6, 250)),
                            evaluate(c(2, .4), .868, c(4000, 5500)),
                            evaluate(c(2, .4), .8705, c(3800, 4000))))
cat(jsonlite::toJSON(result, auto_unbox = TRUE, digits = 17, pretty = TRUE, na = "null"), "\n", sep = "")
