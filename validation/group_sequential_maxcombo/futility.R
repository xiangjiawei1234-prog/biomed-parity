args <- commandArgs(trailingOnly = TRUE)
if (length(args) != 1L) stop("usage: Rscript futility.R validation_directory")
source(file.path(args[1L], "..", "group_sequential_weighted_logrank", "oracle.R"))
source(file.path(args[1L], "oracle.R"))

evaluate <- function(id, hypothesis, binding, enabled, fixed) {
    settings <- list(control_hazards = c(.07, .09), hazard_durations = 4, accrual_rates = 15,
                     accrual_durations = 12, control_dropout = c(0, 0), allocation_ratio = 1,
                     weights = list(c(0, 0), c(0, 1)), active = list(c(TRUE, FALSE), c(TRUE, TRUE)),
                     analysis_times = c(12, 26), hazard_ratios = c(.95, .62), binding = binding)
    projection <- project_combination(settings)
    null_fraction <- min(projection$null_information[1, ] / projection$null_information[2, ])
    alpha <- diff(c(0, gsDesign::sfHSD(.025, c(null_fraction, 1), -4)$spend))
    beta <- numeric(2)
    beta[enabled] <- diff(c(0, gsDesign::sfHSD(.16, c(.4, 1)[enabled], -1)$spend))
    settings$upper <- if (fixed) c(3.1, 2.3) else rep(Inf, 2)
    settings$lower <- rep(-Inf, 2)
    for (look in seq_len(2)) {
        if (!fixed) {
            efficacy_error <- function(z) {
                active <- settings
                active$upper[look] <- z
                if (!binding) active$lower[] <- -Inf
                independent_crossings(active, projection)$null$upper[look] - alpha[look]
            }
            settings$upper[look] <- uniroot(efficacy_error, c(-8, 8), tol = 1e-10)$root
        }
        if (beta[look] > 0) {
            futility_error <- function(z) {
                active <- settings
                active$lower[look] <- z
                independent_crossings(active, projection)[[hypothesis]]$lower[look] - beta[look]
            }
            settings$lower[look] <- min(settings$upper[look], uniroot(futility_error, c(-8, 8), tol = 1e-10)$root)
        }
    }
    result <- list(id = id, hypothesis = hypothesis, binding = binding, enabled = enabled, fixed = fixed,
                   operating = independent_crossings(settings, projection), lower_spend = beta)
    if (!fixed) {
        power <- function(multiplier) {
            scaled <- projection
            for (column in setdiff(names(scaled), "time")) scaled[[column]] <- scaled[[column]] * multiplier
            trial <- settings
            # Final futility follows final efficacy, so has no effect on power.
            trial$lower[2] <- -Inf
            if (hypothesis == "alternative") {
                drift <- -scaled$mean_score[1,1] / sqrt(scaled$information[1,1])
                trial$lower[1] <- min(trial$upper[1], drift + qnorm(beta[1]))
                if (binding) {
                    gap <- function(z) {
                        trial$upper[2] <- z
                        independent_crossings(trial, scaled)$null$upper[2] - alpha[2]
                    }
                    trial$upper[2] <- uniroot(gap, c(0, 5), tol=1e-9)$root
                }
            }
            sum(independent_crossings(trial, scaled)$alternative$upper)
        }
        factor <- uniroot(function(multiplier) power(multiplier) - .7, c(.01, 8), tol = 1e-10)$root
        base_n <- as.numeric(tail(projection$n, 1))
        enrollment <- 10 * ceiling(factor * base_n / 10)
        result$sizing <- list(multiplier = factor, enrollment = enrollment, power = power(enrollment / base_n))
    }
    result
}

cases <- list(
    evaluate("alternative_nonbinding", "alternative", FALSE, c(TRUE, TRUE), FALSE),
    evaluate("alternative_binding", "alternative", TRUE, c(TRUE, TRUE), FALSE),
    evaluate("null_binding", "null", TRUE, c(TRUE, TRUE), FALSE),
    evaluate("disabled_first_look", "alternative", FALSE, c(FALSE, TRUE), TRUE)
)

# One active ordinary log-rank statistic per look, with early harm.
mixed <- function(wlr=FALSE, reverse=FALSE) {
    spec <- list(control_hazards=c(.07,.09), hazard_durations=4, accrual_rates=15,
                 accrual_durations=12, control_dropout=c(0,0), allocation_ratio=1,
                 weights=list(c(0,0), c(0,1)), active=list(c(TRUE,FALSE),c(TRUE,FALSE)),
                 analysis_times=c(3,26), hazard_ratios=c(1.15,.56))
    if (reverse) spec$hazard_ratios <- c(.5,1.7)
    info <- project_combination(spec)
    drift <- -info$mean_score[,1] / sqrt(diag(info$covariance))
    if (wlr) drift <- drift * as.numeric(info$n) / 180
    stopifnot((drift[1] > 0) == reverse, drift[1]*drift[2] < 0)
    corr <- cov2cor(info$covariance)[1,2]
    lower <- qnorm(gsDesign::sfHSD(.16,.4,-1)$spend)
    power <- function(s) {
        upper <- c(3.1,if (reverse) 1.96 else 2.3) - sqrt(s) * drift
        f <- function(x) dnorm(x)*pnorm((corr*x-upper[2])/sqrt(1-corr^2))
        pnorm(-upper[1])+integrate(f,lower,upper[1],rel.tol=1e-12)$value
    }
    if (reverse) {
        # A low target stresses two crossings on a small grid.
        grid <- seq(10,500,10)
        values <- vapply(grid/180,power,0.0)
        crossings <- which(diff(values >= .01)!=0)
        stopifnot(length(crossings)==2L)
        return(list(n=grid,power=values,crossings=grid[crossings]))
    }
    root <- uniroot(function(s) power(s)-.7,c(0,30),tol=1e-12)$root
    n <- ceiling(root*180/10)*10
    list(multiplier=root, enrollment=n, power=power(n/180), lower=lower+sqrt(n/180)*drift[1])
}

tests <- data.frame(rho = 0, gamma = c(0, 0, 1), tau = -1, test = c(1, 1, 2),
                    analysis = c(1, 2, 2), analysis_time = c(12, 26, 26))
inputs <- list(enroll_rate = define_enroll_rate(duration = 12, rate = 15),
               fail_rate = define_fail_rate(duration = c(4, 100), fail_rate = c(.07, .09),
                                            hr = c(.95, .62), dropout_rate = 0),
               fh_test = tests, algorithm = mvtnorm::Miwa(steps = 256))
info <- do.call(gsDesign2:::gs_utility_combo, inputs)$info_all
by_test <- tapply(info$info0, info$test, function(x) x / max(x))
clock <- apply(do.call(rbind, by_test), 2, min)
set.seed(20261214)
package <- do.call(gs_power_combo, c(inputs, list(
    upper = gs_b, upar = c(3.1, 2.3), lower = gs_spending_combo,
    lpar = list(sf = gsDesign::sfHSD, total_spend = .16, param = -1, timing = c(.4, 1))
)))

cat(jsonlite::toJSON(list(cases = cases, mixed = mixed(), mixed_wlr = mixed(TRUE),
                          reverse = mixed(reverse=TRUE), package = list(clock = clock, bounds = package$bound)),
                     auto_unbox = TRUE, digits = 17, na = "string", pretty = TRUE),
    "\n", sep = "")
