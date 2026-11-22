# Direct flexsurv 2.4.0 and independent integration of relative survival.
suppressPackageStartupMessages(library(flexsurv))

args <- commandArgs(trailingOnly = TRUE)
cfg <- jsonlite::read_json(args[[1L]])
training <- jsonlite::read_json(args[[2L]])[[1L]]
num <- function(x) as.numeric(unlist(x))
vector <- function(values, missing) {
    vapply(values, function(x) if (is.null(x)) missing else as.numeric(x), numeric(1))
}
knots <- num(training$knots)
data <- data.frame(
    entry = num(training$entry), time = num(training$left),
    event = is.finite(vector(training$right, Inf)), x = num(training$design),
    z = num(training$ancillary), weight = num(training$weights),
    background = vector(training$background, 0)
)
fit <- flexsurvspline(
    Surv(entry, time, event) ~ x, data = data, anc = list(gamma1 = ~z),
    knots = knots[-c(1, length(knots))], bknots = knots[c(1, length(knots))],
    scale = training$scale, timescale = training$timescale, weights = weight,
    inits = num(training$initial), bhazard = background,
    control = list(reltol = 1e-14, maxit = 5000, ndeps = rep(1e-5, length(training$initial)))
)
ages <- num(cfg$age_breakpoints)
years <- num(cfg$calendar_breakpoints)
labels <- c("a", "b")
table <- array(NA_real_, c(length(ages), length(years), length(labels)),
               dimnames = list(age = as.character(ages), year = as.character(years), strata = labels))
for (i in seq_along(ages)) for (j in seq_along(years)) table[i, j, ] <- num(cfg$hazards[[i]][[j]])
attr(table, "cutpoints") <- list(ages, years, NULL)
attr(table, "dimid") <- names(dimnames(table))
attr(table, "type") <- c(2L, 2L, 1L)
class(table) <- "ratetable"
stopifnot(survival::is.ratetable(table))

population <- data.frame(
    x = 0, z = num(cfg$ancillary), age = num(cfg$age), year = num(cfg$calendar),
    strata = labels[num(cfg$strata) + 1]
)
population[["(weights)"]] <- num(cfg$weights)
# The all-cause RMST / quantile integrand in flexsurv 2.4.0 reads a separate column.
population$weights <- population[["(weights)"]]
times <- num(cfg$times)
quantiles <- num(cfg$probabilities)
scenarios <- lapply(num(cfg$scenario_x), function(value) list(x = value))
direct <- list()
for (measure in c("survival", "hazard", "rmst", "quantile")) {
    infer <- measure %in% c("survival", "hazard")
    value <- standsurv(
        fit, newdata = population, at = scenarios, type = measure, t = times,
        ratetable = table, rmap = list(age = age, year = year, strata = strata),
        scale.ratetable = 1, n.gauss.quad = 250, quantiles = quantiles,
        interval = c(1e-7, 100), contrast = "difference", se = infer, ci = infer,
        trans = "none", trans.contrast = "none"
    )
    direct[[measure]] <- list(first = value$at1, second = value$at2, contrast = value$contrast2_1,
                              inference = if (infer) as.list(value[grep("(se|lci|uci)$", names(value))]) else NULL)
}
expected_surv <- function(population, t) {
    unname(survexp(followup ~ 1, data = transform(population, followup = t),
                   ratetable = table, method = "individual.s"))
}
expected_cumhaz <- function(population, t) {
    unname(survexp(followup ~ 1, data = transform(population, followup = t),
                   ratetable = table, method = "individual.h"))
}
individual_exact <- function(profile, t) {
    age_shifts <- ages - profile$age
    year_shifts <- years - profile$year
    start <- c(0, age_shifts, year_shifts)
    breaks <- sort(unique(start[start >= 0 & start < t]))
    row <- pmax(1L, findInterval(breaks, age_shifts))
    col <- pmax(1L, findInterval(breaks, year_shifts))
    hazard <- table[cbind(row, col, match(profile$strata, labels))]
    exp(-sum(diff(c(breaks, t)) * hazard))
}
hazard_at <- function(time, cohort) {
    i <- pmax(1L, findInterval(0, ages - cohort$age - time))
    j <- pmax(1L, findInterval(0, years - cohort$year - time))
    table[i, j, match(cohort$strata, labels)]
}
population_survival <- sapply(times, function(t) expected_surv(population, t))
exact_background <- sapply(times, function(t) {
    vapply(seq_len(nrow(population)), function(i) hazard_at(t, population[i, ]), numeric(1))
})
forward_background <- sapply(times, function(t) {
    (expected_cumhaz(population, t + 0.001) - expected_cumhaz(population, t)) / 0.001
})
delta <- function(measure, method, background) {
    predict_at <- function(theta, x) {
        gamma <- matrix(theta[seq_along(knots)], nrow(population), length(knots), byrow = TRUE)
        gamma[, 1] <- gamma[, 1] + theta[length(knots) + 1] * x
        gamma[, 2] <- gamma[, 2] + theta[length(knots) + 2] * population$z
        rows <- matrix(knots, nrow(population), length(knots), byrow = TRUE)
        weights <- population[["(weights)"]]
        vapply(seq_along(times), function(j) {
            time_profile <- rep(times[j], nrow(population))
            net <- psurvspline(time_profile, gamma = gamma, knots = rows,
                              scale = training$scale, lower.tail = FALSE)
            all_survival <- net * population_survival[, j]
            if (measure == "survival") return(weighted.mean(all_survival, weights))
            excess <- hsurvspline(time_profile, gamma = gamma, knots = rows, scale = training$scale)
            weighted.mean(excess + background[, j], all_survival * weights)
        }, numeric(1))
    }
    theta <- unname(fit$res[, "est"])
    first <- function(beta) predict_at(beta, cfg$scenario_x[[1]])
    second <- function(beta) predict_at(beta, cfg$scenario_x[[2]])
    contrast <- function(beta) second(beta) - first(beta)
    out <- lapply(list(first = first, second = second, contrast = contrast), function(f) {
        gradient <- numDeriv::jacobian(f, theta, method = method)
        se <- sqrt(rowSums((gradient %*% vcov(fit)) * gradient))
        point <- f(theta)
        list(se = se, lci = point - qnorm(.975) * se, uci = point + qnorm(.975) * se)
    })
    out
}
exact <- function(value) {
    cohort <- transform(population, x = value)
    coef <- unname(fit$res[, "est"])
    gamma <- matrix(coef[seq_along(knots)], nrow(cohort), length(knots), byrow = TRUE)
    gamma[, 1] <- gamma[, 1] + coef[length(knots) + 1L] * value
    gamma[, 2] <- gamma[, 2] + coef[length(knots) + 2L] * cohort$z
    rows <- matrix(knots, nrow(cohort), length(knots), byrow = TRUE)
    survival_at <- function(t) {
        vapply(t, function(u) {
            if (u == 0) return(1)
            net <- psurvspline(rep(u, nrow(gamma)), gamma = gamma, knots = rows,
                              scale = training$scale, lower.tail = FALSE)
            expected <- expected_surv(cohort, u)
            exact_population <- vapply(seq_len(nrow(cohort)), function(i) individual_exact(cohort[i, ], u), numeric(1))
            stopifnot(max(abs(exact_population - expected)) < 5e-14)
            weighted.mean(net * expected, cohort[["(weights)"]])
        }, numeric(1))
    }
    all_hazard <- function(t) {
        t_profile <- rep(t, nrow(cohort))
        net <- psurvspline(t_profile, gamma = gamma, knots = rows,
                          scale = training$scale, lower.tail = FALSE)
        excess <- hsurvspline(t_profile, gamma = gamma, knots = rows, scale = training$scale)
        background <- expected_surv(cohort, t)
        background_rate <- vapply(seq_len(nrow(cohort)), function(i) hazard_at(t, cohort[i, ]), numeric(1))
        weighted.mean(excess + background_rate, cohort[["(weights)"]] * net * background)
    }
    rmst <- vapply(times, function(t) {
        breaks <- sort(unique(c(0, t, (outer(ages, cohort$age, "-")),
                                (outer(years, cohort$year, "-")), exp(knots))))
        breaks <- breaks[breaks >= 0 & breaks <= t]
        sum(vapply(seq_len(length(breaks) - 1L), function(i) {
            integrate(survival_at, breaks[i], breaks[i + 1L], rel.tol = 1e-10)$value
        }, numeric(1)))
    }, numeric(1))
    q <- vapply(quantiles, function(p) uniroot(function(t) survival_at(t) - (1 - p), c(0, 100), tol = 1e-11)$root, numeric(1))
    list(survival = survival_at(times), hazard = vapply(times, all_hazard, numeric(1)), rmst = rmst, quantile = q)
}
native_ref <- lapply(num(cfg$scenario_x), exact)
independent_delta <- setNames(lapply(c("survival", "hazard"), function(measure) {
    # The package uses a simple forward coefficient derivative and a forward
    # mortality increment. Reproduce both to check the source of the discrepancy.
    simple <- delta(measure, "simple", forward_background)
    for (pair in list(c("first", "at1"), c("second", "at2"), c("contrast", "contrast2_1"))) {
        for (stat in c("se", "lci", "uci")) {
            from_public <- direct[[measure]]$inference[[paste(pair[2], stat, sep = "_")]]
            stopifnot(max(abs(from_public - simple[[pair[1]]][[stat]])) < 2e-9)
        }
    }
    delta(measure, "Richardson", exact_background)
}), c("survival", "hazard"))
result <- list(r = as.character(getRversion()), flexsurv = as.character(packageVersion("flexsurv")),
               coefficients = unname(fit$res[, "est"]), covariance = unname(vcov(fit)),
               public = direct, independent = native_ref, independent_delta = independent_delta)
cat(jsonlite::toJSON(result, auto_unbox = TRUE, digits = NA, pretty = TRUE), "\n", sep = "")
