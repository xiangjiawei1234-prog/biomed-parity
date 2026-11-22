suppressPackageStartupMessages(library(gsDesign2))

design_inputs <- function(case) {
    options <- case$weight
    weight <- switch(options$method,
                     logrank = "logrank",
                     fh = list(method = "fh", param = list(rho = options$survival_power,
                                                           gamma = options$failure_power)),
                     mb = list(method = "mb", param = list(w_max = options$maximum,
                                                           tau = options$truncation_age)))
    list(enroll_rate = define_enroll_rate(duration = unlist(case$accrual_durations),
                                         rate = unlist(case$accrual_rates)),
         fail_rate = define_fail_rate(duration = c(unlist(case$hazard_durations), 2000),
                                     fail_rate = unlist(case$control_hazards),
                                     hr = unlist(case$hazard_ratios),
                                     dropout_rate = unlist(case$control_dropout)),
         ratio = case$allocation_ratio, analysis_time = unlist(case$analysis_times),
         event = unlist(case$event_targets), weight = weight)
}

reference_power <- function(inputs, case) {
    settings <- case$power
    upper <- if (is.null(settings$upper)) {
        spending <- if (identical(settings$spending, "ldof")) {
            list(sf = gsDesign::sfLDOF, total_spend = .025, param = 1)
        } else list(sf = gsDesign::sfHSD, total_spend = .025, param = -4)
        list(upper = gs_spending_bound, upar = spending)
    } else list(upper = gs_b, upar = as.numeric(unlist(settings$upper)))
    number_of_looks <- max(length(inputs$analysis_time), length(inputs$event))
    lower <- if (is.null(settings$lower)) rep(-Inf, number_of_looks) else as.numeric(unlist(settings$lower))
    scale <- switch(settings$scale, null = "h0_info", alternative = "h1_info")
    result <- do.call(gs_power_wlr, c(inputs, upper, list(lower = gs_b, lpar = lower,
                                                         info_scale = scale, binding = isTRUE(settings$binding))))
    n <- nrow(result$analysis)
    unpack <- function(side, off) {
        rows <- result$bounds[result$bounds$bound == side, ]
        z <- rep(off, n)
        z[rows$analysis] <- rows$z
        take <- function(field) {
            out <- rep(0, n)
            out[rows$analysis] <- rows[[field]]
            cummax(out)
        }
        list(z = I(z), null = I(take("probability0")), alternative = I(take("probability")))
    }
    list(upper = unpack("upper", Inf), lower = unpack("lower", -Inf))
}

independent_moments <- function(case) {
    control <- unlist(case$control_hazards)
    experimental <- control * unlist(case$hazard_ratios)
    allocation <- c(1, case$allocation_ratio) / (1 + case$allocation_ratio)
    pooled <- allocation[1] * control + allocation[2] * experimental
    failures <- rbind(control, experimental, pooled, pooled)
    control_loss <- rep_len(unlist(case$control_dropout), length(control))
    experimental_loss <- if (is.null(case$experimental_dropout)) control_loss else unlist(case$experimental_dropout)
    loss <- rbind(control_loss, experimental_loss)
    losses <- rbind(loss, loss)
    ends <- cumsum(unlist(case$hazard_durations))
    starts <- c(0, ends)
    durations <- unlist(case$accrual_durations)
    accrual_rates <- unlist(case$accrual_rates)
    accrual_starts <- c(0, head(cumsum(durations), -1))
    enrolled <- function(calendar)
        sum(accrual_rates * pmin(durations, pmax(calendar - accrual_starts, 0)))
    options <- case$weight
    survival <- function(age, hazards) {
        elapsed <- pmax(0, pmin(age, c(ends, Inf)) - starts)
        exp(-c(hazards %*% elapsed))
    }
    integrate_ages <- function(time, integrand) {
        breaks <- sort(unique(c(0, time, ends, time - cumsum(durations), options$truncation_age)))
        breaks <- breaks[breaks >= 0 & breaks <= time]
        sum(vapply(seq_len(length(breaks) - 1), function(i)
            integrate(Vectorize(integrand), breaks[i], breaks[i + 1], rel.tol = 1e-10, abs.tol = 1e-11)$value,
            0.0))
    }
    integrand <- function(age, time, measure) {
        period <- findInterval(age, ends) + 1
        risk <- survival(age, failures) * survival(age, losses) * enrolled(time - age)
        if (measure == 6) {
            return(sum(failures[1:2, period] * risk[1:2] * allocation))
        }
        weight_age <- if (is.null(options$truncation_age)) age else min(age, options$truncation_age)
        alive_for_weight <- survival(weight_age, failures)
        w <- function(surv) {
            switch(options$method,
                   logrank = 1,
                   fh = surv^options$survival_power * (1 - surv)^options$failure_power,
                   mb = min(options$maximum, 1 / surv))
        }
        summarize <- function(group, p) {
            at_risk <- risk[group] * p
            share <- at_risk / sum(at_risk)
            intensity <- failures[group, period] * at_risk
            weight <- w(sum(p * alive_for_weight[group]))
            c(weight * (intensity[2] - share[2] * sum(intensity)),
              weight^2 * prod(share) * sum(intensity),
              weight * prod(share) * sum(intensity))
        }
        alt <- summarize(1:2, allocation)
        null <- summarize(3:4, allocation)
        equal <- summarize(1:2, c(.5, .5))
        c(alt[1], alt[2], null[2], equal[1], equal[3])[measure]
    }
    events <- function(time) integrate_ages(time, function(age) integrand(age, time, 6))
    times <- unlist(case$analysis_times)
    targets <- unlist(case$event_targets)
    if (length(targets)) {
        if (!length(times)) times <- rep(0, length(targets))
        times <- mapply(function(time, target) {
            if (events(time) >= target) return(time)
            uniroot(function(calendar) events(calendar) - target, c(time, 1000), tol = 1e-10)$root
        }, times, targets)
    }
    weighted <- function(time) {
        moments <- vapply(1:5, function(j) integrate_ages(time, function(age) integrand(age, time, j)), 0.0)
        n <- enrolled(time)
        delta <- moments[1] / enrolled(sum(durations))
        sigma2 <- moments[2] / n
        c(time = time, n = n, event = events(time), ahr = exp(moments[4] / moments[5]),
          delta = delta, sigma2 = sigma2, theta = -delta / sigma2, info = moments[2], info0 = moments[3])
    }
    as.data.frame(do.call(rbind, lapply(times, weighted)))
}

independent_power <- function(info, settings) {
    null <- if (settings$scale == "alternative") info$info else info$info0
    alternative <- if (settings$scale == "null") info$info0 else info$info
    n <- length(null)
    lower <- if (is.null(settings$lower)) rep(-Inf, n) else as.numeric(unlist(settings$lower))
    means <- info$theta * sqrt(alternative)
    correlation <- function(information)
        outer(information, information, function(i, j) sqrt(pmin(i, j) / pmax(i, j)))
    rectangle <- function(lo, hi, corr) {
        if (any(lo >= hi)) return(0)
        if (length(lo) == 1) return(pnorm(hi) - pnorm(lo))
        # Miwa uses deterministic integration for these small normal rectangles.
        lo <- pmax(lo, -12)
        hi <- pmin(hi, 12)
        if (any(lo >= hi)) return(0)
        as.numeric(mvtnorm::pmvnorm(lower = lo, upper = hi, corr = corr,
                                    algorithm = mvtnorm::Miwa(steps = 512)))
    }
    at_look <- function(k, lo, hi, corr, side) {
        prior <- seq_len(k - 1)
        current_low <- if (side == "upper") hi[k] else -Inf
        current_high <- if (side == "upper") Inf else lo[k]
        rectangle(c(lo[prior], current_low), c(hi[prior], current_high), corr[seq_len(k), seq_len(k)])
    }
    corr0 <- correlation(null)
    corr1 <- correlation(alternative)
    if (is.null(settings$upper)) {
        t <- null / tail(null, 1)
        alpha <- .025
        spend <- if (identical(settings$spending, "ldof")) 2 * pnorm(qnorm(alpha / 2) / sqrt(t)) else
            alpha * expm1(4 * t) / expm1(4)
        targets <- diff(c(0, spend))
        spending_lower <- if (isTRUE(settings$binding)) lower else rep(-Inf, n)
        upper <- rep(Inf, n)
        for (k in seq_len(n)) {
            upper[k] <- uniroot(function(bound) {
                candidate <- upper
                candidate[k] <- bound
                at_look(k, spending_lower, candidate, corr0, "upper") - targets[k]
            }, c(-8, 8), tol = 1e-11)$root
        }
    } else {
        upper <- as.numeric(unlist(settings$upper))
    }
    summarize <- function(side, bounds) {
        list(z = I(bounds),
             null = I(cumsum(vapply(seq_len(n), at_look, 0.0, lo = lower, hi = upper, corr = corr0, side = side))),
             alternative = I(cumsum(vapply(seq_len(n), at_look, 0.0, lo = lower - means, hi = upper - means,
                                             corr = corr1, side = side))))
    }
    list(upper = summarize("upper", upper), lower = summarize("lower", lower))
}

if (sys.nframe() == 0L) {
    args <- commandArgs(trailingOnly = TRUE)
    if (length(args) != 1L) stop("usage: Rscript oracle.R cases.json")
    cases <- jsonlite::read_json(args[1], simplifyVector = FALSE)
    results <- lapply(cases, function(case) {
        info <- independent_moments(case)
        result <- list(id = case$id, information = info)
        if (!is.null(case$power)) result$power <- independent_power(info, case$power)
        if (is.null(case$experimental_dropout)) {
            inputs <- design_inputs(case)
            result$gsDesign2 <- list(information = do.call(gs_info_wlr, inputs))
            if (!is.null(case$power)) result$gsDesign2$power <- reference_power(inputs, case)
        }
        result
    })
    cat(jsonlite::toJSON(list(R = as.character(getRversion()),
                              gsDesign2 = as.character(packageVersion("gsDesign2")),
                              npsurvSS = as.character(packageVersion("npsurvSS")),
                              mvtnorm = as.character(packageVersion("mvtnorm")), cases = results),
                         auto_unbox = TRUE, digits = 17, pretty = TRUE, na = "string"), "\n", sep = "")
}
