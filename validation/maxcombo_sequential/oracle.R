# Risk sets from survival::survfit and an independent joint Gaussian calculation.
args <- commandArgs(trailingOnly = TRUE)
if (length(args) != 1L) stop("usage: Rscript oracle.R cases.json")
cases <- jsonlite::read_json(args[[1L]], simplifyVector = FALSE)
values <- function(x) unlist(x, use.names = FALSE)

weight_functions <- function(definitions) lapply(definitions, function(power) {
    p <- values(power)
    function(s) s^p[1L] * (1 - s)^p[2L]
})

make_frame <- function(case) {
    frame <- data.frame(id = seq_along(case$time), elapsed = values(case$time),
                        event = as.logical(values(case$event)), treated = values(case$group),
                        enrollment = values(case$calendar_entry))
    frame$start <- if (is.null(case$entry)) rep(-Inf, nrow(frame)) else values(case$entry)
    frame$stratum <- if (is.null(case$strata)) rep(0L, nrow(frame)) else values(case$strata)
    frame
}

cut_frame <- function(frame, look, delayed) {
    available <- look - frame$enrollment
    alive_tab <- if (delayed) available > frame$start else available >= 0
    out <- frame[alive_tab, ]
    out$time <- pmin(out$elapsed, available[alive_tab])
    out$seen_event <- out$event & out$elapsed <= available[alive_tab]
    out
}

measure <- function(frame, rules, delayed) {
    endpoint <- if (delayed) survival::Surv(frame$start, frame$time, frame$seen_event)
                else survival::Surv(frame$time, frame$seen_event)
    pooled <- survival::survfit(endpoint ~ 1)
    failures <- sort(unique(frame$time[frame$seen_event]))
    values_before <- function(t) c(1, pooled$surv)[findInterval(t, pooled$time, left.open = TRUE) + 1L]
    k <- length(rules)
    at_ages <- function(t) {
        previous <- values_before(t)
        t(matrix(vapply(rules, function(f) f(previous), numeric(length(t))),
                 nrow = length(t), ncol = k))
    }
    quantities <- vapply(failures, function(t) {
        exposure <- frame$start < t & frame$time >= t
        incidence <- frame$seen_event & frame$time == t
        n <- sum(exposure)
        h <- sum(exposure & frame$treated == 1)
        d <- sum(incidence)
        variance <- if (n > 1L) d * (n-d) * h * (n-h) / (n^2 * (n-1)) else 0
        c(observed = sum(incidence & frame$treated == 1), expected = d*h/n, variance = variance)
    }, numeric(3))
    weights <- at_ages(failures)
    list(ages = failures, predicted_weights = at_ages, weights = weights,
         variance = quantities[3L, ], observed = drop(weights %*% quantities[1L, ]),
         expected = drop(weights %*% quantities[2L, ]))
}

mvn_cdf <- function(correlation, limits) {
    if (any(limits == -Inf)) return(0)
    use <- is.finite(limits)
    limits <- limits[use]
    if (!length(limits)) return(1)
    if (length(limits) == 1L) return(pnorm(limits))
    correlation <- correlation[use, use, drop = FALSE]
    strictly_pd <- min(eigen(correlation, symmetric = TRUE, only.values = TRUE)$values) > 1e-10
    algorithm <- if (strictly_pd) mvtnorm::Miwa(steps = 512L)
                 else mvtnorm::GenzBretz(maxpts = 3e6, abseps = 1e-8)
    lower <- rep(if (strictly_pd) -12 else -Inf, length(limits))
    as.numeric(mvtnorm::pmvnorm(lower = lower, upper = limits, corr = correlation,
                                algorithm = algorithm, seed = 217L))
}

make_probabilities <- function(correlation, index, lower, upper, cumulative) {
    n <- max(index)
    cdf <- function(limits) mvn_cdf(correlation, limits[index])
    alive_cdf <- function(j, lower, upper, cutoff) {
        candidates <- which(is.finite(lower[seq_len(j-1L)]))
        sets <- list(integer(0))
        for (look in candidates) sets <- c(sets, lapply(sets, function(s) c(s, look)))
        limits <- c(upper[seq_len(j-1L)], cutoff, rep(Inf, n-j))
        sum(vapply(sets, function(set) {
            bound <- limits
            bound[set] <- lower[set]
            (-1)^length(set) * cdf(bound)
        }, numeric(1)))
    }
    available <- 1
    efficacy <- futility <- at_risk <- rep(0, n)
    if (is.null(upper)) {
        upper <- rep(Inf, n)
        increments <- diff(c(0, cumulative))
    } else increments <- NULL
    for (j in seq_len(n)) {
        if (!is.null(increments) && increments[j] > 0) {
            root <- function(z) available - alive_cdf(j, lower, upper, z) - increments[j]
            upper[j] <- uniroot(root, c(-8, 8), tol = 1e-9)$root
        }
        surviving_efficacy <- alive_cdf(j, lower, upper, upper[j])
        futility[j] <- alive_cdf(j, lower, upper, lower[j])
        efficacy[j] <- available - surviving_efficacy
        available <- surviving_efficacy - futility[j]
        at_risk[j] <- available
    }
    list(upper = upper, efficacy = efficacy, futility = futility, continuation = at_risk)
}

public_comparison <- function(frames, weights, conditional) {
    columns <- lapply(frames, function(frame) {
        data.frame(id = frame$id, treated = frame$treated, Atime = frame$enrollment,
                   Btime = frame$enrollment + frame$time, Bobserved = frame$seen_event,
                   Ctime = frame$enrollment + frame$time, Cobserved = !frame$seen_event)
    })
    if (is.null(conditional)) stop("direct package fixture needs conditional alpha")
    ns <- asNamespace("maxcombo")
    # Capture the real call's covariance after all public data transformations.
    capture <- quote(assign(".sequential_maxcombo_covariance", oomatrixdoublesigma, envir = .GlobalEnv))
    invisible(suppressMessages(trace("oogetdoublecutoff", tracer = capture, where = ns, print = FALSE)))
    on.exit({
        invisible(suppressMessages(untrace("oogetdoublecutoff", where = ns)))
        rm(".sequential_maxcombo_covariance", envir = .GlobalEnv)
    })
    set.seed(735L)
    scores <- mapply(maxcombo::oogetdoublemaxcomboteststatistic, columns, weights)
    upper <- numeric(length(frames))
    for (j in seq_along(frames)) {
        upper[j] <- maxcombo::oogetdoublemaxcombocutoffgroupsequential(
            columns[seq_len(j)], weights[seq_len(j)], upper[seq_len(j-1L)],
            conditional[j], oointnrep = 250000L, oointnmaxiter = 40L,
            oodoublefscaletolerance = if (j == 1L) 1e-9 else 5e-6
        )
    }
    list(statistic = I(scores), upper = I(upper),
         correlation = get(".sequential_maxcombo_covariance", envir = .GlobalEnv))
}

verify_case <- function(case) {
    rule <- weight_functions(case$weights)
    k <- length(rule)
    look_times <- values(case$analysis_times)
    n <- length(look_times)
    frame <- make_frame(case)
    delayed <- !is.null(case$entry)
    frames <- lapply(look_times, function(t) cut_frame(frame, t, delayed))
    records <- lapply(frames, function(table) {
        split <- split(table, table$stratum)
        lapply(Filter(function(x) any(x$seen_event), split), measure, rule, delayed)
    })
    active <- if (is.null(case$active)) matrix(TRUE, n, k) else do.call(rbind, lapply(case$active, values))
    combos <- which(t(active), arr.ind = TRUE)
    covariance <- matrix(0, nrow(combos), nrow(combos))
    for (row in seq_len(nrow(combos))) {
        a <- combos[row, "col"]
        i <- combos[row, "row"]
        for (column in seq.int(row, nrow(combos))) {
            b <- combos[column, "col"]
            j <- combos[column, "row"]
            across_strata <- vapply(names(records[[a]]), function(name) {
                left <- records[[a]][[name]]
                right <- records[[b]][[name]]
                later <- right$predicted_weights(left$ages)[j, ]
                sum(left$weights[i, ] * later * left$variance)
            }, numeric(1))
            covariance[row, column] <- covariance[column, row] <- sum(across_strata)
        }
    }
    correlation <- cov2cor(covariance)
    sums <- function(name) do.call(rbind, lapply(records, function(look) {
        Reduce("+", lapply(look, function(step) step[[name]]), init = numeric(k))
    }))
    observed <- sums("observed")
    expected <- sums("expected")
    score <- expected - observed
    z <- matrix(NA_real_, n, k)
    tmp <- t(z)
    tmp[t(active)] <- t(score)[t(active)] / sqrt(diag(covariance))
    z <- t(tmp)
    signed <- if (is.null(case$alternative) || case$alternative == "greater") z else -z
    statistic <- apply(signed, 1, max, na.rm = TRUE)
    index <- combos[, "col"]
    nominal <- vapply(seq_len(n), function(j) {
        select <- index == j
        1 - mvn_cdf(correlation[select, select, drop = FALSE], rep(statistic[j], sum(select)))
    }, numeric(1))
    lower <- if (is.null(case$lower_boundaries)) rep(-Inf, n) else values(case$lower_boundaries)
    calibration_lower <- if (isTRUE(case$binding)) lower else rep(-Inf, n)
    upper <- values(case$upper_boundaries)
    cumulative <- values(case$cumulative_alpha)
    conditional <- values(case$conditional_alpha)
    if (!is.null(conditional)) cumulative <- 1 - cumprod(1 - conditional)
    calibration <- make_probabilities(correlation, index, calibration_lower, upper, cumulative)
    result <- make_probabilities(correlation, index, lower, calibration$upper, NULL)
    crossed <- which(statistic >= result$upper | statistic <= lower)
    first <- if (length(crossed)) crossed[1L] else NULL
    reason <- if (length(first)) if (statistic[first] >= result$upper[first]) "efficacy" else "futility" else NULL
    output <- list(id = case$id, risk_rows = I(lengths(lapply(frames, function(x) x$id))),
                   observed_events = I(vapply(frames, function(x) sum(x$seen_event), integer(1))),
                   observed = observed, expected = expected, score = score, covariance = covariance,
                   correlation = correlation, z = z, statistic = I(statistic), nominal_pvalue = I(nominal),
                   upper_boundaries = I(result$upper), null_efficacy = I(result$efficacy),
                   null_futility = I(result$futility), null_continuing = I(result$continuation),
                   calibration_efficacy = I(calibration$efficacy),
                   first_crossing = if (length(first)) first-1L else NULL, stop_reason = reason)
    if (isTRUE(case$public) && requireNamespace("maxcombo", quietly = TRUE)) {
        output$public <- public_comparison(frames, lapply(seq_len(n), function(j) rule[active[j, ]]), conditional)
        public_actual <- make_probabilities(output$public$correlation, index, rep(-Inf, n), output$public$upper, NULL)
        available <- c(1, head(public_actual$continuation, -1L))
        output$public$conditional_probability <- I(public_actual$efficacy / available)
        output$public$unconditional_probability <- I(public_actual$efficacy)
    }
    output
}

version <- function(p) if (requireNamespace(p, quietly = TRUE)) as.character(packageVersion(p)) else NULL
output <- list(R = as.character(getRversion()), survival = version("survival"), mvtnorm = version("mvtnorm"),
               maxcombo = version("maxcombo"), cases = lapply(cases, verify_case))
cat(jsonlite::toJSON(output, auto_unbox = TRUE, digits = 17, pretty = TRUE,
                     na = "string", null = "null"), "\n", sep = "")
