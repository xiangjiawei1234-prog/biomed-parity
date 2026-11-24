# Independent risk-set moments and public single-look R comparisons.
args <- commandArgs(trailingOnly = TRUE)
if (length(args) != 1L) stop("usage: Rscript oracle.R cases.json")
cases <- jsonlite::read_json(args[1L], simplifyVector = FALSE)
v <- function(x) unlist(x, use.names = FALSE)

weight_functions <- function(definitions) lapply(definitions, function(item) {
    if (is.character(item)) {
        if (item == "custom") return(function(s) .35 + (1 - s)^2)
        if (item == "duplicate_custom") return(function(s) 2 * (.35 + (1 - s)^2))
        stop("unknown weight")
    }
    p <- v(item)
    function(s) s^p[1] * (1 - s)^p[2]
})

reference_counts <- function(frame, weights, timefix) {
    if ("entry" %in% names(frame)) {
        endpoints <- survival::Surv(frame$entry, frame$time, frame$event)
    } else {
        endpoints <- survival::Surv(frame$time, frame$event)
    }
    if (timefix) endpoints <- survival::aeqSurv(endpoints)
    if (attr(endpoints, "type") == "counting") {
        start <- endpoints[, 1L]
        stop <- endpoints[, 2L]
    } else {
        start <- rep(-Inf, nrow(endpoints))
        stop <- endpoints[, 1L]
    }
    committed <- endpoints[, ncol(endpoints)] == 1
    pooled <- survival::survfit(endpoints ~ 1, timefix = FALSE)
    event_times <- sort(unique(stop[committed]))
    arm_moments <- vapply(event_times, function(t) {
        exposed <- start < t & t <= stop
        failures <- committed & stop == t
        n <- sum(exposed)
        nt <- sum(exposed & frame$group == 1)
        d <- sum(failures)
        dt <- sum(failures & frame$group == 1)
        c(obs = dt, exp = d * nt / n, var = if (n > 1) d * nt * (n-nt) * (n-d) / n^2 / (n-1) else 0)
    }, numeric(3))
    previous <- c(1, pooled$surv)[1L + findInterval(event_times, pooled$time, left.open = TRUE)]
    wt <- t(matrix(vapply(weights, function(f) f(previous), numeric(length(event_times))),
                   nrow = length(event_times), ncol = length(weights)))
    list(observed = drop(wt %*% arm_moments[1L, ]), expected = drop(wt %*% arm_moments[2L, ]),
         covariance = (wt * rep(arm_moments[3L, ], each = nrow(wt))) %*% t(wt))
}

joint_tail <- function(z, correlation, two_sided) {
    n <- nrow(correlation)
    if (n == 1L) return(pnorm(-z) * if (two_sided) 2 else 1)
    lower <- rep(if (two_sided) -z else -Inf, n)
    upper <- rep(z, n)
    algorithm <- if (min(eigen(correlation, symmetric = TRUE, only.values = TRUE)$values) > 1e-10)
        mvtnorm::Miwa(steps = 512) else mvtnorm::GenzBretz(maxpts = 3e6, abseps = 2e-8)
    if (inherits(algorithm, "Miwa") && !two_sided) lower <- rep(-12, n)
    1 - as.numeric(mvtnorm::pmvnorm(lower = lower, upper = upper, corr = correlation,
                                     seed = 671L, algorithm = algorithm))
}

independent <- function(frame, rules, case) {
    if (is.null(frame$stratum)) frame$stratum <- "one"
    timefix <- if (!is.null(case$timefix)) case$timefix else TRUE
    estimates <- lapply(split(frame, frame$stratum), reference_counts, rules, timefix)
    combined <- Reduce(function(x, y) Map("+", x, y), estimates)
    combined$score <- combined$expected - combined$observed
    combined$correlation <- cov2cor(combined$covariance)
    combined$z <- combined$score / sqrt(diag(combined$covariance))
    mode <- case$alternative
    direction <- switch(mode, greater = combined$z, less = -combined$z, "two-sided" = abs(combined$z))
    combined$component_pvalues <- pnorm(-direction) * if (mode == "two-sided") 2 else 1
    combined$statistic <- max(direction)
    prob <- function(z) joint_tail(z, combined$correlation, mode == "two-sided")
    combined$pvalue <- prob(combined$statistic)
    combined$critical_value <- uniroot(function(z) prob(z) - case$alpha, c(1, 6), tol = 1e-8)$root
    for (name in c("observed", "expected", "score", "z", "component_pvalues")) combined[[name]] <- I(combined[[name]])
    combined
}

public_maxcombo <- function(frame, rules, case) {
    n <- nrow(frame)
    calendar <- if (is.null(case$calendar_entry)) rep(0, n) else v(case$calendar_entry)
    # The public package uses a calendar origin per subject and the absolute
    # event/censor date. It measures follow-up relative to that origin.
    treatment <- if (case$alternative == "less") 1 - frame$group else frame$group
    data <- data.frame(id = seq_len(n), treated = treatment, Atime = calendar,
                       Btime = frame$time + calendar, Bobserved = as.logical(frame$event),
                       Ctime = frame$time + calendar, Cobserved = !as.logical(frame$event))
    package_statistic <- function(w) maxcombo::oogetdoublemaxcomboteststatistic(data, w)
    set.seed(637L)
    stat <- package_statistic(rules)
    p <- maxcombo::oogetdoublemaxcombotestpvalue(data, rules)
    cutoff <- maxcombo::oogetdoublemaxcombocutoff(data, rules, oodoublealpha = case$alpha)
    list(statistic = stat, pvalue = p, critical_value = cutoff,
         z = I(vapply(rules, function(rule) package_statistic(list(rule)), numeric(1))))
}

public_simtrial <- function(frame, case) {
    data <- data.frame(tte = frame$time, event = frame$event,
                       treatment = ifelse(frame$group == 1, "experimental", "control"),
                       stratum = if (is.null(frame$stratum)) "one" else frame$stratum)
    p <- do.call(rbind, lapply(case$weights, v))
    set.seed(664L)
    fit <- simtrial::maxcombo(data, rho = p[, 1L], gamma = p[, 2L], return_variance = TRUE)
    list(z = I(-fit$z), covariance = unname(as.matrix(fit$var)), pvalue = fit$p_value)
}

results <- lapply(cases, function(case) {
    groups <- if (is.null(case$group_order)) sort(unique(v(case$group))) else v(case$group_order)
    frame <- data.frame(time = v(case$time), event = v(case$event), group = match(v(case$group), groups) - 1L)
    if (!is.null(case$strata)) frame$stratum <- v(case$strata)
    if (!is.null(case$entry)) frame$entry <- v(case$entry)
    rules <- weight_functions(case$weights)
    result <- list(id = case$id, independent = independent(frame, rules, case))
    if (isTRUE(case$public_maxcombo) && requireNamespace("maxcombo", quietly = TRUE))
        result$maxcombo <- public_maxcombo(frame, rules, case)
    if (isTRUE(case$public_simtrial) && requireNamespace("simtrial", quietly = TRUE))
        result$simtrial <- public_simtrial(frame, case)
    if (isTRUE(case$near_ties)) {
        case$timefix <- FALSE
        result$unrounded <- independent(frame, rules, case)
    }
    result
})
version <- function(p) if (requireNamespace(p, quietly = TRUE)) as.character(packageVersion(p)) else NULL
out <- list(R = as.character(getRversion()), survival = version("survival"), mvtnorm = version("mvtnorm"),
            maxcombo = version("maxcombo"), simtrial = version("simtrial"), cases = results)
cat(jsonlite::toJSON(out, auto_unbox = TRUE, digits = 17, pretty = TRUE, na = "string"), "\n", sep = "")
