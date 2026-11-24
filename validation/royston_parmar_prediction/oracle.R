# Actual flexsurv output and independent profile-level conditioning on the same draws.
args <- commandArgs(trailingOnly = TRUE)
if (length(args) != 1L) stop("usage: Rscript oracle.R cases.json")
suppressPackageStartupMessages(library(flexsurv))
settings <- jsonlite::read_json(args[[1L]], simplifyVector = TRUE)
version <- packageVersion("flexsurv")
modern <- version >= "2.4.0"
B <- settings$draws
cl <- settings$confidence_level
tail <- (1 - cl) / 2
newdata <- data.frame(x = settings$design, z = settings$ancillary)

fit_case <- function(case) {
    set.seed(case$seed)
    n <- case$size
    i <- seq_len(n)
    x <- 0.65 * sin(i * .21) + (i %% 9 - 4) / 7
    z <- as.numeric(i %% 7 < 3)
    u <- runif(n)
    eta <- switch(case$id, hazard = log(-log1p(-u)), odds = qlogis(u), normal = qnorm(u))
    gamma0 <- if (case$id == "normal") -1.35 else -1.9
    event_time <- exp((eta - gamma0 - .32 * x) / (1.35 + .17 * z))
    censor_time <- 2 + 10 * runif(n)
    data <- data.frame(time = pmin(event_time, censor_time), status = event_time <= censor_time, x, z)
    flexsurvspline(
        Surv(time, status) ~ x, data = data, anc = list(gamma1 = ~ z),
        knots = settings$knots[2L], bknots = settings$knots[c(1L, 3L)],
        scale = case$id, inits = c(gamma0, 1.35, 0, .32, .17),
        control = list(reltol = 1e-13, ndeps = rep(1e-5, 5))
    )
}

reference <- function(coefficient, profile, scale, type, values, starts, legacy = FALSE) {
    gamma <- c(coefficient[1L] + profile$x * coefficient[4L],
               coefficient[2L] + profile$z * coefficient[5L], coefficient[3L])
    log_survival <- function(t) {
        psurvspline(t, gamma, knots = settings$knots, scale = scale, lower.tail = FALSE, log.p = TRUE)
    }
    vapply(seq_along(values), function(i) {
        t <- values[i]
        start <- starts[i]
        log_initial <- log_survival(start)
        if (type == "quantile") {
            target <- log_initial + log1p(-t)
            objective <- function(end) log_survival(end) - target
            upper <- max(1, 2 * start)
            while (objective(upper) > 0) upper <- 2 * upper
            return(uniroot(objective, c(start, upper), tol = 1e-12)$root)
        }
        if (t < start) return(as.numeric(type == "survival"))
        switch(type,
            survival = exp(log_survival(t) - log_initial),
            hazard = hsurvspline(t, gamma, knots = settings$knots, scale = scale) *
                if (legacy) exp(log_initial) else 1,
            cumhaz = log_initial - log_survival(t),
            rmst = if (t == start) 0 else integrate(function(u) exp(log_survival(u) - log_initial),
                start, t, rel.tol = 1e-11, abs.tol = 1e-12)$value
        )
    }, numeric(1))
}

stats <- function(point, draws) {
    cbind(est = point, lcl = apply(draws, 2, quantile, probs = tail),
          ucl = apply(draws, 2, quantile, probs = 1 - tail), se = apply(draws, 2, sd))
}

run_case <- function(case) {
    fit <- fit_case(case)
    stopifnot(identical(rownames(fit$res), c("gamma0", "gamma1", "gamma2", "x", "gamma1(z)")))
    point <- unname(fit$res[, "est"])
    boot_seed <- case$seed + 10000L
    set.seed(boot_seed)
    draws <- unname(attr(normboot.flexsurvreg(fit, B, raw = TRUE), "rawsim"))
    types <- c("survival", "hazard", "cumhaz", "rmst", "quantile")
    results <- setNames(lapply(types, function(type) {
        quantile <- type == "quantile"
        values <- if (quantile) settings$probabilities else settings$times
        shape <- c(B, nrow(newdata), length(values))
        simulated <- array(dim = shape)
        rows <- lapply(seq_len(nrow(newdata)), function(row) {
            profile <- newdata[row, , drop = FALSE]
            start <- if (quantile) settings$quantile_entries[row] else settings$entries[row, ]
            starts <- rep(start, length.out = length(values))
            independent <- function(coefficient, legacy = FALSE) {
                reference(coefficient, profile, case$id, type, values, starts, legacy)
            }
            sim <- t(apply(draws, 1L, independent))
            center <- independent(point)
            simulated[, row, ] <<- sim
            legacy <- !modern && type == "hazard"
            direct_reference <- if (legacy) stats(independent(point, TRUE),
                t(apply(draws, 1L, independent, legacy = TRUE))) else stats(center, sim)
            summary_args <- list(object = fit, newdata = profile, type = type, start = start,
                                 ci = TRUE, se = TRUE, B = B, cl = cl, tidy = TRUE)
            predict_args <- list(object = fit, newdata = profile, type = type, start = start,
                                 conf.int = modern, se.fit = modern, conf.level = cl)
            if (quantile) {
                summary_args$quantiles <- predict_args$p <- values
            } else {
                summary_args$t <- predict_args$times <- values
            }
            if (modern) predict_args$B <- B
            set.seed(boot_seed)
            public <- do.call(summary, summary_args)
            set.seed(boot_seed)
            wrapper <- do.call(predict, predict_args)$.pred[[1L]]
            named <- c(paste0(".pred_", type), ".pred_lower", ".pred_upper", ".std_error")
            if (!modern) named <- named[1L]
            summary_gap <- max(abs(as.matrix(public[, colnames(direct_reference)]) - direct_reference))
            predict_gap <- max(abs(as.matrix(wrapper[, named]) - direct_reference[, seq_along(named), drop = FALSE]))
            # Base R's integration defaults on the public RMST are looser than the independent reference.
            tolerance <- if (type == "rmst") 1e-4 else 2e-9
            if (max(summary_gap, predict_gap) > tolerance)
                stop(case$id, " / ", type, " / profile ", row, " differences ", summary_gap, ", ", predict_gap)
            list(point = I(center), summary_gap = summary_gap, predict_gap = predict_gap,
                 legacy_hazard_gap = if (legacy) max(abs(direct_reference[, "est"] - center)) else 0)
        })
        # JSON arrays are draw by profile by evaluation, matching the Python result.
        list(point = lapply(rows, `[[`, "point"), draws = simulated,
             summary_gap = max(vapply(rows, `[[`, numeric(1), "summary_gap")),
             predict_gap = max(vapply(rows, `[[`, numeric(1), "predict_gap")),
             legacy_hazard_gap = max(vapply(rows, `[[`, numeric(1), "legacy_hazard_gap")))
    }), types)
    list(id = case$id, coefficients = I(point), covariance = unname(vcov(fit)),
         log_likelihood = as.numeric(logLik(fit)), n_observations = fit$N,
         coefficient_draws = draws, results = results)
}

cases <- lapply(seq_len(nrow(settings$cases)), function(i) run_case(settings$cases[i, ]))
cat(jsonlite::toJSON(list(flexsurv_version = as.character(version), cases = cases),
                     auto_unbox = TRUE, digits = 16, pretty = TRUE), "\n", sep = "")
