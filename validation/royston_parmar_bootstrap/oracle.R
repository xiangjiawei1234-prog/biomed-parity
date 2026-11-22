args <- commandArgs(trailingOnly = TRUE)
if (length(args) != 1L) stop("Usage: Rscript oracle.R cases.json")
cases <- jsonlite::read_json(args[[1L]], simplifyVector = FALSE)
suppressPackageStartupMessages(library(survival))

i <- 1:70
x <- ((i * 7) %% 23 - 11) / 10
arm <- i %% 2
event <- as.integer(i %% 5 > 0)
time <- exp(1.3 - .4 * arm + .2 * x + (.55 + .16 * arm) * sin(3 * i))
times <- c(.7, 2.5, 6)
probabilities <- c(.25, .5)
raw_boot <- getFromNamespace("normboot.flexsurvreg", "flexsurv")
boot_standardized <- getFromNamespace("boot.standsurv", "flexsurv")
check_public_bootstrap <- packageVersion("flexsurv") >= "2.4.0"

summarize_draws <- function(estimate, draws, level) {
    alpha <- (1 - level) / 2
    list(
        estimate = I(estimate),
        standard_error = I(apply(draws, 2, stats::sd, na.rm = TRUE)),
        intervals = unname(t(apply(draws, 2, stats::quantile,
            probs = c(alpha, 1 - alpha), names = FALSE, na.rm = TRUE, type = 7))),
        draws = unname(draws)
    )
}

verify_summary <- function(expected, actual, column) {
    expected <- cbind(expected$estimate, expected$standard_error, expected$intervals)
    actual <- as.matrix(actual[paste0(column, c("", "_se", "_lci", "_uci"))])
    stopifnot(isTRUE(all.equal(unname(expected), unname(actual))))
}

evaluate <- function(case) {
    data <- data.frame(x, arm, event, time)
    knots <- unlist(case$knots)
    w <- if (isTRUE(case$weighted)) 1 + (i %% 4) / 3 else rep(1, length(i))
    ancillary <- if (isTRUE(case$ancillary)) list(gamma1 = ~ arm) else NULL
    fit <- flexsurv::flexsurvspline(
        Surv(time, event) ~ arm + x, data = data, knots = knots[-c(1, length(knots))],
        bknots = knots[c(1, length(knots))], scale = case$scale, weights = w, anc = ancillary,
        control = list(reltol = 1e-13, maxit = 2000)
    )
    fit_data <- data.frame(x = x, arm = arm)
    if (isTRUE(case$weighted)) fit_data[["(weights)"]] <- w
    set.seed(case$seed)
    # Supply the same fitted-parameter draws to every scenario.
    rawsim <- attr(raw_boot(fit, B = case$n_resamples, raw = TRUE), "rawsim")
    at <- list(list(arm = 0), list(arm = 1))
    reference <- if (is.null(case$reference)) 1L else case$reference + 1L
    wide_measures <- lapply(case$measures, function(measure) {
        point <- suppressMessages(flexsurv::standsurv(
            fit, newdata = fit_data, at = at, atreference = reference, type = measure,
            t = if (measure == "quantile") NULL else times, quantiles = probabilities,
            contrast = case$contrast
        ))
        by <- if (measure == "quantile") "probability" else "time"
        at_results <- lapply(seq_along(at), function(i) {
            name <- paste0("at", i)
            dat <- fit_data
            dat$arm <- at[[i]]$arm
            boot <- boot_standardized(
                fit, B = case$n_resamples, dat = dat, i = i, t = times, type = measure,
                type2 = measure, weighted = isTRUE(case$weighted), se = TRUE, ci = FALSE,
                cl = case$confidence_level, rawsim = rawsim, predsum = point[c(by, name)],
                expsurv = NULL, rmap = NULL, ratetable = NULL, scale.ratetable = 365.25,
                quantiles = probabilities, interval = c(1e-8, 500), n.gauss.quad = 100
            )
            result <- summarize_draws(point[[name]], boot$stand.pred, case$confidence_level)
            stopifnot(isTRUE(all.equal(as.numeric(result$standard_error), boot$predsum[[paste0(name, "_se")]])))
            result
        })
        named_draws <- setNames(at_results, c("at1", "at2"))
        compare <- 3L - reference
        contrast_draws <- if (case$contrast == "difference") {
            at_results[[compare]]$draws - at_results[[reference]]$draws
        } else {
            at_results[[compare]]$draws / at_results[[reference]]$draws
        }
        named_draws$contrast <- summarize_draws(
            point[[paste0("contrast", compare, "_", reference)]], contrast_draws, case$confidence_level
        )
        if (check_public_bootstrap) {
            public <- suppressMessages(flexsurv::standsurv(
                fit, newdata = fit_data, at = at, atreference = reference, type = measure,
                t = if (measure == "quantile") NULL else times, quantiles = probabilities,
                contrast = case$contrast, boot = TRUE, B = case$n_resamples,
                seed = case$seed, cl = case$confidence_level, se = TRUE, ci = TRUE
            ))
            verify_summary(named_draws$at1, public, "at1")
            verify_summary(named_draws$at2, public, "at2")
            verify_summary(named_draws$contrast, public, paste0("contrast", compare, "_", reference))
        }
        named_draws
    })
    list(
        coefficients = I(unname(coef(fit))),
        draws = unname(rawsim),
        measures = setNames(wide_measures, unlist(case$measures))
    )
}

results <- lapply(cases, evaluate)
names(results) <- vapply(cases, function(case) case$id, character(1))
cat(jsonlite::toJSON(list(r_version = as.character(getRversion()),
    package_version = as.character(packageVersion("flexsurv")), results = results),
    auto_unbox = TRUE, digits = NA, pretty = TRUE, na = "null"), "\n", sep = "")
