# Use the public pROC interfaces, and replay class bootstrap indices in R.
args <- commandArgs(trailingOnly = TRUE)
stopifnot(length(args) == 1L, requireNamespace("MASS", quietly = TRUE))
input <- jsonlite::read_json(args[[1L]], simplifyVector = TRUE)
RNGkind("Mersenne-Twister", "Inversion", "Rejection")

default <- function(value, fallback) if (is.null(value)) fallback else value
gaussian <- function(x, n, from, to, bw, kernel, ...) {
    grid <- seq(from, to, length.out = n)
    rowMeans(outer(grid, x, function(u, v) dnorm(u, v, 0.82 * bw)))
}
shifted <- function(x, n, from, to, bw, kernel, ...) {
    grid <- seq(from, to, length.out = n)
    list(y = rowMeans(outer(grid, x, function(u, v) dlogis(u, v + 0.07, 0.63 * bw))))
}
gamma_fixed <- function(x, rate, log = FALSE, ...) dgamma(x, shape = 2.4, rate = rate, log = log)
logistic <- function(x, location, scale, log = FALSE, ...) dlogis(x, location, scale, log = log)
weibull <- function(x, shape, scale, log = FALSE, ...) dweibull(x, shape, scale, log = log)
callbacks <- list(gaussian = gaussian, shifted = shifted, default = NULL, numeric = c(1, 3, 4, 4, 3, 2, 2, 1, .4))
models <- list(
    logistic = list(density = logistic, start = list(location = 1.25, scale = 0.6)),
    weibull = list(density = weibull, start = list(shape = 1.9, scale = 1.5)),
    gamma_fixed = list(density = gamma_fixed, start = list(rate = 1.6)),
    normal = list(density = "normal", start = NULL)
)

gamma_or_logistic_gradient <- function(parameters, x, ...) {
    if (length(parameters) == 1L) {
        return(sum(x) - 2.4 * length(x) / parameters[1L])
    }
    scale <- parameters[2L]
    standardized <- (x - parameters[1L]) / scale
    score <- tanh(standardized / 2)
    c(-sum(score), sum(1 - standardized * score)) / scale
}

settings <- function(case) {
    out <- list(method = case$method, n = case$n, reuse.auc = FALSE)
    if (case$method == "density") {
        out <- c(out, list(density.controls = callbacks[[case$control]], density.cases = callbacks[[case$case]],
                           bw = default(case$bw, "nrd0"), adjust = default(case$adjust, 1),
                           cut = default(case$cut, 3), kernel = default(case$kernel, "gaussian")))
    } else {
        control <- models[[case$control]]
        positive <- case$control == "weibull"
        case_model <- models[[case$case]]
        out <- c(out, list(density.controls = control$density, density.cases = case_model$density,
                           start.controls = control$start, start.cases = case_model$start))
        # MASS uses strictly positive Weibull candidates under its bounded optimizer.
        if (positive) {
            out$lower <- c(1e-4, 1e-4)
            out$control <- list(factr = 20, pgtol = 1e-10, ndeps = rep(2e-6, 2L))
        } else {
            out$lower <- 1e-4
            out$gr <- gamma_or_logistic_gradient
            out$control <- list(factr = 500, pgtol = 3e-7)
        }
    }
    out
}

area_options <- function(case, scale = 1) {
    list(partial.auc = if (is.null(case$partial_auc)) FALSE else case$partial_auc / scale,
         partial.auc.focus = default(case$focus, "specificity"),
         partial.auc.correct = isTRUE(case$standardize), allow.invalid.partial.auc.correct = TRUE)
}
smooth <- function(labels, values, case, dir, percent, set_auc = TRUE) {
    curve <- pROC::roc(labels, values, direction = dir, quiet = TRUE, percent = percent, auc = FALSE)
    result <- suppressWarnings(do.call(pROC::smooth, c(list(curve), settings(case))))
    if (set_auc) result$auc <- suppressWarnings(do.call(pROC::auc, c(list(result), area_options(case))))
    result
}
describe <- function(fit, x, model, name) {
    fitted <- fit$estimate
    density <- models[[model]]$density
    if (!is.function(density)) density <- dnorm
    hessian <- numDeriv::hessian(function(parameters) {
        evaluated <- setNames(as.list(parameters), names(fitted))
        -sum(do.call(density, c(list(x = x, log = TRUE), evaluated)))
    }, fitted)
    list(distribution = name, names = I(names(fitted)), estimates = I(unname(fitted)),
         covariance = unname(fit$vcov), observed_covariance = unname(solve(hessian)),
         log_likelihood = fit$loglik)
}
curve_result <- function(case) {
    main <- input$datasets$main
    curve <- smooth(main$labels, main$first, case, default(case$direction, "<"), isTRUE(case$percent))
    auc <- as.numeric(curve$auc)
    result <- list(specificity = I(curve$specificities), sensitivity = I(curve$sensitivities),
                   direction = curve$direction, auc = auc)
    if (case$method == "fitdistr") {
        result$control <- describe(curve$fit.controls, main$first[main$labels == 0], case$control, case$control)
        result$case <- describe(curve$fit.cases, main$first[main$labels == 1], case$case, case$case)
    }
    result
}

bootstrap_result <- function(case) {
    main <- input$datasets$main
    other <- input$datasets$independent
    labels1 <- main$labels
    labels2 <- if (case$kind == "unpaired") other$labels else labels1
    first <- main$first
    second <- if (case$kind == "unpaired") other$first else main$second
    percent <- isTRUE(case$percent)
    observations <- smooth(labels1, first, case, "<", percent)
    first_dir <- observations$direction
    second_case <- if (case$kind == "point") {
        list(method = "fitdistr", n = case$n, control = "gamma_fixed", case = "gamma_fixed", kind = "point")
    } else case
    compare <- case$kind %in% c("paired", "unpaired", "point")
    second_curve <- if (compare) smooth(labels2, second, second_case, "<", percent) else NULL
    rate_at <- function(curve, target) {
        as.numeric(pROC::coords(curve, x = target, input = "specificity", ret = "sensitivity")[, 1L])
    }
    estimate <- function(curve, rate = NULL) {
        if (is.null(rate)) as.numeric(curve$auc) else rate_at(curve, rate)
    }
    targets <- if (case$kind == "point") case$target else case$targets
    point1 <- estimate(observations, targets)
    point2 <- if (compare) estimate(second_curve, targets) else NULL
    rows <- function(labels) {
        controls <- which(labels == 0)
        cases <- which(labels == 1)
        c(controls[sample.int(length(controls), replace = TRUE)],
          cases[sample.int(length(cases), replace = TRUE)])
    }
    set.seed(case$seed)
    draws1 <- vector("list", case$n_draws)
    draws2 <- draws1
    for (k in seq_len(case$n_draws)) {
        draws1[[k]] <- rows(labels1)
        if (case$kind == "unpaired") draws2[[k]] <- rows(labels2)
    }
    if (case$kind != "unpaired") draws2 <- draws1
    draws <- lapply(seq_len(case$n_draws), function(k) {
        keep1 <- draws1[[k]]
        curve1 <- smooth(labels1[keep1], first[keep1], case, first_dir, percent)
        value1 <- estimate(curve1, targets)
        if (!compare) return(value1)
        keep2 <- draws2[[k]]
        curve2 <- smooth(labels2[keep2], second[keep2], second_case, second_curve$direction, percent)
        value1 - estimate(curve2, targets)
    })
    draws <- do.call(rbind, draws)
    result <- list(observed = I(point1), samples = draws, indices_first = do.call(rbind, draws1) - 1L)
    set.seed(case$seed)
    if (!compare) {
        tail <- (1 - case$confidence) / 2
        intervals <- t(apply(draws, 2L, quantile, probs = c(tail, 0.5, 1 - tail)))
        public <- suppressWarnings(if (case$kind == "auc") {
            pROC::ci.auc(observations, boot.n = case$n_draws, conf.level = case$confidence)
        } else {
            pROC::ci.se(observations, specificities = targets, boot.n = case$n_draws, conf.level = case$confidence)
        })
        stopifnot(max(abs(as.numeric(t(intervals)) - as.numeric(t(public)))) < 1e-9)
        result$intervals <- intervals
    } else {
        if (case$kind == "unpaired") result$indices_second <- do.call(rbind, draws2) - 1L
        comparison <- suppressWarnings(pROC::roc.test(
            observations, second_curve, paired = case$kind != "unpaired",
            method = if (case$kind == "point") "specificity" else "bootstrap",
            specificity = case$target, alternative = case$alternative, boot.n = case$n_draws
        ))
        deviation <- sd(draws[, 1L])
        statistic <- (point1 - point2) / deviation
        p <- switch(case$alternative, greater = pnorm(-statistic), less = pnorm(statistic),
                    two.sided = 2 * pnorm(-abs(statistic)))
        stopifnot(abs(statistic - comparison$statistic) < 1e-8, abs(p - comparison$p.value) < 1e-8)
        result$second <- point2
        result$standard_error <- deviation
        result$statistic <- statistic
        result$p_value <- p
    }
    result
}
results <- function(cases, evaluate) {
    setNames(lapply(seq_len(nrow(cases)), function(i) {
        case <- lapply(cases, function(column) if (is.list(column)) column[[i]] else column[i])
        case[vapply(case, function(v) length(v) > 0 && !all(is.na(v)), logical(1))]
    }), cases$id) |> lapply(evaluate)
}
out <- list(R = as.character(getRversion()), pROC = as.character(packageVersion("pROC")),
            MASS = as.character(packageVersion("MASS")),
            curves = results(input$curves, curve_result), bootstrap = results(input$bootstrap, bootstrap_result))
cat(jsonlite::toJSON(out, auto_unbox = TRUE, digits = NA, pretty = TRUE), "\n", sep = "")
