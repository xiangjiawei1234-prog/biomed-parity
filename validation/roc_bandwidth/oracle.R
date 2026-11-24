# Check bandwidth selectors and their use in public pROC smoothing and inference.
args <- commandArgs(trailingOnly = TRUE)
stopifnot(length(args) == 1L)
input <- jsonlite::read_json(args[[1L]])
num <- function(x) as.numeric(unlist(x))
default <- function(x, fallback) if (is.null(x)) fallback else x
RNGkind("Mersenne-Twister", "Inversion", "Rejection")

selector <- function(x, method, options = list()) {
    estimator <- switch(method,
        ucv = stats::bw.ucv,
        bcv = stats::bw.bcv,
        SJ = stats::bw.SJ,
        "SJ-ste" = stats::bw.SJ,
        "SJ-dpi" = function(...) stats::bw.SJ(..., method = "dpi"))
    warnings <- character()
    result <- tryCatch(withCallingHandlers(
        do.call(estimator, c(list(x), options)), warning = function(w) {
            warnings <<- c(warnings, conditionMessage(w))
            invokeRestart("muffleWarning")
        }
    ), error = identity)
    if (inherits(result, "error")) list(error = conditionMessage(result)) else {
        list(value = result, boundary = any(grepl("one end of the range", warnings, fixed = TRUE)))
    }
}
raw_bandwidth <- function(spec) {
    x <- num(input$datasets[[spec$data]])
    options <- list(nb = default(spec$n_bins, 1000L), lower = spec$lower, upper = spec$upper, tol = spec$tolerance)
    options <- options[!vapply(options, is.null, logical(1))]
    methods <- unlist(default(spec$methods, c("ucv", "bcv", "SJ-ste", "SJ-dpi")))
    setNames(lapply(methods, function(method) selector(x, method, options)), methods)
}

area_args <- function(spec, scale = 1) {
    list(partial.auc = if (is.null(spec$partial_auc)) FALSE else num(spec$partial_auc) / scale,
         allow.invalid.partial.auc.correct = TRUE)
}
labels <- num(input$labels)
scores <- num(input$datasets$roc)

smooth <- function(spec, rows, dir, percent, area_scale = 1) {
    values <- scores[rows]
    chosen <- selector(values, spec$selector)
    bw <- if (spec$selector %in% c("ucv", "bcv", "SJ")) spec$selector else chosen$value
    if (spec$selector %in% c("SJ-ste", "SJ-dpi")) {
        public_density <- stats::density(values, bw = spec$selector)
        stopifnot(abs(public_density$bw - chosen$value) < 1e-13)
    }
    x <- pROC::roc(labels[rows], values, quiet = TRUE, direction = dir, percent = percent, auc = FALSE)
    fit <- suppressWarnings(pROC::smooth(
        x, method = "density", n = spec$n, bw = bw, cut = default(spec$cut, 3),
        kernel = default(spec$kernel, "gaussian"), adjust = default(spec$adjust, 1), reuse.auc = FALSE
    ))
    fit$auc <- suppressWarnings(do.call(pROC::auc, c(list(fit), area_args(spec, area_scale))))
    list(curve = fit, bandwidth = chosen$value * default(spec$adjust, 1), boundary = chosen$boundary)
}
curve_result <- function(spec) {
    measured <- smooth(spec, seq_along(labels), default(spec$direction, "<"), isTRUE(spec$percent))
    fit <- measured$curve
    list(bandwidth = measured$bandwidth, boundary = measured$boundary,
         direction = fit$direction, specificity = I(fit$specificities),
         sensitivity = I(fit$sensitivities), auc = as.numeric(fit$auc))
}

bootstrap_result <- function(spec) {
    control <- which(labels == 0)
    cases <- which(labels == 1)
    percent <- isTRUE(spec$percent)
    use_auc <- is.null(spec$specificity)
    scale <- if (percent && use_auc) 100 else 1
    observed <- smooth(spec, seq_along(labels), "<", percent)
    set.seed(spec$seed)
    indices <- replicate(spec$repeats, {
        c(control[sample.int(length(control), replace = TRUE)], cases[sample.int(length(cases), replace = TRUE)])
    }, simplify = FALSE)
    value <- function(x) {
        if (use_auc) as.numeric(x$auc) else as.numeric(pROC::coords(
            x, x = num(spec$specificity), input = "specificity", ret = "sensitivity"
        )[, 1L])
    }
    refits <- lapply(indices, function(rows) smooth(spec, rows, "<", percent && !use_auc, scale))
    draws <- do.call(rbind, lapply(refits, function(x) value(x$curve))) * scale
    intervals <- t(apply(draws, 2L, quantile, probs = c(.025, .5, .975)))
    if (spec$selector %in% c("ucv", "bcv", "SJ")) {
        set.seed(spec$seed)
        direct <- suppressWarnings(if (use_auc) {
            pROC::ci.auc(observed$curve, boot.n = spec$repeats)
        } else {
            pROC::ci.se(observed$curve, specificities = num(spec$specificity), boot.n = spec$repeats)
        })
        stopifnot(max(abs(as.numeric(t(intervals)) - as.numeric(t(direct)))) < 1e-10)
    }
    list(observed = I(value(observed$curve)), intervals = intervals,
         bandwidth = observed$bandwidth, draw_bandwidths = vapply(refits, function(x) x$bandwidth, numeric(1)),
         boundary = observed$boundary, draw_boundaries = vapply(refits, function(x) x$boundary, logical(1)),
         indices = do.call(rbind, indices) - 1L)
}

run <- function(cases, evaluate) setNames(lapply(cases, evaluate), vapply(cases, function(x) x$id, character(1)))
reference <- list(
    R = as.character(getRversion()), pROC = as.character(packageVersion("pROC")),
    bandwidths = run(input$bandwidths, raw_bandwidth), curves = run(input$curves, curve_result),
    bootstrap = run(input$bootstrap, bootstrap_result)
)
cat(jsonlite::toJSON(reference, auto_unbox = TRUE, digits = NA, pretty = TRUE), "\n", sep = "")
