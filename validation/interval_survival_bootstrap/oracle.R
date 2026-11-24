# Replay fixed cases and clusters using ic_sp and public getSCurves, then
# summarize those predictions with base R type-7 quantiles on a fixed grid.
suppressPackageStartupMessages(library(icenReg))
args <- commandArgs(trailingOnly = TRUE)
cases <- jsonlite::read_json(args[[1L]])

reference <- function(spec) {
    input <- jsonlite::read_json(file.path(dirname(args[[1L]]), "..", spec$fixture, "expected.json"))
    if (is.null(input$results)) {
        source <- input$cases[[match(spec$case, vapply(input$cases, `[[`, "", "id"))]]
    } else {
        source <- input$results[[spec$case]]
    }
    design <- do.call(rbind, source$design)
    data <- data.frame(left = unlist(source$left),
                       right = vapply(source$right, function(t) if (is.null(t)) Inf else t, 0),
                       x = unlist(design[, 1L]), z = unlist(design[, 2L]))
    weights <- unlist(source$weights)
    groups <- lapply(source$cluster_levels, function(level) which(unlist(source$clusters) == level & weights > 0))
    bounds <- unlist(spec$bounds)
    times <- unlist(spec$times)
    profiles <- do.call(rbind, spec$moderators)
    newdata <- data.frame(x = unlist(profiles[, 1L]), z = unlist(profiles[, 2L]))
    predict <- function(rows, row_weights) {
        d <- data[rows, , drop = FALSE]
        if (qr(cbind(1, d$x, d$z))$rank < 3L) return(NULL)
        fit <- ic_sp(cbind(left, right) ~ x + z, data = d, weights = row_weights, model = spec$model, B = bounds)
        public <- getSCurves(fit, newdata)
        support <- public$Tbull_ints[-1L, , drop = FALSE]
        closed_left <- bounds[1L] == 1L | support[, 1L] == support[, 2L]
        entirely_after <- outer(support[, 1L], times, `>`) | (outer(support[, 1L], times, `==`) & !closed_left)
        possibly_after <- outer(support[, 2L], times, `>`)
        result <- array(NA_real_, c(nrow(newdata), length(times), 2L))
        for (i in seq_len(nrow(newdata))) {
            survival <- public$S_curves[[i]]
            # PH raises 1 - cumsum(p_hat) to a fractional power. The final
            # survivor is zero analytically, even when that sum rounds above 1.
            stopifnot(abs(sum(fit$p_hat) - 1) < 1e-12)
            survival[length(survival)] <- 0
            mass <- -diff(survival)
            result[i, , 1L] <- drop(crossprod(mass, entirely_after))
            result[i, , 2L] <- drop(crossprod(mass, possibly_after))
        }
        pmin(pmax(result, 0), 1)
    }
    rows <- which(weights > 0)
    estimate <- predict(rows, weights[rows])
    draws <- lapply(source$bootstrap_indices, function(plan) {
        indices <- unlist(plan) + 1L
        if (!length(groups)) return(predict(indices, rep(1, length(indices))))
        rows <- unlist(groups[indices], use.names = FALSE)
        predict(rows, weights[rows])
    })
    good <- !vapply(draws, is.null, logical(1))
    draws <- draws[good]
    stacked <- simplify2array(draws)
    axes <- seq_along(dim(estimate))
    quantile <- function(x, p) stats::quantile(x, p, names = FALSE, type = 7L)
    level <- spec$confidence_level
    tail <- (1 - level) / 2
    transform <- if (spec$transform == "identity") identity else function(x) asin(sqrt(x))
    inverse <- if (spec$transform == "identity") identity else function(x) sin(x)^2
    center <- transform(estimate)
    deviations <- vapply(draws, function(x) max(abs(transform(x) - center)), numeric(1))
    critical <- quantile(deviations, level)
    list(
        estimate = estimate, replicates = draws,
        failed_replicates = I(which(!good) - 1L), standard_error = apply(stacked, axes, sd),
        pointwise_lower = apply(stacked, axes, quantile, p = tail),
        pointwise_upper = apply(stacked, axes, quantile, p = 1 - tail),
        simultaneous_lower = inverse(pmax(center - critical, 0)),
        simultaneous_upper = inverse(pmin(center + critical, transform(1))),
        simultaneous_critical_value = critical
    )
}

out <- setNames(lapply(cases, reference), vapply(cases, `[[`, "", "id"))
cat(jsonlite::toJSON(list(R = as.character(getRversion()), icenReg = as.character(packageVersion("icenReg")),
    results = out), auto_unbox = TRUE, digits = NA, pretty = TRUE, na = "null"), "\n", sep = "")
