suppressPackageStartupMessages(library(survival))
suppressPackageStartupMessages(library(riskRegression))
Hist <- prodlim::Hist

i <- seq_len(44L)
j <- seq_len(37L)
cohort <- data.frame(time = 2.1 + i * .63 + .06 * cos(i), status = (i + i %/% 4L) %% 3L,
                     marker = (i - 22) / 12, z = sin(i / 3))
cohort$response <- -.4 + 1.1 * cohort$marker - .25 * cohort$z + .7 * cos(i * 1.2)
development <- data.frame(marker = (j - 18) / 10, z = cos(j / 4))
development$response <- -.35 + 1.15 * development$marker - .52 * development$z + .55 * sin(j * 1.6)
horizon <- 12
level <- .9

band <- function(draws, estimate, grid, bound) {
    counts <- colSums(is.finite(draws))
    grid_covered <- is.finite(estimate)
    complete <- if (any(grid_covered)) apply(is.finite(draws[, grid_covered, drop = FALSE]), 1, all) else rep(FALSE, nrow(draws))
    pointwise <- simultaneous <- matrix(NA_real_, nrow = length(grid), ncol = 2)
    errors <- rep(NA_real_, length(grid))
    for (i in which(grid_covered & counts >= 2)) {
        values <- draws[is.finite(draws[, i]), i]
        errors[i] <- sd(values)
        pointwise[i, ] <- quantile(values, c(.05, .95))
    }
    if (sum(complete) >= 2L) {
        dif <- abs(sweep(draws[complete, grid_covered, drop = FALSE], 2L, estimate[grid_covered], "-"))
        critical <- quantile(apply(dif, 1, max), level)
        simultaneous[grid_covered, ] <- outer(estimate[grid_covered], c(-critical, critical), "+")
        if (bound) simultaneous[] <- pmax(0, pmin(1, simultaneous))
    }
    list(estimate = I(estimate), draws = draws, valid_counts = I(counts), complete_count = sum(complete),
         standard_error = I(errors), pointwise_interval = pointwise, simultaneous_interval = simultaneous)
}

compare <- function(id, mode, method, cause, digits, bandwidth, grid, seed, short = FALSE) {
    training <- if (mode == "paired") cohort else development
    tr <- seq_len(nrow(training))
    val <- seq_len(nrow(cohort))
    risk <- function(train, on) {
        fit <- lm(response ~ marker + z, data = training[train, , drop = FALSE])
        plogis(predict(fit, newdata = cohort[on, , drop = FALSE]))
    }
    calibration <- function(on, prediction, bw) {
        data <- cohort[on, c("time", "status")]
        data$risk <- unname(prediction)
        data <- data[order(data$time, data$status == 0, method = "radix"), ]
        score <- suppressMessages(Score(list(model = data$risk), Hist(time, status) ~ 1, data = data,
            times = horizon, cause = cause, plots = "calibration", metrics = NULL, null.model = FALSE,
            cens.method = if (method == "jackknife") "pseudo" else "ipcw"))
        graph <- plotCalibration(score, times = horizon, method = "nne", cens.method = method,
                                 bandwidth = bw, round = digits, plot = FALSE, legend = FALSE)$plotFrames[[1L]]
        ranks <- if (digits > 0L) round(data$risk, digits) else data$risk
        groups <- prodlim::neighborhood(ranks, bandwidth = bw)
        list(predicted = as.numeric(graph$Pred), observed = as.numeric(graph$Obs),
             observations = as.integer(groups$size.nbh), bandwidth = unname(groups$bandwidth))
    }
    original <- risk(tr, val)
    point <- calibration(val, original, bandwidth)
    grid <- if (is.null(grid)) point$predicted else grid
    interpolate <- function(curve) vapply(grid, function(x) {
        exact <- match(x, curve$predicted)
        if (!is.na(exact)) return(curve$observed[exact])
        before <- findInterval(x, curve$predicted)
        if (before < 1L || before >= length(curve$predicted)) return(NA_real_)
        endpoints <- before + 0:1
        if (anyNA(curve$observed[endpoints])) return(NA_real_)
        approx(curve$predicted[endpoints], curve$observed[endpoints], xout = x)$y
    }, numeric(1))
    set.seed(seed)
    n <- 9L
    dev <- replicate(n, if (mode == "validation") tr else sample(tr, replace = TRUE), simplify = FALSE)
    score <- if (mode == "paired") dev else replicate(n, if (mode == "training") val else
                                                        sample(val, replace = TRUE), simplify = FALSE)
    if (short) score[[n]] <- dev[[n]] <- rep(seq_len(12L), length.out = length(val))
    estimate <- interpolate(point)
    draws <- t(vapply(seq_len(n), function(index) {
        on <- score[[index]]
        if (max(cohort$time[on]) < horizon) return(rep(NA_real_, length(grid)))
        prediction <- if (mode == "validation") original[on] else risk(dev[[index]], on)
        interpolate(calibration(on, prediction, point$bandwidth))
    }, numeric(length(grid))))
    list(id = id, mode = mode, estimator = method, cause = cause, digits = digits, bandwidth = bandwidth,
         training_indices = do.call(rbind, dev) - 1L, validation_indices = do.call(rbind, score) - 1L,
         user_grid = grid, point = point, observed = band(draws, estimate, grid, method == "local"))
}

out <- list(compare("paired-local", "paired", "local", 1L, 2L, .33, c(.03,.30,.44,.57,.69,.95), 718L, TRUE),
            compare("both-jackknife", "both", "jackknife", 2L, 2L, .31, c(.27,.40,.53,.67), 842L),
            compare("training-auto", "training", "local", 1L, 0L, NULL, c(.29,.43,.56,.68), 167L),
            compare("validation-only", "validation", "jackknife", 1L, 2L, .30, NULL, 718L))
encode <- function(value) jsonlite::toJSON(value, auto_unbox = TRUE, digits = NA, null = "null", na = "null")
cat('{"riskRegression":', encode(as.character(packageVersion("riskRegression"))), ', "cohort":', encode(as.list(cohort)),
    ', "development":', encode(as.list(development)), ', "horizon":', encode(horizon), ', "cases":[\n',
    paste(vapply(out, encode, character(1)), collapse = ',\n'), '\n]}\n', sep = "")
