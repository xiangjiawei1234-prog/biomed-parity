# Public survey 4.5 calibration and independent composition of absolute replicates.
args <- commandArgs(trailingOnly = TRUE)
cases <- jsonlite::read_json(args[[1L]])
num <- function(x) as.numeric(unlist(x))

calibrate_case <- function(case) {
    df <- data.frame(w = num(case$weights), x = num(case$x), y = num(case$y))
    population <- setNames(num(case$population), c("(Intercept)", "x"))
    limits <- setNames(lapply(case$bounds, num), c("lower", "upper"))
    variance <- if (is.null(case$variance)) NULL else num(case$variance)
    settings <- list(
        formula = ~x, population = population, bounds = limits,
        bounds.const = TRUE, epsilon = 1e-12, maxit = 150L,
        calfun = case$method, variance = variance
    )
    observed_design <- survey::svydesign(ids = ~1, data = df, weights = ~w)
    fit <- do.call(survey::calibrate, c(list(design = observed_design), settings))
    estimates <- survey::svytotal(~y, fit)
    result <- list(weights = unname(weights(fit)), total = as.numeric(coef(estimates)),
                   covariance = unname(vcov(estimates)))
    if (!is.null(case$replicates)) {
        original <- do.call(rbind, lapply(case$replicates, num))
        reports <- lapply(seq_len(ncol(original)), function(column) {
            keep <- original[, column] > 0
            result <- numeric(nrow(original))
            subset <- transform(df[keep, , drop = FALSE], w = original[keep, column])
            unit_design <- survey::svydesign(ids = ~1, data = subset, weights = ~w)
            unit_fit <- do.call(survey::calibrate, c(list(design = unit_design), settings))
            result[keep] <- weights(unit_fit)
            result
        })
        expected <- do.call(cbind, reports)
        supplied <- survey::svrepdesign(
            repweights = original, weights = ~w, data = df, type = "other",
            scale = 1 / ncol(original), rscales = rep(1, ncol(original)),
            combined.weights = TRUE, mse = TRUE
        )
        # In survey 4.5 the public replicate method accepts bounds.const but
        # uses the unchanged multiplier bounds in both branches.
        old_absolute <- do.call(survey::calibrate, c(list(design = supplied, compress = FALSE), settings))
        settings$bounds.const <- FALSE
        old_relative <- do.call(survey::calibrate, c(list(design = supplied, compress = FALSE), settings))
        stopifnot(identical(weights(old_absolute, "analysis"), weights(old_relative, "analysis")))
        result$replicates <- expected
        total_replicates <- drop(crossprod(expected, df$y))
        result$replicate_totals <- total_replicates
        result$replicate_variance <- mean((total_replicates - result$total)^2)
        result$legacy_replicates <- unname(weights(old_absolute, "analysis"))
    }
    result
}

reference <- list(r = as.character(getRversion()), survey = as.character(packageVersion("survey")),
                  results = setNames(lapply(cases, calibrate_case), vapply(cases, function(x) x$id, character(1))))
cat(jsonlite::toJSON(reference, auto_unbox = TRUE, digits = NA, pretty = TRUE), "\n", sep = "")
