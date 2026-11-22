if (!requireNamespace("jsonlite", quietly = TRUE)) {
  stop("The reference script requires jsonlite.")
}
args <- commandArgs(trailingOnly = TRUE)
cases <- jsonlite::fromJSON(args[[1L]], simplifyVector = FALSE)

conditional_effects <- function(case, draw) {
  D <- do.call(rbind, lapply(draw$random_effect_covariance, unlist))
  x <- as.numeric(unlist(case$measurement_times))
  fixed <- draw$longitudinal_intercept + draw$longitudinal_slope * x
  y <- as.numeric(unlist(case$measurements)) - fixed
  Z <- matrix(1, nrow = length(x), ncol = nrow(D))
  if (ncol(Z) == 2L) {
    Z[, 2L] <- x
  }
  precision <- solve(D) + crossprod(Z) / draw$residual_sd^2
  V <- solve(precision)
  list(
    mean = drop(V %*% crossprod(Z, y)) / draw$residual_sd^2,
    factor = chol(V)
  )
}

# The integration uses R's adaptive Gauss-Kronrod rule over standard
# normals. Normal tail mass outside this integration domain is < 4e-23.
normal_integral <- function(f, dimension) {
  integrate_interval <- function(fn) {
    integrate(fn, -10, 10, subdivisions = 300L, abs.tol = 8e-17, rel.tol = 2e-11)$value
  }
  if (dimension == 1L) {
    return(integrate_interval(function(x) f(matrix(x, ncol = 1L)) * dnorm(x)))
  }
  integrate_interval(function(y) {
    vapply(y, function(one_y) {
      inner <- integrate_interval(function(x) f(cbind(x, one_y)) * dnorm(x))
      dnorm(one_y) * inner
    }, numeric(1L))
  })
}

draw_reference <- function(case, draw, horizons) {
  conditional <- conditional_effects(case, draw)
  knots <- c(0, unlist(case$baseline_breakpoints), Inf)
  rates <- unlist(draw$baseline_rates)
  integrated_hazard <- function(start, stop, b) {
    exponent0 <- draw$association * (draw$longitudinal_intercept + b[, 1L]) +
      if (is.null(draw$log_hazard_offset)) 0 else draw$log_hazard_offset
    slope <- rep(draw$longitudinal_slope, nrow(b))
    if (ncol(b) == 2L) {
      slope <- slope + b[, 2L]
    }
    slope <- slope * draw$association
    result <- numeric(nrow(b))
    for (j in seq_along(rates)) {
      lo <- max(start, knots[j])
      width <- min(stop, knots[j + 1L]) - lo
      if (width > 0 && rates[j] > 0) {
        integral <- rep(width, length(slope))
        nz <- slope != 0
        integral[nz] <- expm1(slope[nz] * width) / slope[nz]
        result <- result + rates[j] * exp(exponent0 + slope * lo) * integral
      }
    }
    result
  }
  draw_integral <- function(f) {
    normal_integral(function(z) {
      f(sweep(z %*% conditional$factor, 2L, conditional$mean, "+"))
    }, length(conditional$mean))
  }
  mass <- function(b) exp(-integrated_hazard(0, case$landmark, b))
  denominator <- draw_integral(mass)
  risk <- vapply(horizons, function(horizon) {
    draw_integral(function(b) {
      mass(b) * -expm1(-integrated_hazard(case$landmark, horizon, b))
    }) / denominator
  }, numeric(1L))
  survival <- vapply(horizons, function(horizon) {
    draw_integral(function(b) {
      mass(b) * exp(-integrated_hazard(case$landmark, horizon, b))
    }) / denominator
  }, numeric(1L))
  list(risk = risk, survival = survival, log_landmark = log(denominator))
}

case_reference <- function(case) {
  horizons <- unlist(case$horizons)
  result <- lapply(case$draws, function(draw) draw_reference(case, draw, horizons))
  risk <- do.call(rbind, lapply(result, "[[", "risk"))
  survival <- colMeans(do.call(rbind, lapply(result, "[[", "survival")))
  p <- (1 - case$confidence_level) / 2
  list(
    risk = I(colMeans(risk)),
    survival = I(survival),
    log_survival = I(log(survival)),
    risk_draws = risk,
    draw_log_landmark_survival = I(vapply(result, "[[", numeric(1L), "log_landmark")),
    parameter_standard_deviation = if (nrow(risk) > 1L) I(apply(risk, 2L, sd)) else NULL,
    risk_credible_intervals = if (nrow(risk) > 1L) t(apply(risk, 2L, quantile, probs = c(p, 1-p))) else NULL
  )
}

results <- setNames(lapply(cases, case_reference), vapply(cases, "[[", character(1L), "id"))
cat(jsonlite::toJSON(
  list(versions = list(R = as.character(getRversion()), jsonlite = as.character(packageVersion("jsonlite"))),
       results = results),
  digits = NA, pretty = TRUE, auto_unbox = TRUE, null = "null"
), "\n", sep = "")
