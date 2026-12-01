data("generated_data", package = "regPOspline")
data <- generated_data
fit <- suppressMessages(regPOspline::po_fit(
    L = data[, "L"], R = data[, "R"], truncation = TRUE, C = data[, "C"],
    x = data[, c("x_1", "x_2")], initial_reg = c(0, 0),
    order = 3, nknot = 9, initial_spline = rep(1, 10)
))
stopifnot(is.finite(fit$AIC), all(is.finite(as.matrix(fit$coefficient_est))))
results <- list(
    r_version = as.character(getRversion()),
    regPOspline = as.character(packageVersion("regPOspline")),
    nleqslv = as.character(packageVersion("nleqslv")),
    n = nrow(data),
    censoring = as.list(colSums(data[, c("d_0", "d_1", "d_2", "d_3")])),
    coefficients = unname(as.matrix(fit$coefficient_est)),
    knots = fit$knots,
    spline_coefficients = fit$spline_coef,
    aic = fit$AIC,
    bic = fit$BIC,
    log_likelihood = length(fit$spline_coef) + nrow(fit$coefficient_est) - fit$AIC / 2
)
cat(jsonlite::toJSON(results, auto_unbox = TRUE, digits = NA, pretty = TRUE), "\n", sep = "")
