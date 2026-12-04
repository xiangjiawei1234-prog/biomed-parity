set.seed(71081L)
n <- 440L
adjustment <- rnorm(n)
exposure <- .32 * adjustment + rnorm(n, sd = .83)
arm <- factor(.39 * exposure + .22 * adjustment + rnorm(n) > 0,
              levels = c(FALSE, TRUE), labels = c("control", "active"))
treated <- as.integer(arm == "active")
location <- .48 * exposure + .35 * exposure^2 + .36 * treated - .48 * exposure * treated - .28 * adjustment
outcome <- cut(location + rnorm(n), breaks = c(-Inf, -.48, .31, 1.16, Inf),
               labels = c("low", "moderate", "high", "severe"), ordered_result = TRUE)
missing_y <- runif(n) < plogis(-2.55 + .25 * adjustment)
score <- ifelse(missing_y, 0, (as.integer(outcome) - 1) / 3)
missing_x <- runif(n) < plogis(-1.2 + score * .72 + .2 * adjustment)
missing_arm <- runif(n) < plogis(-1.37 + .55 * score - .23 * adjustment)
data <- data.frame(outcome = outcome, exposure = exposure, arm = arm, adjustment = adjustment)
data[missing_x, "exposure"] <- NA
data[missing_arm, "arm"] <- NA
data[missing_y, "outcome"] <- NA
formula <- outcome ~ exposure * arm + I(exposure^2) + adjustment

draws <- 288L
set.seed(8401L)
invisible(capture.output(imputed <- jomo::jomo.polr(formula, data, nburn = 2600L, nbetween = 45L, nimp = draws,
                                                  output = 0L)))
parts <- split(imputed[imputed$Imputation > 0L, names(data)], imputed$Imputation[imputed$Imputation > 0L])
stopifnot(length(parts) == draws)

statistics <- function(completed) {
    stopifnot(!anyNA(completed), identical(levels(completed$outcome), levels(outcome)))
    for (column in names(data)) {
        known <- !is.na(data[[column]])
        actual <- completed[[column]][known]
        expected <- data[[column]][known]
        if (is.factor(expected)) stopifnot(all(as.character(actual) == as.character(expected)))
        else stopifnot(all(actual == expected))
    }
    marker <- completed$exposure
    grade <- as.integer(completed$outcome) - 1
    treated <- completed$arm == "active"
    completed$outcome <- ordered(completed$outcome, levels = levels(outcome))
    fit <- MASS::polr(formula, data = completed, method = "probit")
    stopifnot(fit$convergence == 0)
    c(mean(marker[missing_x]), mean(marker[missing_x]^2),
      mean((marker * grade)[missing_x & !missing_y]), mean(treated[missing_arm]),
      mean((treated * marker)[missing_arm]), mean(grade[missing_y]),
      mean(grade[missing_y] == 3), mean((grade * marker)[missing_y]), coef(fit), fit$zeta)
}
moments <- vapply(parts, statistics, numeric(16L))
batches <- vapply(split(seq_len(draws), rep(1:12, each = draws / 12L)),
                  function(indices) rowMeans(moments[, indices]), numeric(nrow(moments)))
cat(jsonlite::toJSON(list(R = as.character(getRversion()), jomo = as.character(packageVersion("jomo")),
    data = as.list(data), labels = levels(arm), outcome_labels = levels(outcome), formula = deparse(formula), draws = draws,
    expected = rowMeans(moments), mcse = apply(batches, 1L, sd) / sqrt(ncol(batches))),
    auto_unbox = TRUE, digits = 17, na = "null", null = "null", pretty = TRUE), "\n", sep = "")
