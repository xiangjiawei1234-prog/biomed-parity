set.seed(12918L)
n <- 320L
adjustment <- rnorm(n)
exposure <- .48 * adjustment + rnorm(n, sd = .85)
arm <- factor(.38 * exposure - .2 * adjustment + rnorm(n) > 0,
              levels = c(FALSE, TRUE), labels = c("control", "active"))
indicator <- as.integer(arm == "active")
outcome <- .5 + .45 * exposure + .78 * exposure^2 + .43 * indicator + .6 * exposure * indicator +
    .33 * adjustment + rnorm(n, sd = .75)
missing_y <- runif(n) < plogis(-2.55 + .3 * adjustment)
observed_y <- ifelse(missing_y, 0, pmin(outcome, 5))
missing_x <- runif(n) < plogis(-1.24 + .23 * observed_y - .2 * adjustment)
missing_arm <- runif(n) < plogis(-1.43 + .24 * observed_y + .25 * adjustment)
data <- data.frame(outcome = outcome, exposure = exposure, arm = arm, adjustment = adjustment)
data[missing_x, "exposure"] <- NA
data[missing_arm, "arm"] <- NA
data[missing_y, "outcome"] <- NA
formula <- outcome ~ exposure * arm + I(exposure^2) + adjustment

draws <- 288L
set.seed(9215L)
invisible(capture.output(imputed <- jomo::jomo.lm(formula, data, nburn = 2500L, nbetween = 40L, nimp = draws, output = 0L)))
parts <- split(imputed[imputed$Imputation > 0L, names(data)], imputed$Imputation[imputed$Imputation > 0L])
stopifnot(length(parts) == draws)

statistics <- function(completed) {
    stopifnot(!anyNA(completed), identical(levels(completed$arm), levels(arm)))
    for (column in names(data)) {
        known <- !is.na(data[[column]])
        stopifnot(all(completed[[column]][known] == data[[column]][known]))
    }
    marker <- completed$exposure
    event <- completed$arm == "active"
    y <- completed$outcome
    fit <- lm(formula, data = completed)
    c(mean(marker[missing_x]), mean(marker[missing_x]^2),
      mean((marker * y)[missing_x & !missing_y]), mean(event[missing_arm]),
      mean((event * marker)[missing_arm]), mean(y[missing_y]), mean(y[missing_y]^2),
      mean((y * marker)[missing_y]), coef(fit), summary(fit)$sigma^2)
}
moments <- vapply(parts, statistics, numeric(15L))
batches <- vapply(split(seq_len(draws), rep(1:12, each = draws / 12L)),
                  function(indices) rowMeans(moments[, indices]), numeric(nrow(moments)))
cat(jsonlite::toJSON(list(R = as.character(getRversion()), jomo = as.character(packageVersion("jomo")),
    data = as.list(data), labels = levels(arm), formula = deparse(formula), draws = draws,
    expected = rowMeans(moments), mcse = apply(batches, 1L, sd) / sqrt(ncol(batches))),
    auto_unbox = TRUE, digits = 17, na = "null", null = "null", pretty = TRUE), "\n", sep = "")
