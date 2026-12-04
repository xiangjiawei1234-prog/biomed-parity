set.seed(7173L)
n <- 420L
adjustment <- rnorm(n)
exposure <- -.38 * adjustment + rnorm(n, sd = .78)
arm <- factor(.47 * exposure + .2 * adjustment + rnorm(n) > 0,
              levels = c(FALSE, TRUE), labels = c("control", "active"))
treated <- as.integer(arm == "active")
linear_predictor <- -.55 + .52 * exposure + .53 * exposure^2 + .42 * treated - .56 * exposure * treated + .25 * adjustment
outcome <- factor(linear_predictor + rnorm(n) > 0, levels = c(FALSE, TRUE), labels = c("no", "yes"))
missing_y <- runif(n) < plogis(-2.3 + .2 * adjustment)
observed_y <- ifelse(missing_y, 0, outcome == "yes")
missing_x <- runif(n) < plogis(-1.16 + observed_y * .61 + .27 * adjustment)
missing_arm <- runif(n) < plogis(-1.24 + .5 * observed_y - .2 * adjustment)
data <- data.frame(outcome = outcome, exposure = exposure, arm = arm, adjustment = adjustment)
data[missing_x, "exposure"] <- NA
data[missing_arm, "arm"] <- NA
data[missing_y, "outcome"] <- NA
formula <- outcome ~ exposure * arm + I(exposure^2) + adjustment

draws <- 288L
set.seed(5151L)
invisible(capture.output(imputed <- jomo::jomo.glm(formula, data, family = "binomial", nburn = 3000L,
                                                 nbetween = 50L, nimp = draws, output = 0L)))
parts <- split(imputed[imputed$Imputation > 0L, names(data)], imputed$Imputation[imputed$Imputation > 0L])
stopifnot(length(parts) == draws)

statistics <- function(completed) {
    stopifnot(!anyNA(completed), identical(levels(completed$arm), levels(arm)),
              identical(levels(completed$outcome), levels(outcome)))
    for (column in names(data)) {
        known <- !is.na(data[[column]])
        stopifnot(all(completed[[column]][known] == data[[column]][known]))
    }
    marker <- completed$exposure
    event <- completed$outcome == "yes"
    treated <- completed$arm == "active"
    fit <- glm(formula, data = completed, family = binomial(link = "probit"))
    stopifnot(fit$converged)
    c(mean(marker[missing_x]), mean(marker[missing_x]^2),
      mean((marker * event)[missing_x & !missing_y]), mean(treated[missing_arm]),
      mean((treated * marker)[missing_arm]), mean(event[missing_y]),
      mean((event * treated)[missing_y]), mean((event * marker)[missing_y]), coef(fit))
}
moments <- vapply(parts, statistics, numeric(14L))
batches <- vapply(split(seq_len(draws), rep(1:12, each = draws / 12L)),
                  function(indices) rowMeans(moments[, indices]), numeric(nrow(moments)))
cat(jsonlite::toJSON(list(R = as.character(getRversion()), jomo = as.character(packageVersion("jomo")),
    data = as.list(data), labels = levels(arm), outcome_labels = levels(outcome), formula = deparse(formula), draws = draws,
    expected = rowMeans(moments), mcse = apply(batches, 1L, sd) / sqrt(ncol(batches))),
    auto_unbox = TRUE, digits = 17, na = "null", null = "null", pretty = TRUE), "\n", sep = "")
