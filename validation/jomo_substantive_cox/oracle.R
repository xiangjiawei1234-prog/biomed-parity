set.seed(34823L)
n <- 244L
adjustment <- rnorm(n)
exposure <- .32 * adjustment + rnorm(n, sd = .83)
arm <- factor(.29 * exposure + .23 * adjustment + rnorm(n) > 0,
              levels = c(FALSE, TRUE), labels = c("control", "active"))
active <- arm == "active"
log_hazard <- .38 * exposure + .31 * exposure^2 - .28 * active + .26 * adjustment - .34 * exposure * active
failure <- rexp(n, rate = exp(log_hazard) * .15)
censor <- rexp(n, rate = .11)
time <- pmin(failure, censor)
status <- as.integer(failure <= censor)
missing_exposure <- runif(n) < plogis(-1.4 + .52 * status + .18 * adjustment - .2 * log1p(time))
missing_arm <- runif(n) < plogis(-1.6 + .53 * status - .24 * adjustment)
data <- data.frame(time = time, status = status, exposure = exposure, arm = arm, adjustment = adjustment)
data[missing_exposure, "exposure"] <- NA
data[missing_arm, "arm"] <- NA
data <- data[order(data$time), ]
missing_exposure <- is.na(data$exposure)
missing_arm <- is.na(data$arm)
formula <- survival::Surv(time, status) ~ exposure * arm + I(exposure^2) + adjustment
complete_fit <- survival::coxph(formula, data = data, ties = "breslow")
statistics <- function(completed) {
    stopifnot(!anyNA(completed), identical(levels(completed$arm), levels(arm)))
    for (name in names(data)) {
        known <- !is.na(data[[name]])
        stopifnot(all(completed[[name]][known] == data[[name]][known]))
    }
    marker <- completed$exposure
    treatment <- completed$arm == "active"
    fit <- survival::coxph(formula, data = completed, ties = "breslow")
    event <- completed$status == 1L
    c(mean(marker[missing_exposure]), mean(marker[missing_exposure]^2),
      mean((marker * event)[missing_exposure]), mean((marker * log1p(completed$time))[missing_exposure]),
      mean(treatment[missing_arm]), mean((treatment * marker)[missing_arm]),
      mean((treatment * event)[missing_arm]), coef(fit), unname(fit$loglik[2L]))
}
seeds <- c(1157L, 13241L, 37861L, 56093L)
draws <- 96L
chains <- lapply(seeds, function(seed) {
    set.seed(seed)
    invisible(capture.output(imputed <- jomo::jomo.coxph(formula, data, nburn = 4500L,
                                                       nbetween = 65L, nimp = draws, output = 0L)))
    parts <- split(imputed[imputed$Imputation > 0L, names(data)], imputed$Imputation[imputed$Imputation > 0L])
    stopifnot(length(parts) == draws)
    vapply(parts, statistics, numeric(13L))
})
moments <- do.call(cbind, chains)
chain_means <- vapply(chains, rowMeans, numeric(nrow(moments)))
batches <- vapply(split(seq_len(ncol(moments)), rep(seq_len(ncol(moments) / 24L), each = 24L)),
                  function(indices) rowMeans(moments[, indices]), numeric(nrow(moments)))
mcse <- pmax(apply(batches, 1L, sd) / sqrt(ncol(batches)), apply(chain_means, 1L, sd) / sqrt(ncol(chain_means)))
cat(jsonlite::toJSON(list(R = as.character(getRversion()), jomo = as.character(packageVersion("jomo")),
    survival = as.character(packageVersion("survival")), data = as.list(data), labels = levels(arm),
    formula = paste(deparse(formula), collapse = " "), complete_case_coefficients = coef(complete_fit),
    draws = ncol(moments), seeds = seeds, chain_means = t(chain_means), expected = rowMeans(moments), mcse = mcse),
    auto_unbox = TRUE, digits = 17, na = "null", null = "null", pretty = TRUE), "\n", sep = "")
