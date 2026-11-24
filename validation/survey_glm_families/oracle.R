# Public survey GLMs plus explicit grouped trials in the replicate fits.
suppressPackageStartupMessages(library(survey))
args <- commandArgs(trailingOnly = TRUE)
cases <- jsonlite::read_json(args[[1L]])
options(survey.replicates.mse = FALSE, na.action = "na.omit")
pick <- function(value, default) if (is.null(value)) default else value
vector <- function(values) as.list(unname(as.numeric(values)))

fixture <- function(case) {
    set.seed(case$seed)
    i <- seq_len(48)
    cluster <- (i - 1L) %/% 6L
    x1 <- ((17 * i) %% 37 - 18) / 15
    x2 <- ((13 * i) %% 29 - 14) / 9
    off <- if (isTRUE(case$offset)) ((3 * i) %% 11 - 5) / 9 else rep(0, length(i))
    predictor <- -.15 + .48 * x1 - .36 * x2 + off
    w <- 1.2 + ((13 * i) %% 17) / 8
    y <- switch(case$family,
        gamma = rgamma(length(i), shape = 4.3, scale = exp(predictor) / 4.3),
        quasibinomial = {
            trials <- rep(c(0, 3, 9, 13, 24, 39), length.out = length(i))
            trials[i == 2L] <- 60L
            successes <- rbinom(length(i), size = trials, prob = plogis(predictor))
            cbind(successes, trials - successes)
        },
        rpois(length(i), lambda = 4.0 * exp(predictor))
    )
    if (isTRUE(case$fractional)) y <- y + i %% 5 / 7
    if (isTRUE(case$missing)) {
        x1[i %in% c(5, 9, 22)] <- NA
        off[i == 17] <- NA
        if (is.matrix(y)) y[37, 2] <- NA else y[37] <- NA
    }
    subset <- if (isTRUE(case$domain)) (i %% 7 != 1L & i <= 43L) else rep(TRUE, length(i))
    repweights <- switch(case$scheme,
        JK1 = outer(cluster, 0:7, "!=") * 8 / 7,
        Fay = sapply(0:7, function(draw) {
            stratum <- (cluster %/% 2L) + 1L
            sign <- vapply(stratum, function(s) sum(as.integer(intToBits(bitwAnd(draw, s)))) %% 2, 0)
            ifelse(sign == cluster %% 2L, 1.6, 0.4)
        }),
        sapply(1:8, function(draw) .3 + ((i * draw + 2L * draw + 3L * i) %% 11) / 5)
    )
    if (isTRUE(case$bad_replicate)) repweights[, 1] <- as.numeric(i <= 2)
    if (isTRUE(case$combined)) repweights <- repweights * w
    if (isTRUE(case$zero_sampling_only)) w[i == 2] <- 0
    list(y = y, x = cbind(x1, x2), off = off, weights = w, subset = subset, replicate_weights = repweights)
}

family_reference <- function(case) {
    data <- fixture(case)
    frame <- data.frame(data$x, off = data$off, w = data$weights, selected = data$subset)
    if (is.matrix(data$y)) {
        frame$successes <- data$y[, 1L]
        frame$failures <- data$y[, 2L]
        response <- "cbind(successes, failures)"
    } else {
        frame$y <- data$y
        response <- "y"
    }
    terms <- if (isTRUE(case$intercept_only)) "1" else c("x1", "x2")
    if (isTRUE(case$offset)) terms <- c(terms, "offset(off)")
    model <- reformulate(terms, response = response)
    scheme <- case$scheme
    design <- svrepdesign(
        data = frame, repweights = data$replicate_weights, weights = ~w, type = scheme,
        combined.weights = isTRUE(case$combined), mse = isTRUE(case$mse),
        scale = switch(scheme, other = 0.27, JK1 = 7 / 8, NULL),
        rscales = if (scheme == "other") rep(1, ncol(data$replicate_weights)) else NULL,
        rho = if (scheme == "Fay") 0.4 else NULL
    )
    family <- switch(case$family, gamma = Gamma(link = "log"), poisson = poisson(),
                     quasipoisson = quasipoisson(), quasibinomial = quasibinomial())
    fit <- suppressWarnings(svyglm(model, design, subset = selected, family = family,
        rescale = case$rescale, return.replicates = TRUE))
    estimate <- as.numeric(coef(fit))
    included <- seq_len(nrow(frame)) %in% as.integer(rownames(fit$model))
    survey_cov <- vcov(fit)
    degrees <- pick(case$df_resid, fit$df.residual)
    rows <- function(covariance, replicates) {
        se <- sqrt(diag(covariance))
        statistics <- estimate / se
        z <- qt(.975, degrees)
        list(coefficients = vector(estimate), covariance = unname(covariance),
             naive_covariance = unname(fit$naive.cov), standard_errors = vector(se),
             t_statistics = vector(statistics), pvalues = vector(2 * pt(-abs(statistics), degrees)),
             lower = vector(estimate - z * se), upper = vector(estimate + z * se),
             design_df = fit$df.residual + length(estimate) - 1,
             residual_df = fit$df.residual, inference_df = degrees,
             deviance = fit$deviance, dispersion = as.numeric(summary(fit, df.resid = degrees)$dispersion),
             fitted_values = vector(fitted(fit)), replicate_estimates = unname(replicates),
             variance_center = vector(attr(covariance, "means")), included = included)
    }

    original <- rows(survey_cov, fit$replicates)
    corrected <- NULL
    if (case$family == "quasibinomial") {
        design_matrix <- model.matrix(fit)
        grouped_response <- model.response(fit$model)
        raw <- weights(design, type = "analysis")[included, , drop = FALSE]
        group_repeat <- t(vapply(seq_len(ncol(raw)), function(i) {
            glm.fit(
                design_matrix, grouped_response, weights = raw[, i] / sum(raw[, i]),
                offset = pick(model.offset(fit$model), rep(0, nrow(design_matrix))),
                family = quasibinomial(), start = estimate
            )$coefficients
        }, numeric(length(estimate))))
        covariance <- survey::svrVar(group_repeat, design$scale, design$rscales,
                                      mse = design$mse, coef = estimate)
        corrected <- rows(covariance, group_repeat)
    }
    list(data = data, scale = design$scale, rscales = design$rscales, survey = original, trials = corrected)
}

results <- setNames(lapply(cases, family_reference), vapply(cases, "[[", character(1), "id"))
cat(jsonlite::toJSON(list(r = as.character(getRversion()), survey = as.character(packageVersion("survey")),
    results = results), digits = NA, auto_unbox = TRUE, null = "null", na = "string", pretty = TRUE), "\n", sep = "")
