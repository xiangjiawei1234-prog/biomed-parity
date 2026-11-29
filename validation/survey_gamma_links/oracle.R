args <- commandArgs(trailingOnly = TRUE)
cases <- jsonlite::read_json(args[[1L]])
suppressPackageStartupMessages(library(survey))

pick <- function(value, default) if (is.null(value)) default else value
vector <- function(x) as.list(unname(as.numeric(x)))

fixture <- function(case) {
    if (isTRUE(case$stress)) {
        frame <- data.frame(
            x = c(-4, -1, -.5, 0, .5, 1, 1.4, 2, 4),
            y = c(.15, .223, 1.487, .258, 1.023, .978, .168, 1.59, 1.796),
            off = c(-1.57, -.39, -.38, .06, .28, .21, .67, .62, 1.51),
            w = 1., cw = 1., selected = TRUE
        )
        terms <- c("x", "offset(off)")
        return(list(frame = frame, terms = terms, slopes = "x"))
    }
    if (isTRUE(case$halving)) {
        x <- c(-3.5, -2, -1, -.5, 0, .8, 2, 3.5)
        if (case$link == "identity") {
            y <- c(.442, 1.009, .842, .264, .19, 4.163, 2.682, 4.655)
            off <- c(-2.34, -1, -.48, -.22, -.22, .56, 1.02, 2.27)
        } else {
            y <- c(3.471, .966, .25, .216, .182, 1.798, .185, .353)
            off <- c(-2.3, -1.05, -.55, -.63, .29, .68, 1.3, 2.25)
        }
        return(list(frame = data.frame(x, y, off, w = 1., cw = 1., selected = TRUE),
                    terms = c("x", "offset(off)"), slopes = "x"))
    }
    frame <- expand.grid(s = seq_len(4L), p = seq_len(3L), h = seq_len(2L))
    i <- seq_len(nrow(frame))
    frame$cluster <- 3L * (frame$h - 1L) + frame$p
    frame$x <- ((i * 5L) %% 17L - 8) / 12
    frame$z <- cos(i * .61)
    frame$w <- 1.2 + ((i * 11L) %% 19L) / 12
    frame$cw <- if (isTRUE(case$case_weights)) ifelse(i == 6L, 0., .8 + i %% 7L / 10) else 1.
    frame$off <- if (isTRUE(case$offset)) .09 * sin(i * .27) else 0.
    frame$f1 <- .22 + .03 * frame$h
    frame$f2 <- .18 + .03 * frame$cluster
    frame$selected <- if (isTRUE(case$domain)) i %% 7L != 2L else TRUE
    intercept <- pick(case$intercept, TRUE)
    if (!intercept) frame$x <- frame$x + 1.3
    predictor <- if (case$link == "identity") 2.3 + .37 * frame$x - .24 * frame$z + frame$off else {
        if (intercept) .65 + .11 * frame$x - .07 * frame$z + frame$off else .62 * frame$x + .09 * frame$z + frame$off
    }
    mu <- Gamma(case$link)$linkinv(predictor)
    frame$y <- mu * exp(.45 * sin(i * .93) + .19 * cos(i * 1.13) - .11)
    slopes <- if (isTRUE(case$intercept_only)) character() else c("x", "z")
    terms <- if (length(slopes)) slopes else "1"
    if (isTRUE(case$offset)) terms <- c(terms, "offset(off)")
    list(frame = frame, terms = terms, slopes = slopes)
}

reference <- function(case) {
    spec <- fixture(case)
    frame <- spec$frame
    n <- nrow(frame)
    model <- reformulate(spec$terms, response = "y", intercept = pick(case$intercept, TRUE))
    family <- Gamma(case$link)
    columns <- function(names) if (length(names)) unname(as.matrix(frame[, names, drop = FALSE])) else NULL
    data <- list(values = frame$y, covariates = columns(spec$slopes), offset = frame$off,
                 weights = frame$w, subset = frame$selected)
    warnings <- character()
    fit_design <- function(arguments) withCallingHandlers(do.call(svyglm, arguments), warning = function(warning) {
        warnings <<- c(warnings, conditionMessage(warning))
        invokeRestart("muffleWarning")
    })
    taylor <- case$design == "taylor"
    if (taylor) {
        id <- if (isTRUE(case$nested)) ~cluster + s else ~1
        strata <- if (isTRUE(case$nested)) ~h else NULL
        fpc <- if (isTRUE(case$nested)) ~f1 + f2 else NULL
        design <- svydesign(id, strata = strata, fpc = fpc, weights = ~w, data = frame, nest = TRUE)
        fit <- fit_design(list(model, design, subset = quote(selected), weights = quote(cw), family = family,
            rescale = pick(case$rescale, TRUE), start = unlist(case$start),
            control = glm.control(epsilon = 1e-12, maxit = 90L), influence = TRUE))
        data$case_weights <- frame$cw
        data$psu <- if (isTRUE(case$nested)) columns(c("cluster", "s")) else NULL
        data$strata <- if (isTRUE(case$nested)) columns("h") else NULL
        data$fpc <- if (isTRUE(case$nested)) columns(c("f1", "f2")) else NULL
    } else {
        replicates <- if (isTRUE(case$jackknife)) outer(frame$cluster, seq_len(6L), "!=") * 1.2 else {
            outer(seq_len(n), seq_len(6L), function(i, j) .35 + ((i * j + j * 3L + i * 2L) %% 17L) / 9)
        }
        if (isTRUE(case$combined)) replicates <- replicates * frame$w
        rscales <- if (isTRUE(case$jackknife)) rep(1, 6L) else c(.8, 1.1, 1, .9, 1.2, 1)
        design <- svrepdesign(data = frame, weights = ~w, repweights = replicates,
           type = "other", scale = case$scale, rscales = rscales,
           mse = isTRUE(case$mse), combined.weights = isTRUE(case$combined))
        fit <- fit_design(list(model, design, subset = quote(selected), family = family, rescale = case$rescale,
            start = unlist(case$start), control = glm.control(epsilon = 1e-12, maxit = 90L), return.replicates = TRUE))
        data$repweights <- replicates
        data$rscales <- rscales
    }
    stopifnot(fit$converged, all(is.finite(coef(fit))))
    ci <- as.matrix(confint(fit, ddf = fit$df.residual))
    fit_summary <- summary(fit)
    tbl <- fit_summary$coefficients
    covariance <- vcov(fit)
    values <- list(
        coefficients = vector(coef(fit)), covariance = unname(covariance), naive_covariance = unname(fit$naive.cov),
        lower = vector(ci[, 1L]), upper = vector(ci[, 2L]), deviance = fit$deviance,
        dispersion = as.numeric(fit_summary$dispersion), design_df = fit$df.residual + length(coef(fit)) - 1L,
        residual_df = fit$df.residual, standard_errors = vector(tbl[, 2L]), t_statistics = vector(tbl[, 3L]),
        pvalues = vector(tbl[, 4L]), fitted_values = vector(fitted(fit)), included = frame$selected
    )
    if (!taylor) {
        values$replicate_estimates <- unname(fit$replicates)
        values$variance_center <- vector(attr(covariance, "means"))
        return(list(data = data, fit = values, warnings = I(warnings)))
    }
    influence <- matrix(0, n, length(coef(fit)))
    influence[frame$selected, ] <- attr(fit, "influence")
    values$influence <- unname(influence)
    newdata <- data.frame(x = c(.2, .5, .75), z = c(-.4, .15, .7), off = 0.)
    new_offset <- c(.06, -.03, .09)
    base <- predict(fit, newdata, type = "link", vcov = TRUE)
    response <- predict(fit, newdata, type = "response", vcov = TRUE)
    shifted <- as.numeric(base) + new_offset
    shifts <- family$mu.eta(shifted)
    list(data = data, fit = values, warnings = I(warnings), prediction = list(
        covariates = unname(as.matrix(newdata[, spec$slopes, drop = FALSE])), offset = new_offset,
        link = list(estimate = vector(base), covariance = unname(attr(base, "var"))),
        response = list(estimate = vector(response), covariance = unname(attr(response, "var"))),
        shifted_response = list(estimate = family$linkinv(shifted), covariance = unname(attr(base, "var") * outer(shifts, shifts)))
    ))
}

out <- setNames(lapply(cases, reference), vapply(cases, `[[`, "", "id"))
cat(jsonlite::toJSON(list(survey = as.character(packageVersion("survey")), results = out),
    digits = NA, auto_unbox = TRUE, null = "null", na = "string", pretty = TRUE), "\n", sep = "")
