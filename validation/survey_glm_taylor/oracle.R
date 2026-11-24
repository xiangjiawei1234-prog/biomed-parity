args <- commandArgs(trailingOnly = TRUE)
cases <- jsonlite::read_json(args[[1L]])
pick <- function(value, default) if (is.null(value)) default else value

taylor_reference <- function(case) {
    stages <- pick(case$stages, 1L)
    fpc_stages <- pick(case$fpc_stages, 0L)
    frame <- expand.grid(u = 1:2, s = 1:4, p = 1:4, h = 1:3)
    count <- nrow(frame)
    i <- seq_len(count)
    frame$inner <- ifelse(frame$s < 3L, 1L, 2L)
    if (!is.null(case$lonely)) frame$h[frame$h == 1L & frame$p == 1L] <- 4L
    frame$w <- 1.15 + ((i * 7L) %% 17L) / 13
    if (isTRUE(case$zero_sampling_weight)) frame$w[c(11L, 41L)] <- 0
    frame$cw <- 0.75 + ((i * 5L) %% 13L) / 9
    frame$cw[i %% 23L == 1L] <- 0
    frame$off <- if (isTRUE(case$offset)) .19 * cos(i * .3) + .15 else 0
    frame$x <- ((i * 11L) %% 39L)/20 - .9
    frame$z <- sin(i * .49) - frame$p / 9
    frame$f1 <- .18 + .09 * frame$h
    frame$f2 <- .22 + .04 * frame$inner + .018 * frame$p
    frame$f3 <- .23 + .04 * frame$s + .012 * frame$p
    v <- -.2 + .36 * frame$x - .29 * frame$z + frame$off
    frame$y <- switch(case$family,
        gaussian = 3 + v + cos(i * .57) + sin(frame$p * .6 + i * .15),
        quasibinomial = as.numeric(((i * 13L) %% 53L)/53 < plogis(v)),
        poisson = ((i * 7L) %% 11L) + floor(exp(v)),
        quasipoisson = ((i * 7L) %% 11L) + floor(exp(v)),
        gamma = exp(v + 0.52 * sin(i * .22) + 0.33 * cos(i * .97)))
    if (isTRUE(case$grouped)) {
        trials <- 2 + ((i * 5L) %% 13L)
        trials[i %% 31L == 1L] <- 0
        frame$success <- round(pmin(.97, pmax(.03, plogis(v) + .2 * sin(i * .71))) * trials)
        frame$failure <- trials - frame$success
    }
    frame$selected <- rep(TRUE, count)
    if (isTRUE(case$subset)) {
        frame$selected <- !(frame$p < 4 & frame$h == 1) & !(frame$p == 3 & frame$h == 2) & i %% 7L != 0L
    }
    if (isTRUE(case$missing)) {
        frame$x[c(27L, 39L, 41L, 66L)] <- NA
        frame$y[c(42L, 77L)] <- NA
        if (isTRUE(case$case_weights)) frame$cw[80L] <- NA
    }
    census <- identical(case$sampling, "row")
    id_names <- if (census) NULL else c("p", "s", "u")[seq_len(stages)]
    strata_names <- if (census) NULL else c("h", "inner")[seq_len(min(stages, 2L))]
    fc_names <- if (fpc_stages) paste0("f", seq_len(fpc_stages)) else NULL
    as_formula <- function(columns) if (length(columns)) reformulate(columns) else NULL
    old <- options(survey.lonely.psu = pick(case$lonely, "fail"),
                   survey.ultimate.cluster = isTRUE(case$ultimate_cluster))
    on.exit(options(old))
    design <- suppressWarnings(survey::svydesign(
        id = if (census) ~1 else as_formula(id_names), strata = as_formula(strata_names),
        fpc = as_formula(fc_names), weights = ~w, nest = TRUE, data = frame,
    ))
    model <- if (isTRUE(case$intercept_only)) "1" else "x + z"
    if (!is.null(case$intercept) && !case$intercept) model <- paste(model, "- 1")
    if (isTRUE(case$offset)) model <- paste(model, "+ offset(off)")
    response <- if (isTRUE(case$grouped)) "cbind(success, failure)" else "y"
    formula <- as.formula(paste(response, "~", model))
    family <- switch(case$family,
        gaussian = gaussian(), quasibinomial = quasibinomial(),
        poisson = poisson(), quasipoisson = quasipoisson(), gamma = Gamma(link = "log"))
    fit <- if (isTRUE(case$case_weights)) {
        suppressWarnings(survey::svyglm(formula, design, subset = selected, family = family,
            control = glm.control(epsilon = 1e-12, maxit = 80L), weights = cw, rescale = pick(case$rescale, TRUE), influence = TRUE))
    } else {
        suppressWarnings(survey::svyglm(formula, design, subset = selected, family = family,
            control = glm.control(epsilon = 1e-12, maxit = 80L), rescale = pick(case$rescale, TRUE), influence = TRUE))
    }
    included <- seq_len(count) %in% as.integer(rownames(fit$model))
    influence <- matrix(0, count, length(coef(fit)))
    influence[frame$selected, ] <- attr(fit, "influence")
    degrees <- if (isTRUE(case$normal)) Inf else fit$df.residual
    summary <- summary(fit, df.resid = degrees)
    limits <- as.matrix(confint(fit, ddf = degrees, level = .91))
    tbl <- summary$coefficients
    vec <- function(x) as.list(as.numeric(x))
    column_data <- function(columns) if (length(columns)) unname(as.matrix(frame[, columns, drop = FALSE])) else NULL
    newdata <- data.frame(x = c(-.7, -.2, .3, .8), z = c(.4, -.5, .3, -.15), off = 0)
    total <- if (case$family == "gaussian" && isTRUE(case$offset)) 6L else NULL
    new_link <- predict(fit, newdata, total = total, type = "link", vcov = TRUE)
    new_response <- predict(fit, newdata, total = total, type = "response", vcov = TRUE)
    new_offset <- c(-.15, .2, -.05, .12)
    offset_link <- as.numeric(new_link) + new_offset
    derivative <- family$mu.eta(offset_link)
    prediction <- list(x = if (isTRUE(case$intercept_only)) NULL else unname(as.matrix(newdata[, c("x", "z")])),
        total = total, offset = new_offset, link = list(estimate = vec(new_link), covariance = attr(new_link, "var")),
        response = list(estimate = vec(new_response), covariance = attr(new_response, "var")),
        response_offset = list(estimate = family$linkinv(offset_link),
            covariance = attr(new_link, "var") * outer(derivative, derivative)))
    data <- list(
        y = if (isTRUE(case$grouped)) unname(as.matrix(frame[, c("success", "failure")])) else frame$y,
        x = if (isTRUE(case$intercept_only)) NULL else unname(as.matrix(frame[, c("x", "z")])),
        offset = frame$off, weights = frame$w, case_weights = if (isTRUE(case$case_weights)) frame$cw else NULL,
        clusters = column_data(id_names), strata = column_data(strata_names), fpc = column_data(fc_names),
        subset = frame$selected
    )
    list(data = data, prediction = prediction, fit = list(
        coefficients = vec(coef(fit)), covariance = unname(vcov(fit)),
        naive_covariance = unname(fit$naive.cov), standard_errors = vec(tbl[, 2L]),
        t_statistics = vec(tbl[, 3L]), pvalues = vec(tbl[, 4L]), lower = vec(limits[, 1L]),
        upper = vec(limits[, 2L]), design_df = survey::degf(fit$survey.design),
        residual_df = fit$df.residual, inference_df = degrees, deviance = fit$deviance,
        dispersion = as.numeric(summary$dispersion), fitted_values = vec(fitted(fit)),
        influence = unname(influence), included = included
    ))
}

results <- setNames(lapply(cases, taylor_reference), vapply(cases, "[[", character(1), "id"))
cat(jsonlite::toJSON(list(r = as.character(getRversion()), survey = as.character(packageVersion("survey")),
    results = results), digits = NA, auto_unbox = TRUE, null = "null", na = "string", pretty = TRUE), "\n", sep = "")
