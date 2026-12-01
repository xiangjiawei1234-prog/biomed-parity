args <- commandArgs(trailingOnly = TRUE)
cases <- jsonlite::read_json(args[[1L]])
vec <- function(x) unname(as.numeric(x))

reference <- function(case) {
    d <- expand.grid(s = 1:4, p = 1:3, h = 1:2)
    i <- seq_len(nrow(d))
    d$id <- 100 * d$h + d$p
    d$x <- ((i * 5L) %% 17L - 8) / 12
    d$z <- cos(i * .61)
    d$off <- .03 * sin(i * .27)
    d$w <- 1.2 + ((i * 11L) %% 19L) / 12
    d$cw <- .8 + (i %% 7L) / 10
    d$selected <- i %% 7L != 2L
    d$f1 <- .22 + .03 * d$h
    d$f2 <- .18 + .02 * d$p
    fam <- if (case$family == "quasi") {
        do.call(quasi, list(link = case$link, variance = case$variance))
    } else if (case$family == "negative_binomial") {
        do.call(MASS::negative.binomial, list(theta = case$theta, link = case$link))
    } else do.call(case$family, list(case$link))
    eta <- case$base + .08 * d$x - .07 * d$z + d$off
    mu <- fam$linkinv(eta)
    binomial <- case$family %in% c("binomial", "quasibinomial") || isTRUE(case$variance == "mu(1-mu)")
    counts <- case$family %in% c("poisson", "quasipoisson", "negative_binomial") || isTRUE(case$variance == "mu")
    if (binomial) {
        trials <- 9L + ((i * 5L) %% 17L)
        d$success <- round(trials * pmin(.98, pmax(.02, mu + .14 * sin(i * .89) + .10 * cos(i * 1.2))))
        d$failure <- trials - d$success
        d$y <- d$success / trials
    } else if (counts) {
        d$y <- pmax(0, round(mu + 1.7 * sin(i * 1.27) + .6 * cos(i * .62)))
    } else {
        d$y <- mu * exp(.32 * sin(i * 1.27) + .23 * cos(i * .62) - .06)
        if (isTRUE(case$variance == "mu^2")) d$y[c(4L, 15L)] <- 0
    }
    grouped <- isTRUE(case$grouped)
    response <- if (grouped) "cbind(success, failure)" else "y"
    model <- as.formula(paste(response, "~ x + z + offset(off)"))
    start <- c(case$base, 0, 0)
    call <- list(model, subset = quote(selected), family = fam, start = start,
                 control = glm.control(epsilon = 1e-12, maxit = 120L))
    input <- list(values = if (grouped) unname(as.matrix(d[, c("success", "failure")])) else d$y,
                  covariates = unname(as.matrix(d[, c("x", "z")])), offset = d$off, weights = d$w,
                  subset = d$selected, start = start)

    taylor <- case$design == "taylor"
    if (taylor) {
        call$design <- survey::svydesign(~id+s, strata = ~h, fpc = ~f1+f2, weights = ~w, data = d, nest = TRUE)
        call$weights <- quote(cw)
        call$influence <- TRUE
        input$case_weights <- d$cw
        input$psu <- unname(as.matrix(d[, c("id", "s")]))
        input$strata <- d$h
        input$fpc <- unname(as.matrix(d[, c("f1", "f2")]))
    } else {
        factors <- outer(i, 1:8, function(i, j) .35 + ((i * j + 3L * j + 2L * i) %% 19L) / 10)
        scales <- c(1, .8, 1.1, .9, 1, .75, .95, 1.2)
        call$design <- survey::svrepdesign(data = d, weights = ~w, repweights = factors, type = "other",
                                          scale = 1 / 8, rscales = scales, mse = TRUE, combined.weights = FALSE)
        call$return.replicates <- TRUE
        input$repweights <- factors
        input$rscales <- scales
    }
    fit <- suppressWarnings(do.call(survey::svyglm, call))
    stopifnot(isTRUE(fit$converged), all(is.finite(coef(fit))))
    s <- summary(fit)
    cov <- vcov(fit)
    out <- list(coefficients = vec(coef(fit)), covariance = unname(cov), naive_covariance = unname(fit$naive.cov),
                standard_errors = vec(s$coefficients[, 2L]), deviance = fit$deviance,
                dispersion = vec(s$dispersion), fitted_values = vec(fitted(fit)), included = d$selected)
    if (!taylor) {
        out$replicate_estimates <- unname(fit$replicates)
        return(list(data = input, fit = out))
    }
    influence <- matrix(0, length(i), length(coef(fit)))
    influence[d$selected, ] <- attr(fit, "influence")
    out$influence <- influence
    new <- data.frame(x = c(.12, -.52, .34), z = c(-.24, .25, .1), off = 0)
    fit_link <- predict(fit, new, type = "link", vcov = TRUE)
    offset <- c(.03, -.02, .01)
    shifted <- vec(fit_link) + offset
    derivative <- fam$mu.eta(shifted)
    covariance <- unname(attr(fit_link, "var"))
    list(data = input, fit = out,
         prediction = list(covariates = unname(as.matrix(new[, c("x", "z")])), offset = offset,
                           link = list(estimate = shifted, covariance = covariance),
                           response = list(estimate = fam$linkinv(shifted), covariance = covariance * outer(derivative, derivative))))
}

out <- setNames(lapply(cases, reference), vapply(cases, "[[", "", "id"))
cat(jsonlite::toJSON(list(R = as.character(getRversion()), survey = as.character(packageVersion("survey")),
                         MASS = as.character(packageVersion("MASS")),
                         results = out), digits = NA, auto_unbox = TRUE, pretty = TRUE), "\n", sep = "")
