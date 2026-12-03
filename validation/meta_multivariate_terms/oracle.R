args <- commandArgs(trailingOnly = TRUE)
if (!length(args) || length(args) > 3L || (length(args) == 3L && args[[3L]] != "--influence")) {
    stop("Usage: Rscript oracle.R cases.json [targets.json [--influence]]")
}
cases <- jsonlite::read_json(args[[1L]], simplifyVector = FALSE)
targets <- if (length(args) >= 2L) jsonlite::read_json(args[[2L]], simplifyVector = FALSE) else NULL
if (!is.null(targets)) {
    cases <- Filter(function(case) case$id %in% names(targets), cases)
    if (length(cases) != length(targets)) stop("Unknown case in profile targets")
}

fixed <- function(values) {
    if (is.null(values)) return(NA_real_)
    vapply(as.list(values), function(value) if (is.null(value)) NA_real_ else value, numeric(1L))
}

un_correlation <- function(values, size) {
    result <- diag(size)
    result[lower.tri(result)] <- values
    result[upper.tri(result)] <- t(result)[upper.tri(result)]
    result
}

evaluate <- function(case) {
    study <- rep(seq_len(24L), each = 6L)
    position <- rep(0:5, 24L)
    endpoint <- c(2L, 1L, 3L, 1L, 3L, 2L)[position + 1L]
    center <- (2L * study + position) %% 19L
    visit <- (study + 2L * position + study %/% 3L) %% 3L + 1L
    region <- center %% 4L
    time <- c(0, .7, 2.3)[visit]
    index <- seq_along(study)
    moderators <- cbind((study %% 5L) / 4, ((index * 11L) %% 17L) / 13)
    within_study <- outer(study, study, "==")
    within_center <- outer(center, center, "==")
    v <- .055 + ((index * 9L) %% 17L) / 350
    V <- .15 * outer(sqrt(v), sqrt(v)) * within_study
    diag(V) <- v
    G <- switch(case$structures[[1L]],
        UN = matrix(c(.9, .39, -.25, .39, .72, .20, -.25, .20, .62), 3L, 3L),
        CS = .6 * (diag(3L) * .65 + .35),
        ID = diag(.6, 3L))
    H <- switch(case$structures[[2L]],
        HAR = outer(c(.9, .68, 1.1), c(.9, .68, 1.1)) * .55^abs(outer(1:3, 1:3, "-")),
        CAR = .72 * .70^abs(outer(c(0, .7, 2.3), c(0, .7, 2.3), "-")),
        DIAG = diag(c(.33, .45, .82)))
    C <- V + G[endpoint, endpoint] * within_study + H[visit, visit] * within_center
    if (isTRUE(case$extra)) C <- C + .27 * outer(region, region, "==")
    set.seed(case$seed)
    y <- .38 + .44 * moderators[, 1L] - .21 * moderators[, 2L] +
        as.vector(t(chol(C)) %*% rnorm(length(study)))
    endpoint <- factor(endpoint, levels = 1:3)
    occasion <- if (case$structures[[2L]] == "CAR") time else factor(visit, levels = 1:3)
    terms <- list(~ endpoint | study, ~ occasion | center)
    if (isTRUE(case$extra)) terms <- c(terms, list(~ 1 | region))
    controls <- list(optimizer = "BFGS", reltol = 1e-13, maxit = 1200L)
    fit_model <- function(keep = rep(TRUE, length(y)), parameters = NULL, init = controls, trim = FALSE) {
        response <- if (trim) y else replace(y, !keep, NA_real_)
        subset_rows <- if (trim) keep else rep(TRUE, length(y))
        metafor::rma.mv(response, V, mods = moderators, random = terms,
            struct = unlist(case$structures), method = case$method,
            sigma2 = if (isTRUE(case$extra)) .27 else NA_real_,
            tau2 = if (is.null(parameters)) fixed(case$tau2) else parameters$tau2,
            rho = if (is.null(parameters)) fixed(case$rho) else parameters$rho,
            gamma2 = if (is.null(parameters)) fixed(case$gamma2) else parameters$gamma2,
            phi = if (is.null(parameters)) fixed(case$phi) else parameters$phi,
            test = "t", dfs = "contain", level = 90, control = init, subset = subset_rows)
    }
    fit <- fit_model()
    if (length(args) == 3L) {
        cluster <- switch(targets[[case$id]], fold = study %% 4L, endpoint = as.integer(endpoint), visit = visit)
        labels <- unique(cluster)
        init <- modifyList(controls, list(
            tau2.init = fit$tau2, rho.init = fit$rho, gamma2.init = fit$gamma2, phi.init = fit$phi))
        residual <- standard_error <- numeric(length(y))
        deleted <- lapply(labels, function(label) {
            omitted <- cluster == label
            if (targets[[case$id]] == "endpoint" && case$structures[[1L]] == "UN") {
                present <- setdiff(seq_len(nlevels(endpoint)), label)
                raw <- un_correlation(fixed(case$rho), nlevels(endpoint))[present, present]
                spec <- list(tau2 = rep_len(fixed(case$tau2), nlevels(endpoint))[present],
                    rho = raw[lower.tri(raw)], gamma2 = fixed(case$gamma2), phi = fixed(case$phi))
                start <- un_correlation(fit$rho, nlevels(endpoint))[present, present]
                reduced <- suppressWarnings(fit_model(!omitted, spec, modifyList(init, list(
                    tau2.init = fit$tau2[present], rho.init = start[lower.tri(start)])), trim = TRUE))
                padded <- diag(nlevels(endpoint))
                padded[present, present] <- un_correlation(reduced$rho, length(present))
                spec$tau2 <- numeric(nlevels(endpoint))
                spec$tau2[present] <- reduced$tau2
                spec$rho <- padded[lower.tri(padded)]
                spec$gamma2 <- reduced$gamma2
                spec$phi <- reduced$phi
            } else {
                reduced <- suppressWarnings(fit_model(!omitted, init = init))
                spec <- reduced
            }
            full <- suppressWarnings(fit_model(parameters = spec))
            design <- fit$X[omitted, , drop = FALSE]
            difference <- unname(coef(fit) - coef(reduced))
            error <- y[omitted] - drop(design %*% coef(reduced))
            error_covariance <- full$M[omitted, omitted] + design %*% vcov(reduced) %*% t(design)
            residual[omitted] <<- error
            standard_error[omitted] <<- sqrt(diag(error_covariance))
            list(coefficients = I(unname(coef(reduced))), first = unname(as.matrix(full$G)),
                 second = unname(as.matrix(full$H)), cook = sum(difference * solve(vcov(fit), difference)),
                 dfbetas = difference / sqrt(diag(vcov(full))), chi_squared = sum(error * solve(error_covariance, error)))
        })
        cook <- vapply(deleted, function(item) item$cook, numeric(1))
        dfbs <- do.call(rbind, lapply(deleted, function(item) unname(item$dfbetas)))
        chi_squared <- vapply(deleted, function(item) item$chi_squared, numeric(1))
        if (targets[[case$id]] == "fold") {
            residuals <- suppressWarnings(stats::rstudent(fit, cluster = cluster))
            index <- match(labels, residuals$cluster$slab)
            stopifnot(max(abs(cook - stats::cooks.distance(fit, cluster = cluster)[index])) < 1e-5,
                max(abs(dfbs - as.matrix(stats::dfbetas(fit, cluster = cluster))[index, , drop = FALSE])) < 1e-5,
                max(abs(residual - residuals$obs$resid)) < 1e-5,
                max(abs(standard_error - residuals$obs$se)) < 1e-5)
        }
        matrices <- lapply(deleted, function(item) item[c("coefficients", "first", "second")])
        return(list(labels = I(labels), deleted = matrices, cook = I(cook), dfbetas = dfbs,
            residuals = I(residual), residual_se = I(standard_error), studentized = I(residual / standard_error),
            cluster_chi_squared = I(chi_squared)))
    }
    if (!is.null(targets)) {
        intervals <- lapply(targets[[case$id]], function(target) {
            name <- target[[1L]]
            i <- target[[2L]]
            inputs <- list(object = fit, level = 90, control = list(tol = 1e-7))
            interval <- do.call(stats::confint, c(inputs, setNames(list(i), name)))
            list(parameter = paste0(name, ".", i), estimate = interval$random[1L, 1L],
                 bounds = I(unname(interval$random[1L, 2:3])), lower_sign = interval$lb.sign, upper_sign = interval$ub.sign)
        })
        return(list(intervals = intervals))
    }
    entries <- rbind(c(1, 1), c(1, 2), c(1, 4), c(1, 14), c(5, 6), c(11, 34), c(14, 70))
    list(effects = I(y), first = unname(as.matrix(fit$G)), second = unname(as.matrix(fit$H)),
         coefficients = I(unname(coef(fit))), covariance = unname(vcov(fit)),
         confidence_intervals = cbind(fit$ci.lb, fit$ci.ub), dfs = I(unname(fit$ddf)),
         likelihood = as.numeric(logLik(fit)), omnibus = fit$QM, qe = fit$QE,
         marginal_entries = I(as.matrix(fit$M)[entries]))
}

results <- lapply(cases, function(case) tryCatch(evaluate(case), error = function(err) {
    stop(case$id, ": ", conditionMessage(err))
}))
names(results) <- vapply(cases, function(case) case$id, character(1))
cat(jsonlite::toJSON(list(r_version = as.character(getRversion()),
    package_version = as.character(packageVersion("metafor")), results = results),
    auto_unbox = TRUE, digits = NA, pretty = TRUE, na = "null"), "\n", sep = "")
