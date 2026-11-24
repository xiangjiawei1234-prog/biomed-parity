args <- commandArgs(trailingOnly = TRUE)
stopifnot(length(args) == 1)
spec <- jsonlite::fromJSON(args[1], simplifyVector = FALSE)
suppressPackageStartupMessages(library(survival))

calculate <- function(spec) {
    set.seed(spec$seed)
    n <- 13L * spec$n_strata
    i <- seq_len(n)
    times <- if (isTRUE(spec$ties)) {
        rep(c(.5, 1, 1, 1, 2, 2, 3, 3.5, 4, 4, 4, 5, 6), spec$n_strata)
    } else i / 2
    group <- rep(LETTERS[seq_len(spec$n_strata)], each = 13)
    event <- rep(c(1L, 0L, 1L, 0L, 0L, 0L, 2L, 1L, 0L, 0L, 2L, 1L, 2L), spec$n_strata)
    if (isTRUE(spec$empty_stratum)) event[group == tail(group, 1)] <- 1L + i[group == tail(group, 1)] %% 2L
    if (isTRUE(spec$all_observed)) event <- 1L + i %% 2L
    rows <- sample(i)
    d <- data.frame(t = times[rows], censored = event[rows] == 0L, group = group[rows],
                    x = (sin(.42 * i) + cos(1.05 * i) / 5)[rows], z = sin(.74 * i + .2)[rows])
    covariates <- c("x", "z")[seq_len(spec$dimensions)]
    terms <- c(covariates, if (spec$n_strata > 1) "strata(group)")
    rhs <- if (length(terms)) paste(terms, collapse = "+") else "1"
    formula <- as.formula(paste("Surv(t, censored) ~", rhs))
    horizon <- if (isTRUE(spec$ties)) c(.4, 1, 2, 4, 6) else c(.3, 1, 2.25, 4, 6.5)
    events <- event[rows]
    sensitivity <- outer((cos(.3 * rows) - .45) / 2, seq_along(horizon)^.3)
    for (j in seq_along(horizon)) {
        known <- d$t > horizon[j] | (d$t <= horizon[j] & events > 0)
        sensitivity[!known, j] <- 0
    }
    if (isTRUE(spec$empty_stratum)) sensitivity[d$group != "A", 3L] <- 0

    estimate <- function(weights) {
        current <- transform(d, wt = weights)
        local_formula <- formula
        environment(local_formula) <- environment()
        fit <- coxph(local_formula, data = current, weights = wt, ties = "efron", robust = FALSE, model = TRUE,
                     control = coxph.control(eps = 1e-13, toler.chol = 1e-15))
        beta <- unname(coef(fit))
        # With no reverse events, prediction uses the zero baseline and the
        # unidentified coefficients can be represented by a constant zero.
        if (!any(d$censored)) beta[] <- 0
        hazard <- basehaz(fit, centered = FALSE)
        if (is.null(hazard$strata)) hazard$strata <- unique(d$group)
        risk <- if (length(covariates)) exp(drop(as.matrix(d[covariates]) %*% beta)) else rep(1, n)
        latent <- vapply(horizon, function(stop) {
            vapply(i, function(k) {
                curve <- hazard[hazard$strata == d$group[k], , drop = FALSE]
                if (d$t[k] <= stop && events[k] == 0L) return(0)
                include <- if (d$t[k] <= stop) curve$time < d$t[k] else curve$time <= stop
                risk[k] * tail(c(0, curve$hazard[include]), 1)
            }, 0)
        }, numeric(n))
        list(latent = latent, beta = beta, functional = colSums(sensitivity * latent))
    }
    base <- estimate(rep(1, n))
    reweighted <- function(k, step) {
        w <- rep(1, n)
        w[k] <- 1 + step
        fit <- estimate(w)
        c(fit$functional, fit$beta)
    }
    derived <- t(vapply(i, function(k) {
        step <- 4e-4
        full <- (reweighted(k, step) - reweighted(k, -step)) / (2 * step)
        half <- (reweighted(k, step / 2) - reweighted(k, -step / 2)) / step
        (4 * half - full) / 3
    }, numeric(length(horizon) + length(covariates))))
    cols <- seq_along(horizon)
    weights <- exp(base$latent)
    for (j in cols) weights[d$t <= horizon[j] & events == 0L, j] <- 0
    list(id = spec$id, time = d$t, status = events, groups = d$group,
         covariates = if (length(covariates)) as.matrix(d[covariates]) else NULL,
         horizon = horizon, sensitivity = unname(sensitivity), weights = unname(weights),
         influence = unname(derived[, cols]), coefficient_derivative = unname(derived[, -cols, drop = FALSE]))
}

out <- list(R = as.character(getRversion()), survival = as.character(packageVersion("survival")),
            cases = lapply(spec, calculate))
cat(jsonlite::toJSON(out, auto_unbox = TRUE, pretty = TRUE, digits = NA, null = "null"), "\n", sep = "")
