suppressPackageStartupMessages(library(survey))
Surv <- survival::Surv
strata <- survival::strata

units <- expand.grid(patient = 1:6, clinic = 1:3, region = 1:2, KEEP.OUT.ATTRS = FALSE)
i <- seq_len(nrow(units))
units$start <- (i * 3L) %% 5L
units$split <- units$start + 1 + i %% 3L
units$stop <- units$split + 1 + (i * 3L) %% 7L
units$x1 <- ((i * 11L) %% 23L - 11) / 5
units$x2 <- as.numeric(i %% 4L >= 2L)
units$event <- as.integer(i %% 5L != 0L)
units$group <- ifelse(i %% 2L == 0L, "A", "B")
units$include <- units$region == 1L | (units$clinic != 3L & i %% 4L != 1L)
units$p1 <- ifelse(units$region == 1L, .5, .75)
units$p2 <- ifelse(units$clinic == 2L, .75, .5)
units$w <- (.8 + i %% 9L / 10) / (units$p1 * units$p2)
units$constant <- 1L
before <- transform(units, stop = split, event = 0L)
after <- transform(units, start = split, x1 = x1 + (i %% 5L - 1) / 3)
data <- rbind(before[i %% 6L != 1L, ], after)
# Align a few risk boundaries using the same time-fix step as coxph.
data$start[c(6L, 22L)] <- data$start[c(6L, 22L)] + 1e-9
profile <- as.matrix(data.frame(x1 = c(-.6, .2, 1.1), x2 = c(0, 1, 0)))
grid <- c(0, 2, 4, 5, 6, 8, 10, 12, 20)

pack_curve <- function(time, cumulative, variance = NULL) {
    list(time = I(unname(time)), cumulative_hazard = unname(cumulative), survival = unname(exp(-cumulative)),
         variance_log_survival = unname(variance),
         standard_errors = if (!is.null(variance)) unname(exp(-cumulative) * sqrt(variance)) else NULL)
}

compare <- function(id, ties, multistage = FALSE, domain = FALSE, model_strata = FALSE, origin = 0) {
    data <- transform(data, start = start - origin, stop = stop - origin)
    grid <- grid - origin
    units <- c("clinic", if (multistage) "patient")
    strata_cols <- c("region", if (multistage) "constant")
    fractions <- c("p1", if (multistage) "p2")
    design <- svydesign(ids = reformulate(units), strata = reformulate(strata_cols), fpc = reformulate(fractions),
                        weights = ~w, data = data, nest = TRUE)
    formula <- if (model_strata) Surv(start, stop, event) ~ x1 + x2 + strata(group) else
        Surv(start, stop, event) ~ x1 + x2
    if (domain) design <- design[data$include, ]
    fit <- do.call(svycoxph, list(formula, design = design, method = ties))
    bounds <- exp(confint(fit))
    invisible(capture.output(coefficient_table <- summary(fit)$coefficients))
    d <- model.frame(design)
    prediction <- as.data.frame(profile)
    group <- if (model_strata) c("A", "B", "A") else rep("all", nrow(profile))
    d$group <- if (model_strata) d$group else "all"
    x <- as.matrix(d[c("x1", "x2")])

    # Full R refits of perturbed weights verify the joint derivative of each hazard,
    # independently of both survey's curve internals and Python's fitted influence.
    predict_hazard <- function(weights) {
        weighted_data <- d
        weighted_data$w <- weights
        fit <- survival::coxph(formula, data = weighted_data, weights = w, ties = ties, y = TRUE,
                               control = survival::coxph.control(eps = 1e-12, toler.chol = 1e-14))
        y <- fit$y
        risk <- weights * exp(drop(x %*% coef(fit)))
        relative <- exp(drop(profile %*% coef(fit)))
        t(vapply(seq_len(nrow(profile)), function(i) {
            stratum <- d$group == group[i]
            failure <- stratum & y[, "status"] == 1L
            times <- sort(unique(y[failure, "stop"]))
            increments <- vapply(times, function(t) {
                sum(weights[failure & y[, "stop"] == t]) /
                    sum(risk[stratum & y[, "start"] < t & y[, "stop"] >= t])
            }, numeric(1))
            relative[i] * vapply(grid, function(t) sum(increments[times <= t]), numeric(1))
        }, numeric(length(grid))))
    }
    cumulative <- predict_hazard(d$w)
    step <- 3e-5
    derivative <- t(vapply(seq_len(nrow(d)), function(i) {
        perturbation <- rep(0, nrow(d))
        perturbation[i] <- step
        (as.numeric(predict_hazard(d$w * (1 + perturbation))) -
         as.numeric(predict_hazard(d$w * (1 - perturbation)))) / (2 * step)
    }, numeric(length(cumulative))))
    cov <- survey::svyrecvar(derivative, design$cluster, design$strata, design$fpc)
    variance <- matrix(diag(cov), nrow = nrow(profile))
    r_curves <- NULL
    if (!model_strata) {
        r_curves <- lapply(c(FALSE, TRUE), function(se) {
            curves <- predict(fit, prediction, type = "curve", se = se)
            cumhaz <- -log(do.call(rbind, lapply(curves, "[[", "surv")))
            varlog <- if (se) do.call(rbind, lapply(curves, "[[", "varlog")) else NULL
            pack_curve(curves[[1]]$time, cumhaz, varlog)
        })
        names(r_curves) <- c("point", "variance")
    }
    list(id = id, input = list(start = data$start, time = data$stop, status = data$event, weights = data$w,
         covariates = as.matrix(data[c("x1", "x2")]), psu = as.matrix(data[units]),
         strata = as.matrix(data[strata_cols]), fpc = as.matrix(data[fractions]),
         subset = if (domain) data$include else NULL, model_strata = if (model_strata) data$group else NULL,
         ties = ties), fit = list(coefficients = unname(coef(fit)), covariance = unname(vcov(fit)),
         naive_covariance = unname(fit$inv.info), standard_errors = unname(sqrt(diag(vcov(fit)))),
         hazard_ratios = unname(exp(coef(fit))), lower_hazard_ratios = unname(bounds[, 1]),
         upper_hazard_ratios = unname(bounds[, 2]), pvalues = unname(coefficient_table[, "Pr(>|z|)"]),
         log_likelihood = fit$ll[2], null_log_likelihood = fit$ll[1],
         design_df = fit$degf.resid + length(coef(fit)) - 1L, residual_df = fit$degf.resid),
         prediction = list(covariates = profile, model_strata = if (model_strata) group else NULL,
                           native = pack_curve(grid, cumulative, variance), survey = r_curves))
}

out <- list(compare("efron-delayed", "efron"), compare("breslow-delayed", "breslow"),
            compare("two-stage-domain-strata", "efron", TRUE, TRUE, TRUE),
            compare("signed-calendar", "efron", origin = 9.5))
encode <- function(value) jsonlite::toJSON(value, auto_unbox = TRUE, digits = NA, null = "null", na = "null")
cat('{"survey":', encode(as.character(packageVersion("survey"))),
    ', "survival":', encode(as.character(packageVersion("survival"))),
    ', "cases":[\n', paste(vapply(out, encode, character(1)), collapse = ',\n'), '\n]}\n', sep = "")
