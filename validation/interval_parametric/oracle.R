args <- commandArgs(trailingOnly = TRUE)
if (length(args) != 1L) stop("usage: Rscript oracle.R cases.json")
suppressPackageStartupMessages(library(icenReg))
cases <- jsonlite::fromJSON(args[1], simplifyVector = FALSE)
set.seed(2026)
n <- 120L
i <- seq_len(n)
x <- ((i * 7L) %% 31L - 15) / 7 + 0.2
z <- as.numeric(i %% 3L == 0L)
latent <- exp(0.72 - 0.25 * x + 0.29 * z) * rweibull(n, 1.8)
left <- floor(latent * 4) / 4
right <- left + 0.25
left[right <= 0.65] <- 0
right[left > 3.50] <- Inf
left[is.infinite(right)] <- 3.5
exact <- i %% 5L == 0L & is.finite(right) & left > 0
left[exact] <- right[exact] <- latent[exact]
narrow <- i %% 17L == 0L & is.finite(right)
left[narrow] <- latent[narrow] - 2e-7
right[narrow] <- latent[narrow] + 6e-7
weights <- ifelse(i %% 13L == 0L, 0, 0.35 + ((i * 11L) %% 9L) / 6)
d <- data.frame(left, right, x, z)
profile <- data.frame(x = c(-0.6, 0.3, 1.1, -0.2), z = c(0, 1, 1, 0))
times <- c(.3, 1.2, 2.9, 6)
probabilities <- c(.02, .3, .72, .96)

make_general_gamma <- function(shape, seed) {
    set.seed(seed)
    size <- shape^-2
    logtime <- 0.68 - 0.20 * x + 0.25 * z + 0.64 * log(rgamma(n, size) / size) / shape
    time <- exp(logtime)
    left <- floor(time * 5) / 5
    right <- left + 0.20
    left[right <= 0.5] <- 0
    right[left > 7] <- Inf
    left[is.infinite(right)] <- 7
    exact <- i %% 3L == 0L & is.finite(right)
    left[exact] <- right[exact] <- time[exact]
    data.frame(left, right, x, z)
}

datasets <- list(positive = make_general_gamma(0.85, 912),
                 negative = make_general_gamma(-0.85, 495))

independent <- function(parameters, family, link, data, design, center, w) {
    n_baseline <- switch(family, exponential = 1L, generalgamma = 3L, 2L)
    eta <- (design - rep(center, each = nrow(data))) %*% parameters[-seq_len(n_baseline)]
    multiplier <- exp(as.numeric(eta))
    distribution <- function(time, ratio) {
        t <- if (link == "aft") time / ratio else time
        if (family == "exponential") {
            args <- list(rate = exp(-parameters[1]))
            cdf <- do.call(pexp, c(list(t), args))
            survival <- do.call(pexp, c(list(t, lower.tail = FALSE), args))
            density <- do.call(dexp, c(list(t), args))
        } else if (family == "weibull") {
            shape <- exp(parameters[1]); scale <- exp(parameters[2])
            cdf <- pweibull(t, shape, scale)
            survival <- pweibull(t, shape, scale, lower.tail = FALSE)
            density <- dweibull(t, shape, scale)
        } else if (family == "loglogistic") {
            shape <- exp(parameters[2])
            z <- (log(t) - parameters[1]) * shape
            cdf <- plogis(z)
            survival <- plogis(-z)
            density <- dlogis(z) * shape / t
        } else if (family == "gamma") {
            shape <- exp(parameters[1]); scale <- exp(parameters[2])
            cdf <- pgamma(t, shape, scale = scale)
            survival <- pgamma(t, shape, scale = scale, lower.tail = FALSE)
            density <- dgamma(t, shape, scale = scale)
        } else if (family == "generalgamma" && parameters[3] != 0) {
            scale <- exp(parameters[2])
            shape <- parameters[3]
            size <- shape^-2
            argument <- size * exp(shape * (log(t) - parameters[1]) / scale)
            cdf <- pgamma(argument, size, lower.tail = shape > 0)
            survival <- pgamma(argument, size, lower.tail = shape < 0)
            density <- exp(dgamma(argument, size, log = TRUE) + log(argument) + log(abs(shape)) - log(scale) - log(t))
        } else {
            scale <- exp(parameters[2])
            cdf <- plnorm(t, parameters[1], scale)
            survival <- plnorm(t, parameters[1], scale, lower.tail = FALSE)
            density <- dlnorm(t, parameters[1], scale)
        }
        if (link == "ph") {
            density <- density * ratio * survival^(ratio - 1)
            survival <- survival^ratio
        } else if (link == "po") {
            total <- cdf + ratio * survival
            density <- ratio * density / total^2
            survival <- ratio * survival / total
        } else {
            density <- density / ratio
        }
        list(density = density, survival = survival)
    }
    exact <- data$right - data$left < 1e-6
    lower <- distribution(data$left[!exact], multiplier[!exact])$survival
    upper <- distribution(data$right[!exact], multiplier[!exact])$survival
    loglik <- sum(w[!exact] * log(lower - upper))
    midpoint <- (data$left[exact] + data$right[exact]) / 2
    loglik + sum(w[exact] * log(distribution(midpoint, multiplier[exact])$density))
}

general_gamma_quantile <- function(p, parameters, ratio, link, reverse = FALSE) {
    if (link == "ph") p <- -expm1(log1p(-p) / ratio)
    if (link == "po") p <- plogis(qlogis(p) + log(ratio))
    shape <- parameters[3]
    if (shape == 0) {
        prediction <- qlnorm(p, parameters[1], exp(parameters[2]))
    } else {
        size <- shape^-2
        lower_tail <- xor(shape > 0, reverse)
        prediction <- exp(parameters[1] + exp(parameters[2]) * log(qgamma(p, size, lower.tail = lower_tail) / size) / shape)
    }
    if (link == "aft") prediction <- prediction * ratio
    prediction
}

compare <- function(case) {
    design <- c("1", "x", "x + z")[[case$covariates + 1L]]
    training <- if (is.null(case$dataset)) d else datasets[[case$dataset]]
    data <- training
    response <- "cbind(left, right)"
    if (isTRUE(case$interval2)) {
        data$right[is.infinite(data$right)] <- NA_real_
        response <- "Surv(left, right, type = 'interval2')"
    }
    form <- as.formula(paste(response, "~", design))
    w <- if (isTRUE(case$weighted)) weights else rep(1, nrow(data))
    fit <- ic_par(form, data, model = case$model, dist = case$distribution, weights = w)
    coef <- coef(fit)
    vars <- c("x", "z")[seq_len(case$covariates)]
    encoded <- as.matrix(training[vars])
    loglik <- function(parameters) independent(parameters, case$distribution, case$model, training, encoded,
                                                as.numeric(fit$covarOffset), w)
    parameters <- unname(coef)
    covariance <- unname(vcov(fit))
    likelihood <- fit$llk
    target <- if (case$covariates) profile else NULL
    extras <- list()
    if (case$distribution == "generalgamma") {
        public_probability <- as.numeric(getFitEsts(fit, newdata = target, q = times))
        public_quantile <- as.numeric(getFitEsts(fit, newdata = target, p = probabilities))
        parameters[3] <- exp(parameters[3])
        covariance[3, ] <- covariance[3, ] * parameters[3]
        covariance[, 3] <- covariance[, 3] * parameters[3]
        if (!isTRUE(case$positive_shape)) {
            lognormal <- ic_par(form, data, model = case$model, dist = "lnorm", weights = w)
            seed <- append(unname(coef(lognormal)), -0.5, after = 2L)
            objective <- function(par) -loglik(par)
            solution <- optim(seed, objective, gr = function(par) numDeriv::grad(objective, par),
                              method = "BFGS", control = list(reltol = 1e-14, maxit = 1000L))
            stopifnot(solution$convergence == 0L, solution$par[3] < 0)
            parameters <- solution$par
            # Refine the stationary point independently of optim's relative objective stop.
            for (iteration in seq_len(2L)) {
                parameters <- parameters - solve(numDeriv::hessian(objective, parameters),
                                                 numDeriv::grad(objective, parameters))
            }
            likelihood <- loglik(parameters)
            covariance <- NULL
        }

        # The fitter stores log(Q), whereas public prediction reads raw Q.
        # Pass the actual fitted baseline parameters through its prediction path.
        fit$baseline <- setNames(parameters[1:3], names(fit$baseline))
        fit$reg_pars <- setNames(parameters[-(1:3)], names(fit$reg_pars))
        eta <- sweep(as.matrix(profile[vars]), 2, as.numeric(fit$covarOffset), "-") %*% parameters[-(1:3)]
        ratio <- as.vector(exp(eta))
        prediction <- general_gamma_quantile(probabilities, parameters, ratio, case$model)
        baseline_prediction <- general_gamma_quantile(probabilities, parameters, 1, case$model)
        extras <- list(
            public_log_shape = unname(coef[3]),
            public_event_probability = I(public_probability),
            public_quantiles = I(public_quantile),
            public_raw_shape_quantiles = I(as.numeric(getFitEsts(fit, newdata = target, p = probabilities))),
            public_raw_shape_reference_quantiles = I(general_gamma_quantile(probabilities, parameters, ratio,
                                                                           case$model, parameters[3] > 0))
        )
    } else {
        prediction <- as.numeric(getFitEsts(fit, newdata = target, p = probabilities))
        baseline_prediction <- as.numeric(getFitEsts(fit, p = probabilities))
    }
    independent_covariance <- solve(-numDeriv::hessian(loglik, parameters))
    c(list(id = case$id, names = I(names(coef)), parameters = I(parameters), covariance = covariance,
         independent_covariance = unname(independent_covariance), independent_likelihood = loglik(parameters),
         center = I(as.numeric(fit$covarOffset)), log_likelihood = likelihood,
         event_probability = I(as.numeric(getFitEsts(fit, newdata = target, q = times))),
         quantiles = I(prediction),
         baseline_probability = I(as.numeric(getFitEsts(fit, q = times))),
         baseline_quantiles = I(baseline_prediction)), extras)
}

package_data <- function(frame) {
    list(left = I(frame$left), right = I(frame$right), moderators = as.matrix(frame[c("x", "z")]), weights = I(weights))
}

gamma_tails <- lapply(c(0.65, 2.5, 35, 1100), function(shape) {
    points <- c(1e-200, .02, .9, 120, 1000, 8000)
    list(shape = shape, points = I(points),
         log_cdf = I(pgamma(points, shape, log.p = TRUE)),
         log_survival = I(pgamma(points, shape, lower.tail = FALSE, log.p = TRUE)),
         log_kernel = I(dgamma(points, shape, log = TRUE) + log(points)))
})

gamma_tail_predictions <- lapply(list(c(35, 1e-220, 500), c(2.5, 0.992, -8)), function(case) {
    shape <- case[1]; p <- case[2]; eta <- case[3]; scale <- 1.3
    log_hazard <- log(-log1p(-p)) - eta
    q <- if (log_hazard < -36) {
        qgamma(log_hazard, shape, scale = scale, log.p = TRUE)
    } else {
        qgamma(-exp(log_hazard), shape, scale = scale, lower.tail = FALSE, log.p = TRUE)
    }
    list(shape = shape, probability = p, eta = eta, scale = scale, quantile = q)
})

general_gamma_limit <- lapply(c(-.8, -1e-6, 0, 1e-6, .8), function(shape) {
    location <- 0.3; scale <- 0.9
    points <- exp(location + scale * c(-6, -1.4, 0, 0.3, 2, 7))
    if (shape == 0) {
        log_cdf <- plnorm(points, location, scale, log.p = TRUE)
        log_survival <- plnorm(points, location, scale, lower.tail = FALSE, log.p = TRUE)
        log_density <- dlnorm(points, location, scale, log = TRUE)
    } else {
        size <- shape^-2
        argument <- size + size * expm1(shape * (log(points) - location) / scale)
        log_cdf <- pgamma(argument, size, lower.tail = shape > 0, log.p = TRUE)
        log_survival <- pgamma(argument, size, lower.tail = shape < 0, log.p = TRUE)
        log_density <- dgamma(argument, size, log = TRUE) + log(argument) + log(abs(shape)) - log(scale) - log(points)
    }
    list(shape = shape, location = location, scale = scale, points = I(points),
         log_cdf = I(log_cdf), log_survival = I(log_survival), log_density = I(log_density))
})

cat(jsonlite::toJSON(list(icenreg_version = as.character(packageVersion("icenReg")),
                         data = package_data(d), datasets = lapply(datasets, package_data),
                         prediction = list(times = I(times), probabilities = I(probabilities), moderators = as.matrix(profile)),
                         cases = lapply(cases, compare), gamma_tails = gamma_tails,
                         gamma_tail_predictions = gamma_tail_predictions, general_gamma_limit = general_gamma_limit),
                     auto_unbox = TRUE, digits = NA, null = "null", na = "null", pretty = TRUE), "\n", sep = "")
