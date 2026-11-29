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

independent <- function(parameters, family, link, data, design, center, w) {
    n_baseline <- if (family == "exponential") 1L else 2L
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

compare <- function(case) {
    design <- c("1", "x", "x + z")[[case$covariates + 1L]]
    data <- d
    response <- "cbind(left, right)"
    if (isTRUE(case$interval2)) {
        data$right[is.infinite(right)] <- NA_real_
        response <- "Surv(left, right, type = 'interval2')"
    }
    form <- as.formula(paste(response, "~", design))
    w <- if (isTRUE(case$weighted)) weights else rep(1, nrow(data))
    fit <- ic_par(form, data, model = case$model, dist = case$distribution, weights = w)
    coef <- coef(fit)
    encoded <- as.matrix(d[c("x", "z")[seq_len(case$covariates)]])
    loglik <- function(parameters) independent(parameters, case$distribution, case$model, d, encoded,
                                                as.numeric(fit$covarOffset), w)
    independent_covariance <- solve(-numDeriv::hessian(loglik, unname(coef)))
    target <- if (case$covariates) profile else NULL
    list(id = case$id, names = I(names(coef)), parameters = I(unname(coef)), covariance = unname(vcov(fit)),
         independent_covariance = unname(independent_covariance), independent_likelihood = loglik(unname(coef)),
         center = I(as.numeric(fit$covarOffset)), log_likelihood = fit$llk,
         event_probability = I(as.numeric(getFitEsts(fit, newdata = target, q = times))),
         quantiles = I(as.numeric(getFitEsts(fit, newdata = target, p = probabilities))),
         baseline_probability = I(as.numeric(getFitEsts(fit, q = times))),
         baseline_quantiles = I(as.numeric(getFitEsts(fit, p = probabilities))))
}

cat(jsonlite::toJSON(list(icenreg_version = as.character(packageVersion("icenReg")),
                         data = list(left = I(left), right = I(right), moderators = as.matrix(d[c("x", "z")]),
                                     weights = I(weights)),
                         prediction = list(times = I(times), probabilities = I(probabilities), moderators = as.matrix(profile)),
                         cases = lapply(cases, compare)),
                     auto_unbox = TRUE, digits = NA, null = "null", na = "null", pretty = TRUE), "\n", sep = "")
