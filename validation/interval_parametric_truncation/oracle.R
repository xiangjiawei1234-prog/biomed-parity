suppressPackageStartupMessages(library(flexsurv))

baseline <- function(time, a, family, kind) {
    fn <- switch(family, exponential = "exp", weibull = "weibull", loglogistic = "llogis",
                 lnorm = "lnorm", gamma = "gamma", generalgamma = "gengamma")
    parameters <- switch(family, exponential = list(rate = exp(-a[1])),
        loglogistic = list(shape = exp(a[2]), scale = exp(a[1])),
        lnorm = list(meanlog = a[1], sdlog = exp(a[2])),
        generalgamma = list(mu = a[1], sigma = exp(a[2]), Q = a[3]),
        list(shape = exp(a[1]), scale = exp(a[2])))
    do.call(paste0(kind, fn), c(list(time), parameters))
}

values <- function(time, x, optimum, family, link, density = FALSE) {
    eta <- x * tail(optimum, 1)
    a <- head(optimum, -1)
    clock <- if (link == "aft") time * exp(-eta) else time
    f <- baseline(clock, a, family, "p")
    if (!density) {
        return(switch(link, aft = f, po = plogis(qlogis(f) - eta), ph = -expm1(log1p(-f) * exp(eta))))
    }
    d <- baseline(clock, a, family, "d")
    switch(link, aft = d * exp(-eta), po = d * exp(eta) / (f + exp(eta) * (1-f))^2,
           ph = d * exp(eta) * (1-f)^(exp(eta)-1))
}

quantile <- function(p, x, optimum, family, link) {
    eta <- x * tail(optimum, 1)
    a <- head(optimum, -1)
    adjusted <- switch(link, aft = p, po = plogis(qlogis(p) + eta), ph = -expm1(log1p(-p) * exp(-eta)))
    baseline(adjusted, a, family, "q") * if (link == "aft") exp(eta) else 1
}

trial <- function(id, family, link, target, scenario) {
    set.seed(1781)
    i <- seq_len(180L)
    x <- 0.4 + ((i * 11L) %% 41L - 20) / 10
    centered <- x - mean(x)
    entry <- if (scenario == "right") rep(0, length(i)) else 0.21 + ((i * 13L) %% 31L) / 22
    truncation <- if (scenario == "left") rep(Inf, length(i)) else 3 + ((i * 3L) %% 29L) / 12
    from <- values(entry, centered, target, family, link)
    to <- values(truncation, centered, target, family, link)
    event <- quantile(from + runif(length(i)) * (to - from), centered, target, family, link)
    weights <- if (scenario == "mixed") ifelse(i %% 17L == 0L, 0, 0.4 + i %% 9L / 7) else rep(1, length(i))
    left <- right <- event
    if (scenario == "mixed") {
        left[i %% 4L == 1L] <- floor(event[i %% 4L == 1L] / .4) * .4
        right[i %% 4L == 1L] <- left[i %% 4L == 1L] + .4
        left[i %% 4L == 2L] <- 0
        right[i %% 4L == 3L] <- Inf
        left[i %% 4L == 0L] <- event[i %% 4L == 0L] - 2e-7
        right[i %% 4L == 0L] <- event[i %% 4L == 0L] + 6e-7
    } else if (scenario == "left") {
        censored <- i %% 4L == 0L
        left[censored] <- entry[censored] + .65 * (event[censored] - entry[censored])
        right[censored] <- Inf
    }
    exact <- right - left < 1e-6
    low <- pmax(left, entry)
    high <- pmin(right, truncation)
    nll <- function(a) {
        prob <- numeric(length(i))
        prob[exact] <- values((left[exact] + right[exact]) / 2, centered[exact], a, family, link, TRUE)
        prob[!exact] <- values(high[!exact], centered[!exact], a, family, link) -
            values(low[!exact], centered[!exact], a, family, link)
        mass <- values(truncation, centered, a, family, link) - values(entry, centered, a, family, link)
        if (any(!is.finite(prob/mass) | prob/mass <= 0)) return(1e50)
        -sum(weights * (log(prob) - log(mass)))
    }
    gradient <- function(a) numDeriv::grad(nll, a)
    fit <- optim(target, nll, gradient, method = "BFGS", control = list(reltol = 1e-14, maxit = 500))
    if (max(abs(gradient(fit$par))) > 5e-5) stop("R fit did not converge: ", id)
    covariance <- solve(numDeriv::hessian(nll, fit$par))
    public <- NULL
    if (scenario != "mixed") {
        dist <- if (family == "exponential") "exp" else "weibullPH"
        shape <- if (family == "exponential") 1 else exp(target[1])
        log_rate <- -shape * target[length(target)-1] - mean(x) * tail(target, 1)
        inits <- c(if (family == "weibull") shape, exp(log_rate), tail(target, 1))
        # Nelder–Mead compares the public likelihood without its analytic derivatives.
        control <- list(reltol = 1e-13, maxit = 2000)
        ref <- if (scenario == "right")
            flexsurvreg(Surv(left, exact) ~ x, dist = dist, rtrunc = truncation, inits = inits,
                        method = "Nelder-Mead", control = control, hessian = FALSE,
                        hess.control = list(numeric = TRUE)) else
            flexsurvreg(Surv(entry, left, exact) ~ x, dist = dist, rtrunc = truncation, inits = inits,
                        method = "Nelder-Mead", control = control, hessian = FALSE,
                        hess.control = list(numeric = TRUE))
        a <- coef(ref)
        shape <- if (family == "exponential") 1 else exp(a[["shape"]])
        log_scale <- -(a[[if (family == "exponential") "rate" else "scale"]] + mean(x) * a[["x"]]) / shape
        params <- if (family == "exponential") c(log_scale, a[["x"]]) else c(log(shape), log_scale, a[["x"]])
        public <- list(parameters = I(params), log_likelihood = ref$loglik)
    }
    profile <- c(-.4, .5, 1.4, -.2)
    start <- c(.25, .6, 1.1, .5)
    stop <- c(2.8, 3.4, 5, Inf)
    time <- c(.18, 1.8, 5.5, 2.6)
    p <- c(.19, .45, .85, .96)
    from <- values(start, profile - mean(x), fit$par, family, link)
    to <- values(stop, profile - mean(x), fit$par, family, link)
    probability <- (values(pmin(pmax(time, start), stop), profile - mean(x), fit$par, family, link) - from) / (to - from)
    predicted_quantile <- quantile(from + p * (to - from), profile - mean(x), fit$par, family, link)
    list(id = id, distribution = family, model = link, data = list(left = left, right = right, x = x, weights = weights,
         entry = entry, right_truncation = truncation), parameters = I(fit$par), covariance = unname(covariance),
         center = mean(x), log_likelihood = -fit$value, public = public,
         prediction = list(x = profile, time = time, entry = start, right_truncation = stop, p = p,
                           event_probability = probability, quantile = predicted_quantile))
}

cases <- list(
    trial("delayed-entry", "weibull", "ph", c(log(1.8), log(2.7), .37), "left"),
    trial("right-truncation", "exponential", "ph", c(log(2.6), .37), "right"),
    trial("both-truncations", "weibull", "ph", c(log(1.8), log(2.7), .37), "both"),
    trial("weibull-ph", "weibull", "ph", c(log(1.8), log(2.7), .37), "mixed"),
    trial("loglogistic-po", "loglogistic", "po", c(log(2.3), log(3.1), .43), "mixed"),
    trial("lognormal-aft", "lnorm", "aft", c(log(2), log(.58), -.31), "mixed"),
    trial("gamma-po", "gamma", "po", c(log(3.2), log(.7), .40), "mixed"),
    trial("generalized-gamma-aft", "generalgamma", "aft", c(log(2), log(.55), -.55, -.32), "mixed")
)
cat('{"flexsurv_version":', jsonlite::toJSON(as.character(packageVersion("flexsurv")), auto_unbox = TRUE),
    ',\n"cases":[\n', paste(vapply(cases, jsonlite::toJSON, character(1), auto_unbox = TRUE,
                                     null = "null", na = "null", digits = NA), collapse = ',\n'), '\n]}\n', sep = "")
