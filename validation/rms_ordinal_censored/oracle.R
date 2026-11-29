args <- commandArgs(trailingOnly = TRUE)
stopifnot(length(args) == 1L)
specs <- jsonlite::read_json(args[1], simplifyVector = FALSE)
suppressPackageStartupMessages(library(rms))

CDF <- list(logistic = plogis, probit = pnorm, cloglog = function(x) -expm1(-exp(x)))
inverse <- list(logistic = qlogis, probit = qnorm, cloglog = function(p) log(-log1p(-p)))

compare <- function(spec) {
    set.seed(spec$seed)
    n <- 280L
    r <- seq_len(n)
    x <- cbind(x = sin(.26*r), z = cos(.7*r))
    h <- if (isTRUE(spec$offset)) .4 * cos(r / 7) else rep(0, n)
    eta <- drop(x %*% c(.55, -.35)) + h
    f <- CDF[[spec$family]]
    exceed <- f(outer(eta, c(1.15, .65, -.28, -1.16), "+"))
    y <- 1L + rowSums(exceed > runif(n))
    left <- right <- y
    ix <- which(r %% 5L == 0L)
    left[ix] <- pmax(1L, y[ix] - 1L)
    right[ix] <- pmin(5L, y[ix] + 1L)
    weights <- if (isTRUE(spec$weights)) ifelse(r %% 21L == 0, 0, .45 + r %% 7L / 4) else rep(1, n)
    if (isTRUE(spec$categorical)) {
        levels <- c("none", "mild", "moderate", "substantial", "severe")
        a <- factor(levels[left], levels = levels, ordered = TRUE)
        b <- factor(levels[right], levels = levels, ordered = TRUE)
    } else {
        levels <- c(0, 2, 4, 8, 10)
        ix <- which(r %% 7L == 0L & y < 5L)
        left[ix] <- 1L
        right[ix] <- y[ix]
        jx <- which(r %% 11L == 0L & y > 1L & !r %in% ix)
        left[jx] <- y[jx]
        right[jx] <- 5L
        a <- levels[left]
        b <- levels[right]
        a[ix] <- -Inf
        b[ix] <- levels[y[ix] + 1L]
        a[jx] <- levels[y[jx] - 1L]
        b[jx] <- Inf
    }
    penalty <- if (is.null(spec$penalty)) 0 else spec$penalty
    penalty_matrix <- penalty * diag(apply(x, 2, var))
    exact <- left == right
    start <- vapply(2:5, function(k) mean(left[exact] >= k), numeric(1))
    initial <- c(inverse[[spec$family]](start), 0, 0)
    public_fit <- function(y) rms::orm.fit(x, y, family = spec$family, offset = h, weights = weights,
                       penalty.matrix = penalty_matrix, initial = initial, maxit = 100,
                       eps = 4e-12, gradtol = 1e-8)
    label_error <- NULL
    if (is.factor(a)) {
        label_error <- tryCatch({public_fit(Ocens(a, b)); NULL}, error = conditionMessage)
        response <- Ocens(as.integer(a), as.integer(b))
    } else response <- Ocens(a, b)
    fit <- public_fit(response)
    stopifnot(!fit$fail, length(coef(fit)) == length(levels) - 1L + ncol(x))

    categories <- function(parameters) {
        alpha <- parameters[1:4]
        beta <- parameters[5:6]
        p <- f(outer(drop(x %*% beta) + h, alpha, "+"))
        cbind(1, p) - cbind(p, 0)
    }
    likelihood <- function(parameters, lo, hi) {
        probabilities <- categories(parameters)
        probabilities <- Reduce(`+`, lapply(seq_len(5L), function(j) probabilities[,j] * (lo <= j & j <= hi)))
        sum(weights * log(probabilities))
    }
    objective <- function(parameters, lo = left, hi = right) {
        if (any(diff(parameters[1:4]) >= 0)) return(1e20)
        -likelihood(parameters, lo, hi) + drop(.5 * crossprod(parameters[5:6], penalty_matrix %*% parameters[5:6]))
    }
    legacy_low <- left; legacy_high <- right
    if (is.numeric(a)) {
        legacy_low[is.infinite(b)] <- pmin(5L, left[is.infinite(b)] + 1L)
        legacy_high[is.infinite(a)] <- pmax(1L, right[is.infinite(a)] - 1L)
    }
    public <- unname(coef(fit))
    stopifnot(abs(2*objective(public, legacy_low, legacy_high) - tail(fit$deviance, 1L)) < 1e-8)

    opt <- optim(public, objective,
                 gr = function(theta) numDeriv::grad(objective, theta, method.args = list(d = .01, r = 5)),
                 method = "BFGS", control = list(reltol = 1e-15, maxit = 500L))
    stopifnot(opt$convergence == 0L)
    reference_covariance <- solve(numDeriv::hessian(objective, opt$par, method.args = list(d = .02, r = 5)))
    if (is.numeric(a)) {
        val <- function(x) if (is.finite(x)) x else as.character(x)
        lower <- lapply(a, val); upper <- lapply(b, val)
    } else {
        lower <- as.character(a); upper <- as.character(b)
    }
    result <- function(parameters, covariance, lo, hi) {
        list(parameters = parameters, covariance = unname(covariance), log_likelihood = likelihood(parameters, lo, hi),
             penalized_log_likelihood = -objective(parameters, lo, hi), probabilities = unname(categories(parameters)[1:5, ]))
    }
    list(id = spec$id, levels = levels, x = unname(x), lower = lower, upper = upper, offset = h, weights = weights,
         label_error = label_error,
         expected = list(open = result(opt$par, reference_covariance, left, right),
                         legacy = result(public, vcov(fit, intercepts = "all"), legacy_low, legacy_high)))
}

cat(jsonlite::toJSON(list(rms_version = as.character(packageVersion("rms")), cases = lapply(specs, compare)),
                     auto_unbox = TRUE, digits = NA, pretty = TRUE, null = "null"))
