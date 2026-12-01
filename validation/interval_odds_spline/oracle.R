args <- commandArgs(trailingOnly = TRUE)
cases <- jsonlite::read_json(args[[1L]], simplifyVector = FALSE)
ns <- asNamespace("regPOspline")
I <- function(x, order, knots) t(ns$Ispline(x, order, knots))
M <- function(x, order, knots) t(ns$Mspline(x, order, knots))

synthetic <- function(case) {
    i <- seq_len(case$n)
    x <- cbind(sin(i * 1.8) + (i %% 7 - 3) / 6, as.numeric((i * 17) %% 13 < 6))
    entry <- if (case$delayed) .08 + ((i * 37) %% 29) / 55 else rep(0, length(i))
    rate <- 1.1 * exp(drop(x %*% c(.5, -.25)))
    u <- ((i * 331) %% 997 + 1) / 999
    event <- ((1 + rate * entry) / u - 1) / rate
    last <- 1.6 + ((i * 67) %% 19) / 11
    censored <- event > last
    exact <- !censored & i %% 4 == 0
    left <- ifelse(censored, last, ifelse(exact, event, floor(event * 3) / 3))
    right <- ifelse(censored, Inf, ifelse(exact, event, pmin(left + 1 / 3, last)))
    weights <- if (case$weighted) ifelse(i %% 37 == 0, 0, .5 + ((i * 9) %% 7) / 8) else rep(1, length(i))
    list(left = left, right = right, entry = entry, x = x, w = weights)
}

reference <- function(data, order, knots) {
    keep <- data$w > 0
    left <- pmax(data$entry, data$left)[keep]
    right <- data$right[keep]
    x <- as.matrix(data$x[keep, , drop = FALSE])
    entry <- data$entry[keep]
    weights <- data$w[keep]
    event <- is.finite(right)
    exact <- left == right
    p <- ncol(x)
    k <- length(knots) + order - 2L
    a <- I(left, order, knots)
    b <- matrix(0, length(left), k)
    b[event, ] <- I(right[event], order, knots)
    entered <- I(entry, order, knots)
    d <- b[event, , drop = FALSE] - a[event, , drop = FALSE]
    d[exact[event], ] <- M(left[exact], order, knots)

    # Direct R likelihood and score, with the information computed by optimHess.
    evaluate <- function(parameters) {
        eta <- drop(x %*% parameters[seq_len(p)])
        e <- exp(eta)
        g <- parameters[p + seq_len(k)]
        odds <- function(basis) 1 + e * drop(basis %*% g)
        l <- odds(a)
        r <- odds(b)
        en <- odds(entered)
        v <- drop(d %*% g)
        if (any(v <= 0 | !is.finite(v)) || any(c(l, r, en) <= 0 | !is.finite(c(l, r, en)))) {
            return(list(value = Inf, gradient = rep(0, p + k)))
        }
        ll <- log(en) - log(l) - log(r)
        ll[event] <- ll[event] + eta[event] + log(v)
        slope <- crossprod(x, weights * (event + 1 / l + 1 / r - 1 / en - 1))
        spline <- crossprod(d, weights[event] / v) + crossprod(entered, weights * e / en) -
            crossprod(a, weights * e / l) - crossprod(b, weights * e / r)
        list(value = -sum(weights * ll), gradient = -c(slope, spline))
    }
    total <- sum(weights)
    fn <- function(q) evaluate(q)$value / total
    gr <- function(q) evaluate(q)$gradient / total
    # Log parameters make the near-interior optimum easy to locate; a
    # constrained refinement can also put genuine inactive terms at zero.
    map <- function(q) c(q[seq_len(p)], exp(q[-seq_len(p)]))
    start <- optim(c(rep(0, p), rep(0, k)), function(q) fn(map(q)),
                   function(q) gr(map(q)) * c(rep(1, p), exp(q[-seq_len(p)])),
                   method = "BFGS", control = list(maxit = 2500, reltol = 2e-15))
    scaled <- pmax(1, abs(map(start$par)))
    optimum <- nlminb(map(start$par) / scaled, function(q) fn(q * scaled),
                      function(q) gr(q * scaled) * scaled,
                      lower = c(rep(-Inf, p), rep(0, k)),
                      control = list(rel.tol = 2e-14, x.tol = 1e-12, iter.max = 1200, eval.max = 1600))
    par <- optimum$par * scaled
    active <- c(rep(TRUE, p), par[-seq_len(p)] > 1e-9)
    par[!active] <- 0
    scale_active <- pmax(abs(par[active]), 1)
    assemble <- function(q) {
        result <- par
        result[active] <- q * scale_active
        result
    }
    active_fn <- function(q) fn(assemble(q))
    active_gr <- function(q) gr(assemble(q))[active] * scale_active
    polished <- optim(par[active] / scale_active, active_fn, active_gr, method = "BFGS",
                      control = list(maxit = 1000, reltol = 2e-15))
    q <- polished$par
    hessian <- function(q) optimHess(q, active_fn, active_gr, control = list(ndeps = rep(1e-5, sum(active))))
    for (i in seq_len(6L)) {
        step <- solve(hessian(q), active_gr(q))
        if (max(abs(step)) < 1e-10) break
        trial <- q - step
        if (any(assemble(trial)[-seq_len(p)] < 0) || active_fn(trial) > active_fn(q) + 2e-15) break
        q <- trial
    }
    par <- assemble(q)
    score <- gr(par)
    score[!active] <- pmin(score[!active], 0)
    if (max(abs(score)) > 2e-7) stop("R reference likelihood did not reach a stationary estimate")
    observed <- hessian(q)
    cov <- matrix(NA_real_, length(par), length(par))
    cov[active, active] <- solve(observed) * outer(scale_active, scale_active) / total
    se <- sqrt(diag(cov)[seq_len(p)])
    list(coefficients = par[seq_len(p)], spline_coefficients = par[-seq_len(p)], covariance = cov, se = se,
         ci = outer(par[seq_len(p)], c(1, 1)) + outer(se, qnorm(c(.025, .975))),
         log_likelihood = -evaluate(par)$value, knots = knots)
}

prediction <- function(fit, order) {
    time <- c(0.1, .75, 1.6, 2.5, 3)
    entry <- .62
    beta <- fit$coefficients
    g <- fit$spline_coefficients
    knots <- fit$knots
    odds <- drop(I(time, order, knots) %*% g) * exp(sum(c(.35, 1) * beta))
    entered_odds <- drop(I(entry, order, knots) %*% g) * exp(sum(c(.35, 1) * beta))
    hazard <- drop(M(time, order, knots) %*% g) * exp(sum(c(.35, 1) * beta)) / (1 + odds)
    survival <- ifelse(time > entry, (1 + entered_odds) / (1 + odds), 1)
    hazard[time <= entry] <- 0
    cbind(1 / survival - 1, survival, hazard, hazard * survival)
}

evaluate_case <- function(case) {
    data <- synthetic(case)
    knots <- unlist(case$knots)
    if (is.null(knots)) {
        right <- data$right[is.finite(data$right)]
        knots <- seq(0, max(data$left, right) + .01, length.out = case$n_knots)
    }
    out <- reference(data, case$order, knots)
    out$prediction <- prediction(out, case$order)
    out
}

upstream <- function(include_data) {
    data("generated_data", package = "regPOspline")
    g <- generated_data
    x <- g[, c("x_1", "x_2")]
    fit <- suppressMessages(regPOspline::po_fit(
        L = g[, "L"], R = g[, "R"], truncation = TRUE, C = g[, "C"],
        x = x, initial_reg = c(0, 0), order = 3, nknot = 9,
        initial_spline = rep(1, 10), conv_cri = 1e-18
    ))
    data <- list(left = g[, "L"], right = g[, "R"], entry = g[, "C"], x = x, w = rep(1, nrow(g)))
    result <- reference(data, 3, fit$knots)
    result$prediction <- prediction(result, 3)
    result$public <- list(coefficients = unname(fit$coefficient_est[[1L]]), se = unname(fit$coefficient_est[[2L]]),
                          spline_coefficients = fit$spline_coef, aic = fit$AIC, bic = fit$BIC)
    if (include_data) result$data <- unname(as.matrix(g[, c("L", "R", "C", "x_1", "x_2")]))
    result
}

basis_cases <- lapply(1:4, function(order) {
    knots <- c(0, .4, 1.6, 3.0)
    time <- c(0, .07, .4, 1.6, 1.75, 2.999, 3, 4)
    list(order = order, knots = knots, time = time, i = I(time, order, knots), m = M(time, order, knots))
})
results <- lapply(cases, evaluate_case)
names(results) <- vapply(cases, function(case) case$id, character(1))
out <- list(r_version = as.character(getRversion()), regPOspline = as.character(packageVersion("regPOspline")),
            basis = basis_cases, results = results, upstream = upstream("--data" %in% args))
cat(jsonlite::toJSON(out, auto_unbox = TRUE, digits = NA, pretty = TRUE, na = "null"), "\n", sep = "")
