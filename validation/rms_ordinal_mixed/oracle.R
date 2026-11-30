args <- commandArgs(trailingOnly = TRUE)
cases <- jsonlite::read_json(args[[1L]])
suppressPackageStartupMessages(library(rms))
RNGkind("Mersenne-Twister", "Inversion", "Rejection")

links <- list(logistic = plogis, probit = pnorm, loglog = function(x) exp(-exp(-x)),
              cloglog = function(x) -expm1(-exp(x)), cauchit = pcauchy)
inverse <- list(logistic = qlogis, probit = qnorm, loglog = function(p) -log(-log(p)),
                cloglog = function(p) log(-log1p(-p)), cauchit = qcauchy)
rule <- statmod::gauss.quad.prob(181L, dist = "normal")

fixture <- function(case) {
    set.seed(case$seed)
    cluster <- rep(seq_len(case$clusters), each = case$per_cluster)
    n <- length(cluster)
    X <- rnorm(n)
    latent <- rnorm(case$clusters)
    offset <- .14 * sin(seq_len(n))
    mix <- if (is.null(case$scale2)) NULL else rep(c(0, .2, .7, 1), length.out = n)
    loading <- if (is.null(mix)) case$scale else case$scale * (1 - mix) + case$scale2 * mix
    eta <- .45 * X + offset + loading * latent[cluster]
    y <- rowSums(links[[case$family]](outer(eta, c(1, .07, -1.1), "+")) > runif(n))
    w <- if (isTRUE(case$weighted)) .7 + (seq_len(n) %% 9L) / 12 else rep(1, n)
    a <- b <- y
    if (identical(case$censored, "closed")) {
        rows <- seq_len(n) %% 7L == 0
        a[rows] <- pmax(0, y[rows] - 1L)
        b[rows] <- pmin(3, y[rows] + 1L)
    }
    if (identical(case$censored, "one_sided")) {
        left <- which(y <= 2 & seq_len(n) %% 8L == 1L)
        a[left] <- -Inf
        b[left] <- y[left] + 1L
        right <- which(y >= 1 & seq_len(n) %% 8L == 4L)
        a[right] <- y[right] - 1L
        b[right] <- Inf
    }
    list(a = a, b = b, y = y, x = X, offset = offset, cluster = cluster, weight = w, mixture = mix,
         coded_lo = ifelse(is.infinite(a), 0L, a + is.infinite(b)),
         coded_hi = ifelse(is.infinite(b), 3L, b - is.infinite(a)))
}

reference <- function(case) {
    d <- fixture(case)
    family <- case$family
    link <- links[[family]]
    penalty <- if (is.null(case$penalty)) 0 else case$penalty
    mixed <- !is.null(d$mixture)
    initial_alpha <- inverse[[family]](vapply(1:3, function(j) mean(d$y >= j), numeric(1)))
    unpack <- function(theta) c(theta[1], theta[1] - cumsum(exp(theta[2:3])), theta[4], exp(theta[5]), theta[-(1:5)])
    likelihood_rows <- function(theta, z) {
        par <- unpack(theta)
        loading <- if (mixed) par[5] * (1 - d$mixture) + par[6] * d$mixture else rep(par[5], length(d$x))
        eta <- outer(loading, z) + d$offset + d$x * par[4]
        lower <- ifelse(d$coded_lo == 0, Inf, par[pmax(1L, d$coded_lo)])
        upper <- ifelse(d$coded_hi == 3, -Inf, par[pmin(3L, d$coded_hi + 1L)])
        log(pmax(link(eta + lower) - link(eta + upper), 1e-300))
    }
    objective <- function(theta) {
        terms <- rowsum(d$weight * likelihood_rows(theta, rule$nodes), d$cluster)
        maxima <- apply(terms, 1L, max)
        totals <- rowSums(exp(terms - maxima) * rep(rule$weights, each = nrow(terms)))
        -sum(maxima + log(totals)) + .5 * penalty * theta[4]^2
    }
    initials <- c(initial_alpha[1], log(-diff(initial_alpha)), 0, log(1))
    starts <- if (mixed) list(c(initials, -.65), c(initials, .65)) else list(initials)
    fits <- lapply(starts, function(start) {
        optim(start, objective, method = "BFGS", control = list(reltol = 2e-14, maxit = 600L,
              ndeps = rep(2e-5, length(start))))
    })
    fit <- fits[[which.min(vapply(fits, "[[", 0., "value"))]]
    stopifnot(fit$convergence == 0)
    par <- unpack(fit$par)
    jacobian <- diag(length(par))
    jacobian[1:3, 1] <- 1
    jacobian[1:3, 2:3] <- rbind(c(0, 0), c(-exp(fit$par[2]), 0), -exp(fit$par[2:3]))
    jacobian[5, 5] <- par[5]
    information <- optimHess(fit$par, objective, control = list(ndeps = rep(2e-4, length(par))))
    covariance <- jacobian %*% solve(information) %*% t(jacobian)
    modes <- vapply(seq_len(case$clusters), function(j) {
        selected <- which(d$cluster == j)
        fn <- function(z) sum(d$weight[selected] * likelihood_rows(fit$par, z)[selected, 1]) - z^2 / 2
        optimize(fn, c(-7, 7), tol = 1e-11, maximum = TRUE)$maximum
    }, numeric(1))
    direct <- NULL
    if (isTRUE(case$rms)) {
        y <- if (is.null(case$censored)) d$y else Ocens(d$a, d$b)
        orders <- if (case$id == "small_clusters") c(31L, 45L, 63L) else c(11L, 15L, 21L, 31L, 45L, 63L)
        rms_fit <- suppressWarnings(orm.fit(matrix(d$x, ncol = 1, dimnames = list(NULL, "marker")), y,
            cluster = d$cluster, family = family, offset = d$offset, weights = d$weight, compstats = FALSE,
            initial = c(initial_alpha, 0), maxit.outer = 210L, nAGQ = orders[1L], nAGQ.grid = orders,
            eps = 1e-8, gradtol = 5e-5, mre = d$mixture))
        stopifnot(!isTRUE(rms_fit$fail))
        direct <- list(parameters = unname(c(coef(rms_fit), rms_fit$sigma, rms_fit$sigma1, rms_fit$sigma2)),
                       log_likelihood = -tail(rms_fit$deviance, 1L) / 2, quadrature_order = rms_fit$nAGQ)
    }
    profile <- c(-.37, .05, .58)
    off <- c(.15, 0, -.02)
    mix_test <- if (mixed) c(.15, .62, .9) else NULL
    loading <- if (mixed) par[5] * (1 - mix_test) + par[6] * mix_test else rep(par[5], length(profile))
    probability <- function(z, profile, loading, off) {
        cumulative <- cbind(1, link(outer(par[4] * profile + off + loading * z, par[1:3], "+")), 0)
        cumulative[, 1:4, drop = FALSE] - cumulative[, 2:5, drop = FALSE]
    }
    marginal <- Reduce("+", Map(function(z, w) w * probability(z, profile, loading, off), rule$nodes, rule$weights))
    given <- probability(c(-.12, .3, .95), profile, loading, off)
    list(input = list(y = d$a, upper = if (is.null(case$censored)) NULL else d$b, x = unname(matrix(d$x, ncol = 1)),
                      cluster = d$cluster, offset = d$offset, weights = d$weight, mixture = d$mixture,
                      family = family, penalty = 1, penalty_matrix = matrix(penalty, 1L)),
         fit = list(parameters = par, log_likelihood = -fit$value + .5 * penalty * par[4]^2,
                    penalized_log_likelihood = -fit$value, covariance = covariance, latent_modes = modes),
         rms = direct, profile = list(x = unname(matrix(profile, ncol = 1)), offset = off, mixture = mix_test),
         marginal = unname(marginal), conditional = unname(given))
}

out <- setNames(lapply(cases, reference), vapply(cases, "[[", "", "id"))
cat(jsonlite::toJSON(list(R = as.character(getRversion()), rms = as.character(packageVersion("rms")), results = out),
    auto_unbox = TRUE, digits = NA, null = "null", na = "string", pretty = TRUE), "\n", sep = "")
