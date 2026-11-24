args <- commandArgs(trailingOnly = TRUE)
stopifnot(length(args) == 1L)
specs <- jsonlite::fromJSON(args[1L], simplifyVector = FALSE)
suppressPackageStartupMessages(library(rms))

`%||%` <- function(x, replacement) if (is.null(x)) replacement else x

oracle <- function(spec) {
    set.seed(spec$seed)
    n <- 108
    i <- seq_len(n)
    d <- data.frame(x = seq(-1.8, 2.2, length.out = n), z = sin(i * .84) + cos(i * .25) / 2)
    basis <- function(x) {
        v <- cbind(x, square = x^2, cube = x^3)
        attr(v, "nonlinear") <- 2:3
        v
    }
    signal <- unlist(spec$signal, use.names = FALSE)
    d$off <- if (isTRUE(spec$offset)) sin(i / 7) * .6 else 0
    d$w <- if (isTRUE(spec$weights)) ifelse(i %% 13L == 0L, 0, .4 + i %% 7L / 3) else 1
    d$y <- rbinom(n, 1, plogis(-.18 + cbind(basis(d$x), d$z) %*% signal + d$off))
    rhs <- if (isTRUE(spec$offset)) y ~ gTrans(x, basis) + z + offset(off) else y ~ gTrans(x, basis) + z
    fit <- suppressWarnings(lrm(rhs, data = d, x = TRUE, y = TRUE, weights = d$w,
                               normwt = isTRUE(spec$normwt), gradtol = 1e-10, eps = 1e-11))
    x <- unname(fit$x)
    y <- unname(fit$y)
    if (is.factor(y)) y <- as.integer(y) - 1L
    p <- ncol(x)
    term <- c("simple", "nonlinear", "nonlinear", "simple")
    base <- diag(apply(x, 2, var), p, p)
    start <- unlist(spec$penalty)
    named <- !is.null(names(start))
    ordered <- named && (spec$complex_more %||% TRUE)
    limits <- if (is.null(names(spec$bounds))) {
        matrix(unlist(spec$bounds), nrow = length(start), ncol = 2L, byrow = TRUE)
    } else do.call(rbind, lapply(spec$bounds[names(start)], unlist))
    criterion <- spec$criterion %||% "aicc"
    which <- if (criterion == "aicc") "aic.c" else criterion
    failure <- lapply(list(method = list(method = "optimize"), target = list(target.df = 1.5)), function(extra) {
        tryCatch({
            do.call(pentrace, c(list(fit, penalty = 1), extra))
            NA_character_
        }, error = conditionMessage)
    })

    # Calculate the criterion from a direct fit, independent of pentrace and
    # the reference search. The unpenalized Hessian is evaluated at the penalized fit.
    w <- d$w
    if (isTRUE(spec$normwt)) w <- w * n / sum(w)
    null <- suppressWarnings(glm.fit(matrix(1, n, 1), y, weights = w,
                                   offset = d$off, family = binomial(), control = glm.control(epsilon = 1e-13)))
    direct <- function(strength) {
        factor <- if (named) unname(strength[match(term, names(start))]) else rep(strength, p)
        pm <- base * sqrt(outer(factor, factor))
        f <- lrm.fit(x, y, weights = w, offset = d$off, penalty.matrix = pm,
                     gradtol = 1e-10, eps = 1e-11)
        beta <- unname(coef(f))
        xp <- cbind(1, x)
        eta <- drop(xp %*% beta) + d$off
        info <- crossprod(xp, xp * (w * plogis(eta) * plogis(-eta)))
        v <- solve(info + rbind(0, cbind(0, pm)))
        df <- sum(diag(info %*% v)[-1L])
        deviance <- -2 * sum(w * dbinom(y, 1, plogis(eta), log = TRUE))
        lr <- null$deviance - deviance
        score <- switch(criterion, aic = lr - 2 * df, bic = lr - log(n) * df,
                        aicc = lr - 2 * df * (1 + (df + 1) / (n - df - 1)))
        list(score = score, df = df, lr = lr, coefficients = beta,
             covariance = unname(v), adjusted_covariance = unname(v %*% info %*% v))
    }

    target <- spec$target_df
    if (length(start) == 1L || !is.null(target)) {
        direction <- if (length(start) == 1L) 1 else start / max(start)
        from <- max(limits[, 1] / direction)
        to <- min(limits[, 2] / direction)
        curve <- function(z) direct(expm1(z) * direction)
        z <- log1p(c(from, to))
        if (is.null(target)) {
            internal <- optimize(function(t) curve(t)$score, z, maximum = TRUE, tol = 1e-11)$maximum
            candidates <- c(z, internal)
            values <- vapply(candidates, function(t) curve(t)$score, 0)
            best <- expm1(candidates[which.max(values)]) * direction
        } else {
            root <- uniroot(function(t) curve(t)$df - target, z, tol = 1e-12)$root
            best <- expm1(root) * direction
        }
    } else {
        objective <- function(z) -direct(expm1(z))$score
        lo <- log1p(limits[, 1])
        hi <- log1p(limits[, 2])
        candidates <- rbind(lo, hi, log1p(start))
        if (ordered) {
            # For two strengths with common bounds, check the ordered edge
            # and the two feasible box edges in addition to the interior.
            stopifnot(length(start) == 2L, lo[1] == lo[2], hi[1] == hi[2])
            ui <- rbind(diag(2), -diag(2), c(-1, 1))
            ci <- c(lo, -hi, 0)
            interior <- constrOptim(log1p(start), objective, grad = NULL, ui = ui, ci = ci,
                                    control = list(reltol = 1e-13))$par
            edge <- function(f) optimize(function(t) objective(f(t)), c(lo[1], hi[1]), tol = 1e-10)$minimum
            paths <- list(function(t) c(t, t), function(t) c(lo[1], t), function(t) c(t, hi[2]))
            candidates <- rbind(candidates, interior,
                                do.call(rbind, lapply(paths, function(f) f(edge(f)))))
        } else {
            candidates <- rbind(candidates,
                               optim(log1p(start), objective, method = "L-BFGS-B", lower = lo, upper = hi,
                                     control = list(factr = 1, pgtol = 1e-10))$par)
        }
        best <- expm1(candidates[which.min(apply(candidates, 1L, objective)), ])
    }

    strength <- if (named) as.list(setNames(best, names(start))) else best
    grid <- do.call(pentrace, list(fit, penalty = strength, penalty.matrix = base, which = which,
                    noaddzero = TRUE, weights = w, offset = d$off, keep.coef = TRUE,
                    gradtol = 1e-10, eps = 1e-11, maxit = 60))
    intercept_null <- suppressWarnings(glm.fit(matrix(1, n, 1), y, weights = w, family = binomial()))$deviance
    expected <- direct(best)
    stopifnot(max(abs(grid$df - expected$df)) < 1e-8,
              max(abs(grid$objective + null$deviance - intercept_null - expected$score)) < 1e-8,
              max(abs(unname(grid$var.adj) - expected$adjusted_covariance)) < 1e-8)
    list(id = spec$id, x = x, y = y, term_types = term, weights = d$w, offset = d$off,
         base = base, strength = strength, expected = expected, failure = failure)
}
results <- list(versions = list(R = as.character(getRversion()), rms = as.character(packageVersion("rms"))),
                cases = lapply(specs, oracle))
cat(jsonlite::toJSON(results, auto_unbox = TRUE, digits = NA, pretty = TRUE), "\n", sep = "")
