suppressPackageStartupMessages(library(rms))

evaluate <- function(mixed) {
    set.seed(if (mixed) 662 else 606)
    ncluster <- if (mixed) 35L else 24L
    site <- rep(seq_len(ncluster), each = if (mixed) 11L else 8L)
    n <- length(site)
    marker <- rnorm(n)
    random <- rnorm(ncluster)
    offset <- .14 * sin(seq_len(n))
    mix <- rep(c(0, .2, .7, 1), length.out = n)
    loading <- if (mixed) 1.25 * (1 - mix) - .9 * mix else rep(.75, n)
    eta <- .45 * marker + offset + loading * random[site]
    y <- rowSums(plogis(outer(eta, c(1, .07, -1.1), "+")) > runif(n))
    d <- data.frame(y = y, marker = marker, exposure = offset, site = site)
    if (mixed) d$mix <- mix
    d$marker[3L] <- NA
    d$exposure[7L] <- NA
    d$y[8L] <- NA
    d$site[19L] <- NA
    if (mixed) d$mix[23L] <- NA
    formula <- if (mixed) y ~ marker + cluster(site) + mix_re(mix) + offset(exposure) else
        y ~ marker + cluster(site) + offset(exposure)
    fit <- suppressWarnings(orm(formula, data = d, x = TRUE, y = TRUE, nAGQ = 11,
                               nAGQ.grid = c(11, 15, 21, 31, 45, 63), maxit.outer = 210,
                               eps = 1e-8, gradtol = 5e-5))
    stopifnot(!isTRUE(fit$fail))
    cuts <- head(coef(fit), 3L)
    slope <- unname(tail(coef(fit), 1L))
    reference_cut <- cuts[attr(fit$linear.predictors, "intercepts")]
    stopifnot(max(abs(fit$linear.predictors - (drop(fit$x) * slope + reference_cut))) < 1e-12)
    profile <- data.frame(marker = c(-.37, .05, NA, .58), exposure = c(.15, 0, .2, -.02))
    if (mixed) profile$mix <- c(.15, .62, .7, .9)
    scale <- if (mixed) fit$sigma1 * (1 - profile$mix) + fit$sigma2 * profile$mix else rep(fit$sigma, 4)
    probabilities <- function(z) {
        p <- cbind(1, plogis(outer(slope * profile$marker + profile$exposure + scale * z, cuts, "+")), 0)
        p[, 1:4] - p[, 2:5]
    }
    rule <- statmod::gauss.quad.prob(181, dist = "normal")
    marginal <- Reduce("+", Map(function(z, w) w * probabilities(z), rule$nodes, rule$weights))
    latent <- c(-.12, .3, .5, .95)
    list(id = if (mixed) "signed_mixture" else "random_intercept", formula = paste(deparse(formula), collapse = " "),
         data = as.list(d), used = I(as.integer(rownames(fit$x)) - 1L), coeff = I(unname(coef(fit))),
         gof = unname(residuals(fit, type = "gof")), scales = I(if (mixed) c(fit$sigma1, fit$sigma2) else fit$sigma),
         log_likelihood = as.numeric(-tail(fit$deviance, 1L) / 2), new_data = as.list(profile), latent = latent,
         marginal = unname(marginal), conditional = unname(probabilities(latent)))
}

cat(jsonlite::toJSON(list(cases = list(evaluate(FALSE), evaluate(TRUE))), digits = 16, auto_unbox = TRUE,
                     pretty = TRUE, na = "null"), "\n", sep = "")
