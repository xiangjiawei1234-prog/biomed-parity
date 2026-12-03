args <- commandArgs(trailingOnly = TRUE)
if (length(args) != 1L) stop("Usage: Rscript oracle.R cases.json")
cases <- jsonlite::read_json(args[[1L]], simplifyVector = FALSE)

study <- rep(seq_len(24L), each = 6L)
position <- rep(0:5, 24L)
index <- seq_along(study)
endpoint <- factor(c(2L, 1L, 3L, 1L, 3L, 2L)[position + 1L], levels = 1:3)
centre <- (2L * study + position) %% 19L
dose <- sin(index * .7)
north <- .13 * sin(study * 1.27 + position * .5)
east <- (position - 2.5) / 2 + .06 * (study %% 3L) + .17 * cos(index * .41)
design <- cbind((study %% 5L) / 4, dose)
z <- cbind(1, dose)
block <- outer(study, study, "==")
centre_block <- outer(centre, centre, "==")
v <- .08 + ((index * 9L) %% 17L) / 350
V <- .13 * outer(sqrt(v), sqrt(v)) * block
diag(V) <- v
G <- matrix(c(.9, .4, -.25, .4, .72, .2, -.25, .2, .62), 3L)
H <- matrix(c(.58, .21, .21, .37), 2L)
distances <- cbind(east, north)
generating <- list(
    UN = G[endpoint, endpoint] * block,
    GEN = (z %*% H %*% t(z)) * block,
    SPGAU = .75 * exp(-(as.matrix(dist(distances)) / .8)^2) * block,
    SPEXP = .6 * exp(-as.matrix(dist(distances, method = "manhattan")) / 1.05) * centre_block
)
formulas <- list(UN = ~ endpoint | study, GEN = ~ dose | study, SPGAU = ~ east + north | study,
    SPEXP = ~ east + north | centre)

evaluate <- function(case) {
    pair <- unlist(case$pair)
    set.seed(case$seed)
    covariance <- V + generating[[pair[1L]]] + generating[[pair[2L]]]
    y <- .38 + drop(design %*% c(.44, -.21)) + as.vector(t(chol(covariance)) %*% rnorm(length(study)))
    options <- list(yi = y, V = V, mods = design, random = unname(formulas[pair]), struct = pair,
        method = case$method, test = "t", dfs = "contain", level = 90,
        dist = list("euclidean", "manhattan"), control = list(optimizer = "BFGS", reltol = 1e-13, maxit = 1800L))
    if (!is.null(case$tau2)) options$gamma2 <- case$tau2
    if (!is.null(case$rho)) options$phi <- case$rho
    fit <- do.call(metafor::rma.mv, options)
    influence <- interval <- NULL
    if (isTRUE(case$influence)) {
        cluster <- study %% 4L
        labels <- unique(cluster)
        deleted <- lapply(labels, function(label) {
            reduced <- do.call(metafor::rma.mv, c(options, list(subset = cluster != label)))
            list(first = unname(reduced$G), tau2 = reduced$gamma2[[1L]], rho = reduced$phi[[1L]],
                coefficients = I(unname(coef(reduced))))
        })
        residuals <- stats::rstudent(fit, cluster = cluster)
        order <- match(labels, residuals$cluster$slab)
        influence <- list(labels = I(labels), deleted = deleted,
            cook = I(unname(stats::cooks.distance(fit, cluster = cluster)[order])),
            dfbetas = unname(as.matrix(stats::dfbetas(fit, cluster = cluster))[order, , drop = FALSE]),
            studentized = I(unname(residuals$obs$z)))
    }
    if (!is.null(case$profile)) {
        selector <- setNames(list(1), if (case$profile == "range") "phi" else "gamma2")
        bounds <- do.call(stats::confint, c(list(fit, level = 90, control = list(tol = 1e-7)), selector))
        interval <- I(unname(bounds$random[1L, ]))
    }
    first_covariance <- if (pair[1L] %in% c("UN", "GEN")) unname(fit$G) else NULL
    list(effects = I(y), first = first_covariance, first_variance = I(fit$tau2), first_range = I(fit$rho),
        second_variance = fit$gamma2[[1L]], second_range = fit$phi[[1L]],
        coefficients = I(unname(coef(fit))), coefficient_covariance = unname(vcov(fit)),
        log_likelihood = as.numeric(logLik(fit)), df = I(unname(fit$ddf)), influence = influence, interval = interval)
}

results <- setNames(lapply(cases, evaluate), vapply(cases, function(case) case$id, ""))
cat(jsonlite::toJSON(list(R = as.character(getRversion()), metafor = as.character(packageVersion("metafor")),
    results = results), auto_unbox = TRUE, digits = NA, pretty = TRUE, na = "null", null = "null"), "\n", sep = "")
