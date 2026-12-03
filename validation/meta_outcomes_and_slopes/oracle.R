args <- commandArgs(trailingOnly = TRUE)
if (length(args) != 1L) stop("Usage: Rscript oracle.R cases.json")
cases <- jsonlite::read_json(args[[1L]], simplifyVector = FALSE)

study <- rep(seq_len(24L), each = 6L)
position <- rep(0:5, 24L)
index <- seq_along(study)
endpoint <- factor(c(2L, 1L, 3L, 1L, 3L, 2L)[position + 1L], levels = 1:3)
centre <- (2L * study + position) %% 19L
dose <- sin(index * .7)
design <- cbind((study %% 5L) / 4, dose)
z <- cbind(1, dose)
block <- outer(study, study, "==")
v <- .08 + ((index * 9L) %% 17L) / 350
V <- .13 * outer(sqrt(v), sqrt(v)) * block
diag(V) <- v
G <- matrix(c(.9, .4, -.25, .4, .72, .2, -.25, .2, .62), 3L)

evaluate <- function(case) {
    H <- if (case$slopes == "GEN") matrix(c(.58, .21, .21, .37), 2L) else diag(c(.4, .7))
    covariance <- V + G[endpoint, endpoint] * block + (z %*% H %*% t(z)) * outer(centre, centre, "==")
    set.seed(case$seed)
    y <- .38 + drop(design %*% c(.44, -.21)) + as.vector(t(chol(covariance)) %*% rnorm(length(study)))
    options <- list(yi = y, V = V, mods = design, random = list(~ endpoint | study, ~ dose | centre),
        struct = c(case$outcomes, case$slopes), method = case$method, test = "t", dfs = "contain", level = 90,
        control = list(optimizer = "BFGS", reltol = 1e-13, maxit = 1800L))
    if (isTRUE(case$partial)) {
        options$tau2 <- c(NA_real_, .72, NA_real_)
        options$phi <- -.2
    }
    if (isTRUE(case$known)) {
        options$gamma2 <- c(.58, .37)
        options$phi <- .21 / sqrt(.58 * .37)
    }
    fit <- do.call(metafor::rma.mv, options)
    intervals <- NULL
    if (isTRUE(case$profile)) {
        interval <- stats::confint(fit, gamma2 = 2, level = 90, control = list(tol = 1e-7))
        intervals <- I(unname(interval$random[1L, ]))
    }
    influence <- NULL
    if (isTRUE(case$influence)) {
        cluster <- study %% 4L
        labels <- unique(cluster)
        residuals <- stats::rstudent(fit, cluster = cluster)
        order <- match(labels, residuals$cluster$slab)
        deleted <- lapply(labels, function(label) {
            reduced <- do.call(metafor::rma.mv, c(options, list(subset = cluster != label)))
            list(first = unname(reduced$G), second = unname(reduced$H), coefficients = I(unname(coef(reduced))))
        })
        influence <- list(
            labels = I(labels), deleted = deleted,
            cook = I(unname(stats::cooks.distance(fit, cluster = cluster)[order])),
            dfbetas = unname(as.matrix(stats::dfbetas(fit, cluster = cluster))[order, , drop = FALSE]),
            studentized = I(unname(residuals$obs$z))
        )
    }
    list(effects = I(y), first = unname(fit$G), second = unname(fit$H), coefficients = I(unname(coef(fit))),
        covariance = unname(vcov(fit)), likelihood = as.numeric(logLik(fit)), df = I(unname(fit$ddf)),
        interval = intervals, influence = influence)
}

out <- lapply(cases, evaluate)
names(out) <- vapply(cases, function(case) case$id, "")
cat(jsonlite::toJSON(list(R = as.character(getRversion()), metafor = as.character(packageVersion("metafor")),
    results = out), auto_unbox = TRUE, digits = NA, pretty = TRUE, na = "null", null = "null"), "\n", sep = "")
