args <- commandArgs(trailingOnly = TRUE)
if (length(args) != 1L) stop("Usage: Rscript oracle.R cases.json")
cases <- jsonlite::read_json(args[[1]], simplifyVector = FALSE)

evaluate <- function(case) {
    block <- rep(seq_len(12L), each = 7L)
    index <- seq_along(block)
    x <- rep(c(0, .42, .95, 1.4, 1.85, 2.4, 3.3), 12L)
    z <- rep(c(0, .2, .35, -.15, .55, .1, -.35), 12L)
    if (isTRUE(case$colocation)) {
        x[index %% 7 == 2L] <- 0
        z[index %% 7 == 2L] <- 0
    }
    if (case$dimensions == 1L) z[] <- 0
    W <- outer(block, block, "==")
    D <- as.matrix(dist(cbind(x, z)))
    v <- .05 + ((index * 13L) %% 23L) / 500
    V <- .17 * outer(sqrt(v), sqrt(v)) * W
    diag(V) <- v
    d <- D / 1.25
    K <- switch(case$structure,
        SPEXP = exp(-d), SPGAU = exp(-d^2), SPLIN = pmax(1 - d, 0),
        SPRAT = 1 / (1 + d^2), SPSPH = pmax(1 - d, 0)^2 * (1 + d / 2)) * W
    site <- factor((block - 1L) %% 4L)
    C <- V + .8 * K
    if (isTRUE(case$extra)) C <- C + .47 * outer(site, site, "==")
    moderator <- ((11L * index) %% 17L) / 13
    set.seed(case$seed)
    y <- .31 + .45 * moderator + as.vector(t(chol(C)) %*% rnorm(length(index)))
    terms <- if (case$dimensions == 1L) ~ x | block else ~ x + z | block
    if (isTRUE(case$extra)) terms <- list(terms, ~ 1 | site)
    dfs <- if (is.null(case$dfs)) "residual" else case$dfs
    fit <- metafor::rma.mv(y, V, mods = moderator, random = terms, struct = case$structure,
        method = case$method, tau2 = if (is.null(case$tau2)) NA_real_ else case$tau2,
        rho = if (is.null(case$rho)) NA_real_ else case$rho, test = "t", dfs = dfs, level = 90,
        control = list(optimizer = "BFGS", reltol = 1e-13, tau2.init = .7, rho.init = 1.25))
    locations <- rbind(c(1L, 1L), c(1L, 2L), c(1L, 5L), c(1L, 7L), c(1L, 8L), c(12L, 14L))
    list(effects = I(y), tau2 = fit$tau2, rho = fit$rho, coefficients = I(unname(coef(fit))),
         covariance = unname(vcov(fit)), confint = cbind(fit$ci.lb, fit$ci.ub), dfs = I(unname(fit$ddf)),
         random_entries = I(as.matrix(fit$G)[locations]), marginal_entries = I(as.matrix(fit$M)[locations]),
         likelihood = as.numeric(logLik(fit)), qe = fit$QE, qm = fit$QM,
         extra = if (isTRUE(case$extra)) fit$sigma2 else NULL)
}

results <- lapply(cases, function(case) tryCatch(evaluate(case), error = function(err) {
    stop(case$id, ": ", conditionMessage(err))
}))
names(results) <- vapply(cases, function(case) case$id, character(1))
cat(jsonlite::toJSON(list(r_version = as.character(getRversion()),
    package_version = as.character(packageVersion("metafor")), results = results),
    auto_unbox = TRUE, digits = NA, pretty = TRUE, na = "null"), "\n", sep = "")
