study <- rep(seq_len(24L), each = 4L)
position <- rep(0:3, 24L)
index <- seq_along(study)
n <- length(study)
subgroup <- 2L * study + (position %/% 2L)
design <- cbind(sin(index * .63), (study %% 7L) / 6)
V <- Matrix::Diagonal(x = .1 + ((index * 11L) %% 17L) / 110)
study_kernel <- outer(study, study, "==")
subplot_kernel <- outer(subgroup, subgroup, "==")
band <- Matrix::bandSparse(n, k = 1L, diagonals = list(rep(.018, n - 1)), symmetric = TRUE)
permutation <- order((index * 17L) %% n)

evaluate <- function(cross, seed) {
    sampling <- if (cross) V + band else V + Matrix::Matrix(.021 * subplot_kernel, sparse = TRUE)
    generating <- as.matrix(sampling) + .63 * study_kernel + .26 * subplot_kernel
    set.seed(seed)
    y <- .2 + drop(design %*% c(.37, -.24)) + drop(t(chol(generating)) %*% rnorm(n))
    x <- design[permutation, ]
    study_labels <- study[permutation]
    subplot_labels <- subgroup[permutation]
    model <- metafor::rma.mv(y[permutation], sampling[permutation, permutation], mods = x,
        random = list(~ 1 | study_labels, ~ 1 | subplot_labels), method = if (cross) "ML" else "REML",
        test = "t", dfs = "contain", level = 90, sparse = TRUE,
        control = list(optimizer = "BFGS", reltol = 1e-13, maxit = 1800L))
    interval <- stats::confint(model, sigma2 = 1, level = 90, control = list(tol = 1e-7))
    list(effects = I(y[permutation]), coefficients = I(unname(coef(model))), covariance = unname(vcov(model)),
        variance = I(model$sigma2), likelihood = as.numeric(logLik(model)), interval = I(unname(interval$random[1L, ])),
        df = I(model$ddf), qe = model$QE)
}

results <- list(block = evaluate(FALSE, 1407), banded = evaluate(TRUE, 1409))
cat(jsonlite::toJSON(list(R = as.character(getRversion()), metafor = as.character(packageVersion("metafor")),
    Matrix = as.character(packageVersion("Matrix")), results = results), auto_unbox = TRUE, digits = NA, pretty = TRUE),
    "\n", sep = "")
