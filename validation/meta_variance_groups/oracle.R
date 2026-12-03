study <- rep(seq_len(30L), each = 3L)
position <- rep(seq_len(3L), 30L)
index <- seq_along(study)
centre <- (study + position) %% 17L
batch <- (3L * study + 2L * position) %% 13L
design <- cbind(sin(index * .41), (study %% 7L) / 6)
V <- diag(.08 + ((index * 9L) %% 13L) / 170)
block <- outer(study, study, "==")
by_centre <- outer(centre, centre, "==")
by_batch <- outer(batch, batch, "==")
set.seed(1123)
covariance <- V + .43 * block + .43 * by_centre + .19 * by_batch
y <- .2 + drop(design %*% c(.4, -.25)) + drop(t(chol(covariance)) %*% rnorm(length(study)))

fit <- function(sigma2 = rep(NA_real_, 3L), method = "REML", keep = rep(TRUE, length(y)), constrained = TRUE) {
    strata <- if (constrained) list(sigma2 = c("paired", "paired", "batch")) else NULL
    metafor::rma.mv(y, V, mods = design, random = list(~ 1 | study, ~ 1 | centre, ~ 1 | batch),
        sigma2 = sigma2, vccon = strata, subset = keep, method = method, test = "t", dfs = "contain", level = 90,
        control = list(optimizer = "BFGS", reltol = 1e-13, maxit = 1800L))
}

values <- function(model) {
    list(variance = I(model$sigma2), coefficients = I(unname(coef(model))), covariance = unname(vcov(model)),
        likelihood = as.numeric(logLik(model)), df = I(unname(model$ddf)))
}

free <- fit()
optimum <- free$sigma2[1L]
cutoff <- as.numeric(logLik(free)) - qchisq(.9, 1L) / 2
difference <- function(value) as.numeric(logLik(fit(c(value, value, NA), constrained = FALSE))) - cutoff
endpoints <- c(uniroot(difference, c(0, optimum), tol = 1e-9)$root,
    uniroot(difference, c(optimum, 2), tol = 1e-9)$root)
cluster <- study %% 4L
results <- list(
    free = values(free),
    anchored = values(fit(c(NA_real_, .36, NA_real_), "ML")),
    averaged = values(fit(c(.27, .45, NA_real_)))
)
results$free$interval <- I(endpoints)
results$free$parameters <- attr(logLik(free), "df")
results$free$deletions <- lapply(unique(cluster), function(label) values(fit(keep = cluster != label)))
cat(jsonlite::toJSON(list(R = as.character(getRversion()), metafor = as.character(packageVersion("metafor")),
    effects = I(y), results = results), auto_unbox = TRUE, digits = NA, pretty = TRUE), "\n", sep = "")
