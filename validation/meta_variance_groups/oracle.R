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

outcome <- factor(position)
G <- matrix(.16, 3, 3)
diag(G) <- c(.72, .55, .83)
set.seed(1317)
joint_covariance <- covariance + G[outcome, outcome] * block
joint_y <- .2 + drop(design %*% c(.4, -.25)) + drop(t(chol(joint_covariance)) %*% rnorm(length(y)))
joint_fit <- function(sigma2 = rep(NA_real_, 3L), keep = rep(TRUE, length(y)), constrained = TRUE) {
    strata <- if (constrained) list(sigma2 = c(1, 1, 2), tau2 = 1:3, rho = 1) else NULL
    metafor::rma.mv(joint_y, V, mods = design,
        random = list(~ outcome | study, ~ 1 | study, ~ 1 | centre, ~ 1 | batch), struct = "HCS",
        sigma2 = sigma2, tau2 = rep(NA_real_, 3L), vccon = strata, subset = keep,
        test = "t", dfs = "contain", level = 90, control = list(optimizer = "BFGS", reltol = 1e-13, maxit = 1800L,
            sigma2.init = c(.4, .4, .2), tau2.init = c(.7, .5, .8), rho.init = .22))
}

joint <- joint_fit()
stopifnot(min(eigen(joint$G, symmetric = TRUE, only.values = TRUE)$values) >= -1e-8)
estimate <- joint$sigma2[1L]
cutoff <- as.numeric(logLik(joint)) - qchisq(.9, 1L) / 2
joint_difference <- function(value) as.numeric(logLik(joint_fit(c(value, value, NA), constrained = FALSE))) - cutoff
joint_results <- values(joint)
joint_results$outcome_covariance <- unname(joint$G)
lower <- if (joint_difference(0) >= 0) 0 else uniroot(joint_difference, c(0, estimate), tol = 1e-9)$root
joint_results$interval <- I(c(lower,
    uniroot(joint_difference, c(estimate, 2), tol = 1e-9)$root))
joint_results$parameters <- attr(logLik(joint), "df")
joint_results$deletions <- lapply(unique(cluster), function(label) values(joint_fit(keep = cluster != label)))
cat(jsonlite::toJSON(list(R = as.character(getRversion()), metafor = as.character(packageVersion("metafor")),
    effects = I(y), results = results, joint_effects = I(joint_y), joint = joint_results),
    auto_unbox = TRUE, digits = NA, pretty = TRUE), "\n", sep = "")
