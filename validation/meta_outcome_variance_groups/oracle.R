study <- rep(seq_len(30L), each = 3L)
outcome <- factor(rep(seq_len(3L), 30L))
index <- seq_along(study)
centre <- (study + as.integer(outcome)) %% 17L
design <- cbind(sin(index * .41), (study %% 7L) / 6)
block <- outer(study, study, "==")
centre_block <- outer(centre, centre, "==")
G <- matrix(c(.65, .28, .19, .28, .65, .23, .19, .23, .43), 3L)
V <- diag(.08 + ((index * 9L) %% 13L) / 170)
set.seed(1123)
y <- .2 + drop(design %*% c(.4, -.25)) + drop(t(chol(V + G[outcome, outcome] * block + .33 * centre_block)) %*% rnorm(length(study)))

fit <- function(structure, tau2 = rep(NA_real_, 3L), keep = rep(TRUE, length(y)), constrained = TRUE,
                rho = if (structure == "UN") rep(NA_real_, 3L) else NA_real_, tie_correlations = FALSE) {
    rho_groups <- if (tie_correlations) c(1, 1, 2) else if (structure == "UN") 1:3 else 1
    groups <- if (constrained) list(sigma2 = 1, tau2 = c(1, 1, 2), rho = rho_groups) else NULL
    rho_init <- if (structure == "UN") c(.28, .21, .26) else .24
    metafor::rma.mv(y, V, mods = design, random = list(~ outcome | study, ~ 1 | centre), struct = structure,
        tau2 = tau2, rho = rho, vccon = groups, subset = keep, level = 90,
        control = list(optimizer = "BFGS", reltol = 1e-13, maxit = 1800L, tau2.init = c(.55, .55, .43), rho.init = rho_init))
}

values <- function(model) list(
    G = unname(model$G), coefficients = I(unname(coef(model))), variance = I(model$sigma2), covariance = unname(vcov(model)),
    likelihood = as.numeric(logLik(model)), parameters = attr(logLik(model), "df")
)

diagonal <- fit("DIAG")
full <- fit("UN")
cutoff <- as.numeric(logLik(full)) - qchisq(.9, 1L) / 2
estimate <- full$tau2[1L]
difference <- function(value) as.numeric(logLik(fit("UN", c(value, value, NA), constrained = FALSE))) - cutoff
lower <- if (difference(0) >= 0) 0 else uniroot(difference, c(0, estimate), tol = 1e-9)$root
upper <- uniroot(difference, c(estimate, 2), tol = 1e-9)$root
full_results <- values(full)
full_results$interval <- I(c(lower, upper))

diag_results <- values(diagonal)
diag_results$deletions <- lapply(seq_len(3L), function(i) {
    keep <- outcome != i
    y_small <- y[keep]
    study_small <- study[keep]
    centre_small <- centre[keep]
    outcome_small <- droplevels(outcome[keep])
    structure <- if (i == 3L) "ID" else "DIAG"
    reduced <- metafor::rma.mv(y_small, V[keep, keep], mods = design[keep, ],
        random = list(~ outcome_small | study_small, ~ 1 | centre_small), struct = structure,
        control = list(optimizer = "BFGS", reltol = 1e-13, maxit = 1800L))
    restored <- rep(0, 3L)
    restored[-i] <- diag(reduced$G)
    if (i <= 2L) restored[i] <- restored[3L - i]
    list(variances = I(restored), coefficients = I(unname(coef(reduced))))
})
tied <- fit("UN", tie_correlations = TRUE)
tied_results <- values(tied)
cutoff <- as.numeric(logLik(tied)) - qchisq(.9, 1L) / 2
estimate <- tied$rho[1L]
difference <- function(value) {
    as.numeric(logLik(fit("UN", rho = c(value, value, NA), tie_correlations = TRUE))) - cutoff
}
tied_results$interval <- I(c(uniroot(difference, c(-.6, estimate), tol = 1e-9)$root,
    uniroot(difference, c(estimate, .86), tol = 1e-9)$root))
clusters <- study %% 4L
tied_results$deletions <- lapply(unique(clusters), function(i) values(fit("UN", keep = clusters != i, tie_correlations = TRUE)))
results <- list(diagonal = diag_results, unstructured = full_results, anchored = values(fit("UN", c(NA, .57, NA))),
    tied_correlations = tied_results, anchored_correlations = values(fit("UN", rho = c(.27, NA, NA), tie_correlations = TRUE)))
cat(jsonlite::toJSON(list(R = as.character(getRversion()), metafor = as.character(packageVersion("metafor")),
    effects = I(y), results = results), auto_unbox = TRUE, digits = NA, pretty = TRUE), "\n", sep = "")
