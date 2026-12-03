study <- rep(seq_len(30L), each = 6L)
position <- rep(0:5, 30L)
index <- seq_along(study)
dose <- 2.3 * sin(index * .61)
temperature <- .54 * cos(index * .81 + position * .36)
design <- cbind(dose, temperature, sin(study * .23))
block <- outer(study, study, "==")
v <- .12 + ((index * 9L) %% 17L) / 140
V <- .014 * block + diag(v)
G <- matrix(c(.57, .08, .08, .08, .31, -.051, .08, -.051, .31), 3L)
Z <- cbind(1, dose, temperature)
set.seed(1559)
y <- .2 + drop(design %*% c(.4, -.25, .3)) + drop(t(chol(V + (Z %*% G %*% t(Z)) * block)) %*% rnorm(length(study)))

fit <- function(structure, tau2 = rep(NA_real_, 3L), rho = if (structure == "GEN") rep(NA_real_, 3L) else NA_real_,
                keep = rep(TRUE, length(study))) {
    rho_groups <- if (structure == "GEN") c(1, 1, 2) else 1
    rho_init <- if (structure == "GEN") c(.18, .18, -.13) else 0
    metafor::rma.mv(y, V, mods = design, random = ~ dose + temperature | study, struct = structure,
        tau2 = tau2, rho = rho, vccon = list(tau2 = c(1, 2, 2), rho = rho_groups), subset = keep,
        level = 90, control = list(optimizer = "BFGS", reltol = 1e-13, maxit = 1800L,
                                   tau2.init = c(.57, .31, .31), rho.init = rho_init))
}

values <- function(model) list(G = unname(model$G), coefficients = I(unname(coef(model))),
    covariance = unname(vcov(model)), likelihood = as.numeric(logLik(model)), parameters = attr(logLik(model), "df"))

gen <- fit("GEN")
stopifnot(min(eigen(gen$G, symmetric = TRUE, only.values = TRUE)$values) >= -1e-8)
ref <- values(gen)
cutoff <- as.numeric(logLik(gen)) - qchisq(.9, 1L) / 2
optimum <- gen$tau2[2L]
difference <- function(value) as.numeric(logLik(fit("GEN", c(NA, value, value)))) - cutoff
lower <- if (difference(1e-4) >= 0) 0 else uniroot(difference, c(1e-4, optimum), tol = 1e-9)$root
ref$interval <- I(c(lower, uniroot(difference, c(optimum, 3), tol = 1e-9)$root))
cluster <- study %% 4L
ref$deletions <- lapply(unique(cluster), function(label) values(fit("GEN", keep = cluster != label)))
results <- list(diagonal = values(fit("GDIAG")), unstructured = ref,
    anchored = values(fit("GEN", tau2 = c(NA, NA, .29), rho = c(.17, NA, NA))))
cat(jsonlite::toJSON(list(R = as.character(getRversion()), metafor = as.character(packageVersion("metafor")),
    effects = I(y), results = results), auto_unbox = TRUE, digits = NA, pretty = TRUE), "\n", sep = "")
