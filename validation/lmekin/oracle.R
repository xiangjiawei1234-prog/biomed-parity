set.seed(57901L)
groups <- 13L
site <- factor(rep(sprintf("site-%02d", seq_len(groups)), each = 9L))
n <- length(site)
x <- rbinom(n, 1L, .49)
z <- rnorm(n)
lab <- factor((seq_len(n) + as.integer(site)) %% 7L)
site_basis <- model.matrix(~ site - 1)
lab_basis <- model.matrix(~ lab - 1)
basis <- cbind(site_basis, site_basis * x, lab_basis)
labels <- sprintf("r%02d", seq_len(ncol(basis)))
colnames(basis) <- labels
k <- outer(seq_len(groups), seq_len(groups), function(i,j) .45^abs(i-j))
dimnames(k) <- list(levels(site),levels(site))
wide <- 2L*groups
kin <- labs <- matrix(0, ncol(basis), ncol(basis), dimnames = list(labels,labels))
kin[seq_len(wide), seq_len(wide)] <- kronecker(rbind(c(1,.32),c(.32, .8)), k)
lab_indices <- seq.int(wide+1L,ncol(basis))
labs[lab_indices,lab_indices] <- diag(length(lab_indices))
y <- .92 + .72*x - .3*z + drop(site_basis %*% (t(chol(k)) %*% rnorm(groups))) + rnorm(n, sd=.62)
wide_effect <- t(chol(kin+labs)) %*% rnorm(ncol(basis))
y_crossed <- .92 + .72*x - .3*z + drop(basis %*% wide_effect) + rnorm(n, sd=.62)
weights <- .4 + 1.9 * (z > 0) + .15 * x
known_offset <- sin(seq_len(n)/7)/2 + .3*x
data <- data.frame(y,y_crossed,x,z,site,lab,weights,known_offset,basis)
control <- coxme::coxme.control(eps = 1e-11, toler.chol = 1e-12,
                               optpar = list(method = "BFGS", control = list(reltol = 1e-9)))
fit_site <- function(method, weights = NULL, vfixed = NULL, with_offset = FALSE) {
    formula <- if (with_offset) y ~ x + z + offset(known_offset) + (1 | site) else y ~ x + z + (1 | site)
    coxme::lmekin(formula, data, weights = weights, varlist = coxme::coxmeMlist(list(k)), vfixed = vfixed,
                  control = control, method = method)
}
summarize <- function(fit) {
    list(beta = unname(coxme::fixef(fit)), fixed_covariance = unname(vcov(fit)), variance = unname(coxme::VarCorr(fit)[[1L]]),
         random = unname(coxme::ranef(fit)[[1L]]), residual = fit$sigma^2, loglik = unname(fit$loglik))
}
cases <- lapply(list(ml = fit_site("ML"), reml = fit_site("REML"), weighted_raw = fit_site("ML", weights = data$weights),
                     offset_raw = fit_site("ML", with_offset = TRUE), fixed = fit_site("REML", vfixed = .7)), summarize)
stopifnot(identical(cases$weighted_raw, cases$ml), identical(cases$offset_raw, cases$ml))
if ("--explicit-design" %in% commandArgs(trailingOnly = TRUE)) {
    term <- paste0("(", paste(labels, collapse = " + "), " | 1)")
    f <- reformulate(c("x", "z", term), "y_crossed")
    cases$crossed <- summarize(coxme::lmekin(f, data, varlist = coxme::coxmeMlist(list(kin, labs)),
                                             control = control, method = "REML"))

    root <- sqrt(data$weights)
    transformed <- data.frame(y = root * (data$y_crossed - known_offset), intercept = root, x = root * x, z = root * z,
                              root * basis)
    f <- reformulate(c("intercept", "x", "z", term), "y", intercept = FALSE)
    fit <- coxme::lmekin(f, transformed, varlist = coxme::coxmeMlist(list(kin, labs)),
                         control = control, method = "REML")
    cases$weighted_offset <- summarize(fit)
    cases$weighted_offset$loglik <- cases$weighted_offset$loglik + sum(log(root))
    cases$weighted_offset$conditional <- unname(known_offset + drop(cbind(1, x, z) %*% cases$weighted_offset$beta) +
                                                  drop(basis %*% cases$weighted_offset$random))
}
columns <- c("x", "z", "site", "lab", "y", "y_crossed", "weights", "known_offset")
output <- list(R = as.character(getRversion()), coxme = as.character(packageVersion("coxme")), data = as.list(data[columns]),
               kernels = list(site = unname(k), crossed = list(unname(kin), unname(labs))), labels = labels, cases = cases)
cat(jsonlite::toJSON(output, auto_unbox = TRUE, digits = 17, pretty = TRUE), "\n", sep = "")
