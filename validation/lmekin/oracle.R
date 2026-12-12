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
for (name in intersect(names(cases), c("ml", "reml", "fixed", "crossed", "weighted_offset"))) {
    model <- cases[[name]]
    crossed <- name %in% c("crossed", "weighted_offset")
    design <- if (crossed) basis else model.matrix(~ 0 + site)
    fixed <- cbind(1, x, z)
    prior <- if (crossed) model$variance[1] * kin + model$variance[2] * labs else model$variance * k
    root_prior <- t(chol(prior))
    combined <- cbind(fixed, design %*% root_prior)
    weights <- if (name == "weighted_offset") data$weights else rep(1, nrow(fixed))
    information <- crossprod(combined * sqrt(weights / model$residual)) +
                   diag(c(rep(0, ncol(fixed)), rep(1, ncol(design))))
    rows <- c(1L, 6L, 13L, 22L)
    new_fixed <- fixed[rows, ]
    new_fixed[, 2] <- new_fixed[, 2] + .18
    new_random <- design[rows, ]
    new_random[4, ] <- .5 * (new_random[1, ] + new_random[2, ])
    shift <- c(.2, .1, -.15, 0)
    precision <- c(.5, 1, 2, 3)
    interval <- function(random, noise) {
        target <- cbind(new_fixed, random %*% root_prior)
        center <- drop(new_fixed %*% model$beta + random %*% model$random) + shift
        se <- sqrt(rowSums((target %*% solve(information)) * target) + noise)
        unname(cbind(center, se, center - qnorm(.95) * se, center + qnorm(.95) * se))
    }
    cases[[name]]$prediction <- list(x = unname(new_fixed), z = unname(new_random), offset = shift,
        precision = precision, fixed = interval(0 * new_random, 0), conditional = interval(new_random, 0),
        observation = interval(new_random, model$residual / precision))
    if (name == "fixed") {
        v <- diag(nrow(fixed)) + .7 * design %*% k %*% t(design)
        white <- solve(t(chol(v)))
        wx <- white %*% fixed
        wy <- drop(white %*% data$y)
        gls <- lm(wy ~ wx - 1)
        se <- sqrt(rowSums((new_fixed %*% vcov(gls)) * new_fixed))
        center <- drop(new_fixed %*% coef(gls)) + shift
        radius <- qt(.95, df.residual(gls)) * se
        cases[[name]]$prediction$t <- unname(cbind(center, se, center - radius, center + radius))
    }
}
columns <- c("x", "z", "site", "lab", "y", "y_crossed", "weights", "known_offset")
nested <- coxme::lmekin(y ~ x + z + (1 | site/lab), data, method = "REML",
                        vfixed = c(.6, .3), control = control)
effects <- coxme::ranef(nested)
cases$nested <- list(beta = unname(coxme::fixef(nested)), residual = nested$sigma^2,
                     labels = unlist(lapply(effects, names), use.names = FALSE),
                     random = unlist(effects, use.names = FALSE), loglik = unname(nested$loglik))
output <- list(R = as.character(getRversion()), coxme = as.character(packageVersion("coxme")), data = as.list(data[columns]),
               kernels = list(site = unname(k), crossed = list(unname(kin), unname(labs))), labels = labels, cases = cases)
cat(jsonlite::toJSON(output, auto_unbox = TRUE, digits = 17, pretty = TRUE), "\n", sep = "")
