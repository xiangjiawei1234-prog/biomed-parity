reference <- jsonlite::fromJSON(commandArgs(trailingOnly = TRUE)[1])
data <- as.data.frame(reference$data)
data$center <- factor(data$center)
k <- reference$kernel
dimnames(k) <- list(levels(data$center), levels(data$center))
noise <- structure(diag(nrow(k)), dimnames = dimnames(k))
control <- coxme::coxme.control(eps = 1e-11, toler.chol = 1e-12,
                               optpar = list(method = "BFGS", control = list(reltol = 1e-10)))
intervals <- function(case) {
    original <- reference$cases[[case]]
    scales <- original$variance$center
    kernels <- if (length(scales) == 1) list(k) else list(k, noise)
    target <- original$loglik[1] - qchisq(.90, 1) / 2
    t(vapply(seq_along(scales), function(index) {
        score <- function(value) {
            fixed <- rep(NA_real_, length(scales))
            fixed[index] <- exp(value)
            # Optimize the second scale independently to resolve small nuisance
            # variances near zero without relying on BFGS stopping criteria.
            evaluate <- function(other) {
                fixed[is.na(fixed)] <- exp(other)
                model <- coxme::coxme(survival::Surv(time, event) ~ x + z + (1 | center), data,
                                      ties = "breslow", control = control, varlist = coxme::coxmeMlist(kernels),
                                      vfixed = fixed)
                stopifnot(max(abs(coxme::VarCorr(model)$center - fixed)) < 1e-7)
                as.numeric(logLik(model, type = "integrated")) - target
            }
            if (length(scales) == 1) evaluate(0) else
                optimize(evaluate, c(-16, 10), maximum = TRUE, tol = 1e-6)$objective
        }
        middle <- log(scales[index])
        lower <- if (score(-12) >= 0) 0 else exp(uniroot(score, c(-12, middle), tol = 1e-7)$root)
        upper <- exp(uniroot(score, c(middle, 3), tol = 1e-7)$root)
        c(lower, upper)
    }, numeric(2)))
}
cat(jsonlite::toJSON(list(single = intervals("kernel"), multiple = intervals("multiple_kernels")),
                     digits = 16, pretty = TRUE), "\n", sep = "")
