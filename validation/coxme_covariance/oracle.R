set.seed(52303L)
groups <- 24L
center <- factor(rep(sprintf("site-%02d", seq_len(groups)), each = 18L))
n <- length(center)
x <- rbinom(n, 1, .48)
z <- rnorm(n)
random <- matrix(rnorm(groups * 2L), ncol = 2L) %*% rbind(c(.68, .24), c(0, .55))
entry <- ifelse(runif(n) < .58, runif(n, 0, 2.1), 0)
latent <- rexp(n, rate = .19 * exp(.42 * x - .29 * z + random[center, 1L] + random[center, 2L] * x))
censor <- rexp(n, rate = .12)
time <- entry + pmin(latent, censor)
event <- as.integer(latent <= censor)
stop <- ceiling(time * 4) / 4
start <- floor(entry * 4) / 4
ward <- interaction(center, rep(rep(1:3, each = 6L), groups), drop = TRUE)
cohort <- factor(rep(c("north", "south", "south", "north"), length.out = n))
case_weight <- rep(c(.75, 1.25, 1.5, 1), length.out = n)
known_offset <- .52 * sin(seq_len(n) / 7) + .3 * x
data <- data.frame(center, ward, x, z, entry, time, start, stop, event, cohort, case_weight, known_offset)
strata <- survival::strata
k <- outer(seq_len(groups), seq_len(groups), function(i, j) .47^abs(i - j))
dimnames(k) <- list(levels(center), levels(center))
control <- coxme::coxme.control(eps = 1e-11, toler.chol = 1e-12, optpar = list(method = "BFGS", control = list(reltol = 1e-9)))
fit_cases <- list(
    intercept = coxme::coxme(survival::Surv(time, event) ~ x + z + (1 | center), data, ties = "breslow", control = control),
    slope = coxme::coxme(survival::Surv(time, event) ~ x + z + (1 + x | center), data, ties = "breslow", control = control),
    efron_entry = coxme::coxme(survival::Surv(start, stop, event) ~ x + z + (1 | center), data, ties = "efron", control = control),
    nested = coxme::coxme(survival::Surv(time, event) ~ x + z + (1 | center) + (1 | ward), data, ties = "breslow", control = control),
    kernel = coxme::coxme(survival::Surv(time, event) ~ x + z + (1 | center), data, ties = "breslow", control = control,
                           varlist = coxme::coxmeMlist(list(k))),
    efron_kernel = coxme::coxme(survival::Surv(start, stop, event) ~ x + z + (1 | center), data, ties = "efron", control = control,
                                 varlist = coxme::coxmeMlist(list(k))),
    multiple_kernels = coxme::coxme(survival::Surv(time, event) ~ x + z + (1 | center), data, ties = "breslow", control = control,
                                     varlist = coxme::coxmeMlist(list(k, structure(diag(groups), dimnames = dimnames(k))))),
    stratified_weighted = coxme::coxme(survival::Surv(start, stop, event) ~ x + z + strata(cohort) + (1 | center), data,
                                        ties = "efron", control = control, weights = case_weight,
                                        varlist = coxme::coxmeMlist(list(k))),
    offset_weighted = coxme::coxme(survival::Surv(start, stop, event) ~ x + z + offset(known_offset) + strata(cohort) + (1 | center),
                                    data, ties = "efron", control = control, weights = case_weight,
                                    varlist = coxme::coxmeMlist(list(k))),
    fixed_kernel = coxme::coxme(survival::Surv(time, event) ~ x + z + (1 | center), data, ties = "breslow", control = control,
                                 varlist = coxme::coxmeMlist(list(k)), vfixed = .48)
)
summarize <- function(fit) {
    ran <- coxme::ranef(fit)
    variance <- lapply(coxme::VarCorr(fit), unname)
    random_labels <- lapply(ran, function(values) if (is.matrix(values)) rownames(values) else names(values))
    report <- summary(fit)
    contrasts <- rbind(diag(2), c(1, -1))
    log_hr <- drop(contrasts %*% coxme::fixef(fit))
    se <- sqrt(diag(contrasts %*% vcov(fit) %*% t(contrasts)))
    stopifnot(isTRUE(all.equal(unname(report$coefficients[, 3]), unname(se[1:2]))))
    tests <- cbind(log_hr, exp(log_hr), se, log_hr / se, 2 * pnorm(-abs(log_hr / se)),
                   exp(log_hr - qnorm(.95) * se), exp(log_hr + qnorm(.95) * se))
    list(beta = unname(coxme::fixef(fit)), fixed_covariance = unname(vcov(fit)), variance = variance,
         tests = unname(tests), chi = unname(report$chi), counts = unname(report$n),
         random = ran, random_labels = random_labels, loglik = c(integrated = unname(logLik(fit, type = "integrated")),
                                  penalized = unname(logLik(fit, type = "penalized"))),
         penalty = fit$penalty, raw_loglik = fit$loglik, df = fit$df, linear = unname(predict(fit, type = "lp")))
}
cat(jsonlite::toJSON(list(R = as.character(getRversion()), coxme = as.character(packageVersion("coxme")),
    survival = as.character(packageVersion("survival")), data = as.list(data), kernel = unname(k), cases = lapply(fit_cases, summarize)),
    auto_unbox = TRUE, digits = 17, dataframe = "columns", pretty = TRUE), "\n", sep = "")
