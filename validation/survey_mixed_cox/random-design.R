base <- commandArgs(trailingOnly = TRUE)
if (!length(base)) base <- "validation/coxme_covariance/expected-random-design.json"
reference <- jsonlite::fromJSON(base)
data <- as.data.frame(reference$data)
data$site <- factor(data$site)
data$lab <- factor(data$lab)
site_index <- as.integer(data$site)
site_design <- model.matrix(~ site - 1, data)
random_design <- cbind(site_design, site_design * data$x, model.matrix(~ lab - 1, data))
labels <- reference$labels
colnames(random_design) <- labels
data <- cbind(data, random_design)
data$patient <- seq_len(nrow(data))
data$sample_stratum <- 1L + (site_index - 1L) %/% 7L
data$psu_total <- 10L
data$person_total <- 25L
data$sample_weight <- .85 + .1 * data$x + .09 * (site_index %% 4L) + .16 * (data$z > 0)
data$in_domain <- data$patient %% 7L != 0L

variance <- c(1.15, .7)
kernels <- lapply(1:2, function(k) structure(reference$kernels[k, , ], dimnames = list(labels, labels)))
varlist <- coxme::coxmeMlist(kernels)
random_term <- paste0("(", paste(labels, collapse = " + "), " | 1)")
formula <- reformulate(c("x", "z", "offset(known_offset)", random_term), "survival::Surv(entry, time, event)")
control <- coxme::coxme.control(eps = 1e-11, toler.chol = 1e-12, optpar = list(method = "BFGS", control = list(reltol = 1e-9)))
design <- survey::svydesign(ids = ~site + patient, strata = ~sample_stratum, weights = ~sample_weight,
                            fpc = ~psu_total + person_total, data = data, nest = TRUE)
domain <- design[data$in_domain, ]
frame <- data[data$in_domain, ]
frame$case_weight <- frame$sample_weight / mean(frame$sample_weight)
fit <- coxme::coxme(formula, frame, weights = case_weight, varlist = varlist, vfixed = variance, control = control, ties = "breslow")
frame$conditional_offset <- frame$known_offset + predict(fit, type = "lp") - drop(as.matrix(frame[c("x", "z")]) %*% coef(fit))
fixed_at_mode <- survival::coxph(survival::Surv(entry, time, event) ~ x + z + offset(conditional_offset), frame,
                                weights = case_weight, init = coef(fit), control = survival::coxph.control(iter.max = 0), ties = "breslow")
influence <- residuals(fixed_at_mode, type = "score", weighted = TRUE) %*% vcov(fit)
linearized <- matrix(0, nrow(data), ncol(influence))
linearized[data$in_domain, ] <- influence
taylor <- list(beta = unname(coef(fit)), covariance = unname(survey::svyrecvar(influence, domain$cluster, domain$strata, domain$fpc)),
               naive_covariance = unname(vcov(fit)), linearized = linearized, design_df = survey::degf(domain),
               random = unname(coxme::ranef(fit)[[1L]]))

factors <- vapply(seq_len(7L), function(i) {
    removed <- ((i + 2L * data$sample_stratum) %% 7L) + 1L + 7L * (data$sample_stratum - 1L)
    ifelse(site_index == removed, 0, 7/6)
}, numeric(nrow(data)))
scale <- 6/7
rscales <- rep(1, ncol(factors))
rep_design <- survey::svrepdesign(data = data, weights = ~sample_weight, repweights = factors * data$sample_weight,
                                  scale = scale, rscales = rscales, type = "other", combined.weights = TRUE, mse = TRUE)
rep_call <- substitute(svycoxme::svycoxme(model, rep_design, varlist = varlist, vfixed = variance, return.replicates = TRUE,
                                           rescale = NULL, control = control, ties = "breslow", multicore = FALSE),
                       list(model = call("~", formula[[2L]], formula[[3L]])))
rep_fit <- eval(rep_call)
replicate <- list(beta = unname(coef(rep_fit)), covariance = unname(vcov(rep_fit)), estimates = unname(rep_fit$replicates),
                  residual_df = rep_fit$degf.resid)
# Use the full vector of random design columns even when a site is omitted.
profiles <- c(2, 78, 215)
times <- c(0, 1, 2, 4, 7)
entry <- c(0, 1, 1.5)
new_z <- random_design[profiles, ]
v <- diag(new_z %*% (variance[1] * kernels[[1]] + variance[2] * kernels[[2]]) %*% t(new_z))
curves <- function(w) {
    frame <- data[w > 0, ]
    frame$case_weight <- w[w > 0]
    fit <- coxme::coxme(formula, frame, weights = case_weight, varlist = varlist, vfixed = variance,
                        control = control, ties = "breslow")
    frame$eta <- predict(fit, type = "lp") + frame$known_offset
    event_times <- sort(unique(frame$time[frame$event == 1]))
    jumps <- vapply(event_times, function(t) {
        risk <- frame$entry < t & frame$time >= t
        deaths <- frame$time == t & frame$event == 1
        sum(frame$case_weight[deaths]) / sum(frame$case_weight[risk] * exp(frame$eta[risk]))
    }, 1.)
    at <- function(t) c(0, cumsum(jumps))[findInterval(t, event_times) + 1L]
    fixed <- drop(as.matrix(data[profiles, c("x", "z")]) %*% coef(fit)) + data$known_offset[profiles]
    eta <- fixed + drop(new_z %*% coxme::ranef(fit)[[1]])
    conditional <- outer(at(entry), at(times), function(a, b) pmax(b - a, 0)) * exp(eta)
    marginal <- t(vapply(seq_along(profiles), function(i) {
        logS <- function(q) log(integrate(function(b) dnorm(b) * exp(-q * exp(fixed[i] + b * sqrt(v[i]))),
                                          -13, 13, rel.tol = 1e-11)$value)
        pmax(0, logS(at(entry[i])) - vapply(at(times), logS, 1.))
    }, numeric(length(times))))
    list(conditional = unname(conditional), marginal = marginal)
}
full <- curves(data$sample_weight / mean(data$sample_weight))
rw <- factors * data$sample_weight
copies <- apply(rw / mean(rw[, 1]), 2, curves)
summarize_curve <- function(type, mse) {
    C <- full[[type]]
    mat <- t(vapply(copies, function(x) as.vector(x[[type]]), numeric(length(C))))
    se <- function(values, center) {
        result <- survey::svrVar(values, scale, rscales, mse = mse, coef = as.vector(center))
        matrix(sqrt(diag(result)), nrow(C))
    }
    hazard_se <- se(mat, C)
    radius <- ifelse(C > 0, qnorm(.95) * hazard_se / C, 0)
    list(cumulative_hazard = C, survival_se = se(exp(-mat), exp(-C)), cumulative_hazard_se = hazard_se,
         lower = exp(-C * exp(radius)), upper = exp(-C * exp(-radius)))
}
replicate$prediction <- list(rows = profiles, times = times, entry = entry,
                             conditional = summarize_curve("conditional", TRUE),
                             marginal = summarize_curve("marginal", TRUE),
                             mean_centered = summarize_curve("conditional", FALSE))
# Differentiate an independent R refit at fixed covariance scales for
# every in-domain sampling weight. Use the original two-stage design.
domain_weights <- data$sample_weight * data$in_domain
domain_curves <- function(weights) {
    curves(weights / mean(weights[data$in_domain]))
}
base_curves <- domain_curves(domain_weights)
delta <- 1e-4
gradient <- t(vapply(which(data$in_domain), function(j) {
    step <- numeric(nrow(data))
    step[j] <- delta * domain_weights[j]
    (unlist(domain_curves(domain_weights + step)) - unlist(domain_curves(domain_weights - step))) / (2 * delta)
}, numeric(2 * length(times) * length(profiles))))
V <- survey::svyrecvar(gradient, domain$cluster, domain$strata, domain$fpc)
se <- matrix(sqrt(diag(V)), nrow = length(profiles))
taylor$prediction <- list(rows = profiles, times = times, entry = entry)
for (type in names(base_curves)) {
    C <- base_curves[[type]]
    cols <- seq_along(times) + if (type == "conditional") 0 else length(times)
    hazard_se <- se[, cols]
    radius <- ifelse(C > 0, qnorm(.95) * hazard_se / C, 0)
    taylor$prediction[[type]] <- list(cumulative_hazard = C, survival_se = exp(-C) * hazard_se,
                                     cumulative_hazard_se = hazard_se,
                                     lower = exp(-C * exp(radius)), upper = exp(-C * exp(-radius)))
}
columns <- c("patient", "sample_stratum", "psu_total", "person_total", "sample_weight", "in_domain")
cat(jsonlite::toJSON(list(R = as.character(getRversion()), survey = as.character(packageVersion("survey")),
    svycoxme = as.character(packageVersion("svycoxme")), design = as.list(data[columns]), kernel_scales = variance,
    taylor = taylor, replicate = replicate, factors = factors, scale = scale, rscales = rscales),
    auto_unbox = TRUE, digits = 17, pretty = TRUE), "\n", sep = "")
