base <- commandArgs(trailingOnly = TRUE)
if (!length(base)) base <- "validation/coxme_covariance/expected.json"
input <- jsonlite::fromJSON(base)
data <- as.data.frame(input$data)
data$site <- factor(data$center)
j <- as.integer(data$site)
data$patient <- seq_len(nrow(data))
data$sample_stratum <- 1L + (j - 1L) %/% 8L
data$psu_total <- 12L
data$person_total <- 25L
data$sample_weight <- 1.1 + .13 * data$x + .09 * (j %% 5L) + .17 * (data$z > 0)
data$analytic_weight <- .8 + .1 * (j %% 4L) + .17 * (data$x == 1)
data$in_domain <- data$patient %% 6L != 0L
strata <- survival::strata
formula <- survival::Surv(time, event) ~ x + z + (1 | site)
counting_formula <- survival::Surv(start, stop, event) ~ x + z + (1 | site)
control <- coxme::coxme.control(eps = 1e-11, toler.chol = 1e-12, optpar = list(method = "BFGS", control = list(reltol = 1e-9)))
design <- survey::svydesign(ids = ~site + patient, strata = ~sample_stratum, weights = ~sample_weight,
                            fpc = ~psu_total + person_total, data = data, nest = TRUE)
taylor <- svycoxme::svycoxme(formula, design, ties = "breslow", control = control)
counting <- svycoxme::svycoxme(counting_formula, design, subset = in_domain, ties = "efron", control = control)
analytic <- svycoxme::svycoxme(formula, design, weights = analytic_weight, ties = "breslow", control = control)
reps <- sapply(seq_len(9L), function(i) {
    removed <- 1L + ((i + data$sample_stratum * 2L) %% 8L) + 8L * (data$sample_stratum - 1L)
    ifelse(j == removed, 0, 8/7)
})
scale <- 7/9
rscales <- rep(1, ncol(reps))
combined <- survey::svrepdesign(data = data, weights = ~sample_weight, repweights = reps * data$sample_weight,
                                scale = scale, rscales = rscales, type = "other", combined.weights = TRUE, mse = TRUE)
uncombined <- survey::svrepdesign(data = data, weights = ~sample_weight, repweights = reps,
                                  scale = scale, rscales = rscales, type = "other", combined.weights = FALSE, mse = FALSE)
fit_combined <- svycoxme::svycoxme(survival::Surv(time, event) ~ x + z + (1 | site), combined, return.replicates = TRUE, rescale = NULL,
                                   ties = "breslow", control = control, multicore = FALSE)
fit_uncombined <- svycoxme::svycoxme(survival::Surv(time, event) ~ x + z + (1 | site), uncombined, return.replicates = TRUE, rescale = TRUE,
                                     ties = "breslow", control = control, multicore = FALSE)
fit_offset_replicates <- svycoxme::svycoxme(survival::Surv(time, event) ~ x + z + offset(known_offset) + (1 | site), combined,
                                           return.replicates = TRUE, rescale = NULL, ties = "breslow", control = control, vfixed = .65,
                                           multicore = FALSE)
tail_covariance <- function(info, width) {
    indices <- tail(seq_len(nrow(info)), width)
    as.matrix(info)[indices, indices, drop = FALSE]
}
summarize <- function(fit) {
    list(beta = unname(coxme::fixef(fit)), covariance = unname(vcov(fit)), variance = unname(coxme::VarCorr(fit)[[1]]),
         design_df = fit$degf.resid, naive_covariance = if(is.null(fit$inv.info)) NULL else tail_covariance(fit$inv.info, length(coef(fit))),
         replicates = unname(fit$replicates))
}
stratified_fixture <- function(with_offset = FALSE) {
    frame <- data
    frame$case_weight <- frame$sample_weight / mean(frame$sample_weight)
    kernel <- input$kernel
    dimnames(kernel) <- list(levels(frame$site), levels(frame$site))
    model <- survival::Surv(start, stop, event) ~ x + z + strata(cohort) + (1 | site)
    if (with_offset) model <- update(model, . ~ . + offset(known_offset))
    fit <- coxme::coxme(model,
                        data = frame, weights = case_weight, ties = "efron", control = control,
                        varlist = coxme::coxmeMlist(list(kernel)))
    frame$conditional_offset <- predict(fit, type = "lp") - drop(as.matrix(frame[c("x", "z")]) %*% coef(fit))
    if (with_offset) frame$conditional_offset <- frame$conditional_offset + frame$known_offset
    fixed_at_mode <- survival::coxph(survival::Surv(start, stop, event) ~ x + z + strata(cohort) + offset(conditional_offset),
                                    data = frame, weights = case_weight, init = coef(fit), ties = "efron",
                                    control = survival::coxph.control(iter.max = 0))
    linearized <- residuals(fixed_at_mode, type = "score", weighted = TRUE) %*% vcov(fit)
    variance <- survey::svyrecvar(linearized, design$cluster, design$strata, design$fpc)
    list(beta = unname(coef(fit)), covariance = unname(variance), variance = unname(coxme::VarCorr(fit)[[1]]),
         design_df = survey::degf(design) - length(coef(fit)) + 1, naive_covariance = unname(vcov(fit)),
         linearized = unname(linearized), integrated = as.numeric(logLik(fit, type = "integrated")))
}
cases <- lapply(list(taylor = taylor, counting = counting, analytic = analytic,
                     combined = fit_combined, uncombined = fit_uncombined, offset_replicates = fit_offset_replicates), summarize)
cases$stratified <- stratified_fixture()
cases$offset_taylor <- stratified_fixture(with_offset = TRUE)
cat(jsonlite::toJSON(list(R = as.character(getRversion()), survey = as.character(packageVersion("survey")),
    svycoxme = as.character(packageVersion("svycoxme")), data = as.list(data), kernel = input$kernel, replicates = reps,
    scale = scale, rscales = rscales, cases = cases),
    auto_unbox = TRUE, digits = 17, pretty = TRUE), "\n", sep = "")
