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
data$sample_stratum <- ifelse(site_index <= 7L, "north", "south")

set.seed(58361L)
enumerate <- function(population, sizes) {
    choices <- combn(seq_along(population), 4L)
    probability <- apply(choices, 2L, function(indices) prod(sizes[indices]))
    probability <- probability / sum(probability)
    indicator <- vapply(seq_len(ncol(choices)), function(i) as.numeric(seq_along(population) %in% choices[, i]),
                         numeric(length(population)))
    joint <- tcrossprod(sweep(indicator, 2L, probability, `*`), indicator)
    list(joint = joint, observed = population[choices[, sample.int(ncol(choices), 1L, prob = probability)]])
}
north <- enumerate(1:7, c(.5, 1, 1.5, .9, 3, 1.8, 1.3))
south <- enumerate(8:14, c(2, 1.4, .9, .7, 1.2, 2.5, 1))
marginal <- c(diag(north$joint), diag(south$joint))
joint <- tcrossprod(marginal)
joint[1:7, 1:7] <- north$joint
joint[8:14, 8:14] <- south$joint
selected <- sort(c(north$observed, south$observed))
data$probability <- marginal[site_index]
data$in_domain <- data$patient %% 6L != 0L
frame <- droplevels(data[site_index %in% selected, ])
sampled_psu <- match(as.character(frame$site), levels(data$site)[selected])
psu_joint <- joint[selected, selected]
row_joint <- psu_joint[sampled_psu, sampled_psu]

analysis <- frame[frame$in_domain, ]
analysis$case_weight <- (1 / analysis$probability) / mean(1 / analysis$probability)
variance <- c(1.15, .7)
kernels <- lapply(1:2, function(k) structure(reference$kernels[k, , ], dimnames = list(labels, labels)))
random_term <- paste0("(", paste(labels, collapse = " + "), " | 1)")
formula <- reformulate(c("x", "z", "offset(known_offset)", random_term), "survival::Surv(entry, time, event)")
control <- coxme::coxme.control(eps = 1e-11, toler.chol = 1e-12)
mixed <- coxme::coxme(formula, analysis, weights = case_weight, varlist = coxme::coxmeMlist(kernels), vfixed = variance,
                      control = control, ties = "efron")
analysis$conditional_offset <- analysis$known_offset + predict(mixed, type = "lp") - drop(as.matrix(analysis[c("x", "z")]) %*% coef(mixed))
fixed_at_mode <- survival::coxph(survival::Surv(entry, time, event) ~ x + z + offset(conditional_offset), analysis,
                                weights = case_weight, init = coef(mixed), control = survival::coxph.control(iter.max = 0), ties = "efron")
influence <- matrix(0, nrow(frame), length(coef(mixed)))
influence[frame$in_domain, ] <- residuals(fixed_at_mode, type = "score", weighted = TRUE) %*% vcov(mixed)
aggregate <- rowsum(influence, sampled_psu, reorder = FALSE)
psu_frame <- frame[!duplicated(sampled_psu), ]
cases <- lapply(c("HT", "YG"), function(estimator) {
    design <- survey::svydesign(ids = ~site, strata = ~sample_stratum, fpc = ~probability, data = psu_frame,
                                pps = survey::ppsmat(psu_joint, tolerance = 1e-12), variance = estimator)
    list(covariance = unname(survey:::ppsvar(aggregate, design)), design_df = survey::degf(design))
})
names(cases) <- c("HT", "YG")
expanded <- survey::svydesign(ids = ~site, strata = ~sample_stratum, fpc = ~probability, data = frame,
                              pps = survey::ppsmat(row_joint, tolerance = 1e-12), variance = "YG")
cat(jsonlite::toJSON(list(R = as.character(getRversion()), survey = as.character(packageVersion("survey")),
    sampled_rows = frame$patient - 1L, labels = levels(data$site)[selected], strata = frame$sample_stratum,
    in_domain = frame$in_domain, joint = psu_joint, kernel_scales = variance, beta = unname(coef(mixed)),
    naive_covariance = unname(vcov(mixed)), influence = influence, cases = cases,
    expanded_yg = unname(survey:::ppsvar(influence, expanded))), auto_unbox = TRUE, digits = 17,
    pretty = TRUE), "\n", sep = "")
