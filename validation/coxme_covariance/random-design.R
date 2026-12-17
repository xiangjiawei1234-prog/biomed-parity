base <- commandArgs(trailingOnly = TRUE)
if (!length(base)) base <- "validation/coxme_covariance/expected.json"
data <- as.data.frame(jsonlite::fromJSON(base)$data)
data <- data[data$center %in% unique(data$center)[seq_len(14L)], ]
data$site <- factor(data$center)
data$lab <- factor((seq_len(nrow(data)) + as.integer(data$site)) %% 5L)
lab_shift <- c(-.8, .5, -.35, 1.1, -.1)
data$time <- data$entry + (data$time - data$entry) * exp(-lab_shift[data$lab])
site_matrix <- model.matrix(~ site - 1, data)
lab_matrix <- model.matrix(~ lab - 1, data)
basis <- cbind(site_matrix, site_matrix * data$x, lab_matrix)
labels <- sprintf("r%02d", seq_len(ncol(basis)))
colnames(basis) <- labels
site_rows <- seq_len(2L * ncol(site_matrix))
lab_rows <- setdiff(seq_len(ncol(basis)), site_rows)
k <- outer(seq_len(ncol(site_matrix)), seq_len(ncol(site_matrix)), function(i, j) .45^abs(i - j))
site_kernel <- lab_kernel <- matrix(0, ncol(basis), ncol(basis), dimnames = list(labels, labels))
site_kernel[site_rows, site_rows] <- kronecker(rbind(c(1, .28), c(.28, .60)), k)
lab_kernel[lab_rows, lab_rows] <- diag(length(lab_rows))
random_term <- paste0("(", paste(labels, collapse = " + "), " | 1)")
formula <- reformulate(c("x", "z", "offset(known_offset)", random_term), "survival::Surv(entry, time, event)")
control <- coxme::coxme.control(eps = 1e-11, toler.chol = 1e-12, optpar = list(method = "BFGS", control = list(reltol = 1e-9)))
fit <- coxme::coxme(formula, cbind(data, basis), varlist = coxme::coxmeMlist(list(site_kernel, lab_kernel)),
                    control = control, ties = "breslow")
ran <- coxme::ranef(fit)[[1L]]
stopifnot(identical(names(ran), labels))
results <- list(beta = unname(coef(fit)), fixed_covariance = unname(vcov(fit)), variance = unname(coxme::VarCorr(fit)[[1L]]),
                random = unname(ran), linear = predict(fit, type = "lp"), raw_loglik = fit$loglik,
                partial = as.numeric(logLik(fit, type = "penalized")), integrated = as.numeric(logLik(fit, type = "integrated")))
# Use the fitted tie convention for diagnostics on both predictor scales.
diagnostics <- function(model, include_offset) {
    model$method <- model$ties
    if (include_offset) model$linear.predictor <- model$linear.predictor + data$known_offset
    z <- survival::cox.zph(model, transform="km")
    list(table=unname(z$table), residuals=unname(z$y), variance=unname(z$var), time=z$time, x=z$x)
}
results$diagnostics <- lapply(c(FALSE, TRUE), function(include) diagnostics(fit, include))
cat(jsonlite::toJSON(list(R = as.character(getRversion()), coxme = as.character(packageVersion("coxme")),
    data = as.list(data[c("time", "entry", "event", "x", "z", "site", "lab", "known_offset")]), labels = labels,
    kernels = list(unname(site_kernel), unname(lab_kernel)), fit = results), auto_unbox = TRUE, digits = 17,
    pretty = TRUE), "\n", sep = "")
