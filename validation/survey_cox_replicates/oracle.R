suppressPackageStartupMessages(library(survey))
Surv <- survival::Surv
strata <- survival::strata

id <- seq_len(48L)
people <- data.frame(id = id, start = (id * 7L) %% 6L, x1 = ((id * 13L) %% 31L - 15) / 9,
    x2 = as.integer(id %% 3L == 0L), event = as.integer(id %% 5L != 2L),
    w = .7 + ((id * 5L) %% 14L) / 4, group = ifelse(id %% 2L == 0L, "A", "B"), include = id %% 4L != 1L)
people$stop <- people$start + 2 + (id * 3L) %% 11L
set.seed(9916)
multiplier <- vapply(1:9, function(j) {
    value <- runif(length(id), .42, 2.3)
    value[sample.int(length(id), 10L)] <- 0
    value
}, numeric(length(id)))
rscales <- c(.8, 1.25, .7, 1, .95, 0, 1.1, .8, .75)

compare <- function(name, ties, counting = FALSE, domain = FALSE, combined = FALSE, mse = TRUE) {
    d <- people
    if (counting) {
        first <- transform(people, stop = start + 1, event = 0L)
        last <- transform(people, start = start + 1, x1 = x1 + (id %% 4L - 2) * .28)
        d <- rbind(first[people$id %% 5L != 0L, ], last)
        d$start[c(3L, 18L)] <- d$start[c(3L, 18L)] + 1e-9
    }
    raw <- multiplier[d$id, ]
    if (combined) raw <- raw * d$w
    design <- svrepdesign(data = d, weights = ~w, repweights = raw, type = "other", combined.weights = combined,
                          scale = .18, rscales = rscales, mse = mse)
    if (domain) design <- design[d$include, ]
    form <- if (counting) Surv(start, stop, event) ~ x1 + x2 + strata(group) else Surv(stop, event) ~ x1 + x2
    used <- model.frame(design)
    model_call <- substitute(svycoxph(FORM, design = design, method = TIES, return.replicates = TRUE),
                             list(FORM = call("~", form[[2L]], form[[3L]]), TIES = ties))
    fit <- eval(model_call)
    used$fitweight <- used$w / mean(used$w)
    control <- survival::coxph.control(eps = 1e-12, toler.chol = 1e-14)
    full <- survival::coxph(form, used, weights = fitweight, ties = ties, robust = FALSE, y = TRUE, control = control)
    # Lock the response's time-fix geometry to the full fitting sample.
    used$stop <- full$y[, if (counting) "stop" else "time"]
    if (counting) used$start <- full$y[, "start"]
    native <- withReplicates(design, function(w, ignored) {
        subset <- w > 0
        part <- used[subset, ]
        part$fitweight <- w[subset] / max(w)
        survival::coxph(form, part, weights = fitweight, ties = ties, robust = FALSE,
                       timefix = FALSE, control = control)$coefficients
    }, return.replicates = TRUE)
    fit_summary <- function(coefficient, covariance, estimates) {
        sd <- sqrt(diag(covariance))
        list(coefficients = unname(coefficient), covariance = unname(covariance), replicate_estimates = unname(estimates),
             variance_center = if (mse) I(unname(coefficient)) else I(unname(colMeans(estimates[rscales > 0, , drop = FALSE]))),
             standard_errors = unname(sd), naive_covariance = unname(full$var),
             log_likelihood = full$loglik[2L], null_log_likelihood = full$loglik[1L],
             pvalues = unname(2 * pnorm(-abs(coefficient / sd))),
             lower_hazard_ratios = unname(exp(coefficient - qnorm(.975) * sd)),
             upper_hazard_ratios = unname(exp(coefficient + qnorm(.975) * sd)),
             hazard_ratios = unname(exp(coefficient)), design_df = degf(design), residual_df = degf(design) + 1L - length(coefficient))
    }
    list(id = name, time = d$stop, status = d$event, moderators = unname(as.matrix(d[c("x1", "x2")])),
         start = if (counting) d$start else NULL, subset = if (domain) d$include else NULL,
         model_strata = if (counting) d$group else NULL, ties = ties,
         design = list(weights = d$w, repweights = raw, type = "other", combined_weights = combined,
                       scale = .18, rscales = rscales, mse = mse),
         positive_weights = fit_summary(as.numeric(native$theta), attr(native$theta, "var"), native$replicates),
         survey_4.5 = fit_summary(coef(fit), vcov(fit), fit$replicates))
}

out <- list(compare("right-efron-factors", "efron"), compare("right-breslow-weights", "breslow", combined = TRUE, mse = FALSE),
            compare("counting-domain", "efron", counting = TRUE, domain = TRUE, combined = TRUE, mse = FALSE))
encode <- function(value) jsonlite::toJSON(value, auto_unbox = TRUE, digits = NA, null = "null", na = "null")
cat('{"survey":', encode(as.character(packageVersion("survey"))), ', "survival":',
    encode(as.character(packageVersion("survival"))), ', "cases":[\n',
    paste(vapply(out, encode, character(1)), collapse = ',\n'), '\n]}\n', sep = "")
