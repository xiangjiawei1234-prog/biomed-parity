args <- commandArgs(trailingOnly = TRUE)
cases <- jsonlite::read_json(args[[1L]])
suppressPackageStartupMessages(library(survey))
Surv <- survival::Surv
strata <- survival::strata
RNGkind("Mersenne-Twister", "Inversion", "Rejection")

set.seed(1622)
d <- expand.grid(patient = 1:3, clinic = 1:2, area = 1:3, region = 1:2, KEEP.OUT.ATTRS = FALSE)
d$band <- ifelse(d$patient == 3, 2, 1)
d$x1 <- rnorm(nrow(d))
d$x2 <- rbinom(nrow(d), 1, .45)
event_time <- rexp(nrow(d), rate = exp(.3 * d$x1 - .36 * d$x2))
censor_time <- rexp(nrow(d), rate = .32)
d$time <- pmax(round(pmin(event_time, censor_time) * 5), 1)
d$status <- as.integer(event_time <= censor_time)
d$model_group <- ifelse(d$patient == 1, "lower", "upper")
d$basal <- .8 + runif(nrow(d), .2, 1.4)
d$include <- (d$region == 1 & (d$area != 2 | d$clinic == 1)) | (d$region == 2 & d$area == 2)

reference <- function(case) {
    data <- d
    stage_count <- case$stages
    lonely <- !is.null(case$lonely)
    if (lonely) data <- data[data$region == 1 | data$area == 2, ]
    data$p1 <- ifelse(data$region == 1 | lonely, .5, 1)
    data$p2 <- ifelse(data$area == 1, 1, .5)
    data$p3 <- 1 / 2
    data$w <- data$basal / (data$p1 * data$p2 * data$p3)
    data$constant <- 1
    if (stage_count == 2L) {
        # At the terminal cluster, multiple observation rows share clinic.
        groups <- c("region", "constant")
    } else {
        groups <- c("region", "constant", "band")
        # Patient 3 is a census in its own local stratum.
        data$p3[data$band == 2] <- 1
    }
    units <- c("area", "clinic", "patient")[seq_len(stage_count)]
    fractions <- paste0("p", seq_len(stage_count))
    if (isTRUE(case$domain)) {
        data$x1[!data$include] <- NA_real_
        data$time[!data$include] <- NA_real_
        data$status[!data$include] <- NA_integer_
    }
    options(survey.ultimate.cluster = isTRUE(case$ultimate_cluster),
            survey.lonely.psu = if (lonely) case$lonely else "fail",
            survey.adjust.domain.lonely = FALSE)
    design <- svydesign(ids = reformulate(units), strata = reformulate(groups), fpc = reformulate(fractions),
                        weights = ~w, data = data, nest = TRUE)
    form <- if (isTRUE(case$model_strata)) Surv(time, status) ~ x1 + x2 + strata(model_group) else
        Surv(time, status) ~ x1 + x2
    call <- list(form, design = design, method = case$ties)
    if (isTRUE(case$domain)) call$subset <- quote(include)
    fit <- do.call(svycoxph, call)
    ci <- exp(confint(fit))
    invisible(capture.output(table <- summary(fit)$coefficients))
    list(input = list(time = data$time, status = data$status, covariates = unname(as.matrix(data[c("x1", "x2")])),
                      weights = data$w, psu = unname(as.matrix(data[units])), strata = unname(as.matrix(data[groups])),
                      model_strata = if (isTRUE(case$model_strata)) data$model_group else NULL,
                      fpc = unname(as.matrix(data[fractions])), subset = if (isTRUE(case$domain)) data$include else NULL,
                      ties = case$ties, ultimate_cluster = isTRUE(case$ultimate_cluster),
                      lonely_psu = if (lonely) case$lonely else "fail"),
         fit = list(coefficients = unname(coef(fit)), covariance = unname(vcov(fit)),
                    naive_covariance = unname(fit$inv.info), standard_errors = unname(sqrt(diag(vcov(fit)))),
                    hazard_ratios = unname(exp(coef(fit))), lower_hazard_ratios = unname(ci[, 1]),
                    upper_hazard_ratios = unname(ci[, 2]), pvalues = unname(table[, "Pr(>|z|)"]),
                    log_likelihood = fit$ll[[2L]], null_log_likelihood = fit$ll[[1L]],
                    design_df = fit$degf.resid + length(coef(fit)) - 1L, residual_df = fit$degf.resid))
}

out <- setNames(lapply(cases, reference), vapply(cases, "[[", "", "id"))
cat(jsonlite::toJSON(list(R = as.character(getRversion()), survey = as.character(packageVersion("survey")),
    survival = as.character(packageVersion("survival")), results = out),
    auto_unbox = TRUE, digits = NA, null = "null", na = "null", pretty = TRUE), "\n", sep = "")
