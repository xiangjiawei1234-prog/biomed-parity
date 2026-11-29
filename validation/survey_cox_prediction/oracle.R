args <- commandArgs(trailingOnly = TRUE)
cases <- jsonlite::read_json(args[[1L]])
sources <- jsonlite::read_json(args[[2L]])$results
suppressPackageStartupMessages(library(survey))
Surv <- survival::Surv
strata <- survival::strata

numeric_values <- function(x) vapply(x, function(value) if (is.null(value)) NA_real_ else value, numeric(1))
matrix_values <- function(x) do.call(rbind, lapply(x, numeric_values))

reference <- function(case) {
    input <- sources[[case$source]]$input
    x <- matrix_values(input$covariates)
    d <- data.frame(time = numeric_values(input$time), status = numeric_values(input$status),
                    x1 = x[, 1], x2 = x[, 2], w = unlist(input$weights))
    d$base <- if (is.null(input$model_strata)) "same" else unlist(input$model_strata)
    profile <- matrix_values(case$profiles)
    prediction <- data.frame(x1 = profile[, 1], x2 = profile[, 2])
    prediction$base <- if (is.null(case$model_strata)) "same" else unlist(case$model_strata)
    names <- c("cluster", "sample_stratum", "fraction")
    layouts <- list(input$psu, input$strata, input$fpc)
    variables <- lapply(seq_along(names), function(i) {
        matrix <- matrix_values(layouts[[i]])
        cols <- paste0(names[[i]], seq_len(ncol(matrix)))
        d[cols] <<- as.data.frame(matrix)
        reformulate(cols)
    })
    options(survey.ultimate.cluster = input$ultimate_cluster, survey.lonely.psu = input$lonely_psu)
    design <- svydesign(ids = variables[[1]], strata = variables[[2]], fpc = variables[[3]],
                        weights = ~w, nest = TRUE, data = d)
    if (!is.null(input$subset)) design <- design[unlist(input$subset), ]
    d <- model.frame(design)
    formula <- if (is.null(input$model_strata)) Surv(time, status) ~ x1 + x2 else
        Surv(time, status) ~ x1 + x2 + strata(base)
    ties <- input$ties
    times <- unlist(case$times)
    # Independent full refits after multiplicative weight perturbations. The
    # resulting influence vectors include baseline and coefficient estimation.
    predict_hazard <- function(w) {
        perturbed <- d
        perturbed$w <- w
        fit <- survival::coxph(formula, data = perturbed, weights = w, ties = ties,
                               control = survival::coxph.control(eps = 1e-12, toler.chol = 1e-14))
        training_risk <- w * exp(drop(as.matrix(d[c("x1", "x2")]) %*% coef(fit)))
        profile_risk <- exp(drop(profile %*% coef(fit)))
        t(vapply(seq_len(nrow(profile)), function(i) {
            group <- d$base == prediction$base[i]
            events <- sort(unique(d$time[group & d$status == 1L]))
            jumps <- vapply(events, function(t) {
                sum(w[group & d$time == t & d$status == 1L]) / sum(training_risk[group & d$time >= t])
            }, numeric(1))
            profile_risk[i] * vapply(times, function(t) sum(jumps[events <= t]), numeric(1))
        }, numeric(length(times))))
    }
    hazard <- predict_hazard(d$w)
    eps <- 3e-5
    perturb <- t(vapply(seq_len(nrow(d)), function(i) {
        ratio <- rep(0, nrow(d))
        ratio[i] <- eps
        as.numeric(predict_hazard(d$w * (1 + ratio)) - predict_hazard(d$w * (1 - ratio))) / (2 * eps)
    }, numeric(length(hazard))))
    total_cov <- survey::svyrecvar(perturb, design$cluster, design$strata, design$fpc)
    varlog <- matrix(diag(total_cov), nrow = nrow(profile))
    native <- list(time = times, survival = unname(exp(-hazard)), cumulative_hazard = unname(hazard),
                   variance_log_survival = unname(varlog), standard_errors = unname(exp(-hazard) * sqrt(varlog)))
    compatible <- NULL
    if (case$compare_survey) {
        fit <- do.call(svycoxph, list(formula, design = design, method = ties))
        compatible <- lapply(c(FALSE, TRUE), function(se) {
            curves <- predict(fit, prediction, type = "curve", se = se)
            survival <- do.call(rbind, lapply(curves, "[[", "surv"))
            variance <- if (se) do.call(rbind, lapply(curves, "[[", "varlog")) else NULL
            list(time = unname(curves[[1]]$time), survival = unname(survival),
                 cumulative_hazard = unname(-log(survival)), variance_log_survival = unname(variance),
                 standard_errors = if (se) unname(survival * sqrt(variance)) else NULL)
        })
        names(compatible) <- c("point", "variance")
    }
    list(native = native, survey = compatible)
}

out <- setNames(lapply(cases, reference), vapply(cases, "[[", "", "id"))
cat(jsonlite::toJSON(list(R = as.character(getRversion()), survey = as.character(packageVersion("survey")),
    survival = as.character(packageVersion("survival")), results = out),
    auto_unbox = TRUE, digits = NA, null = "null", na = "null", pretty = TRUE), "\n", sep = "")
