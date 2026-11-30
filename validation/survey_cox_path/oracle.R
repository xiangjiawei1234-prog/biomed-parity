suppressPackageStartupMessages(library(survey))
Surv <- survival::Surv
strata <- survival::strata
root <- commandArgs(trailingOnly = TRUE)[1L]
if (is.na(root)) stop("supply the validation directory")
read_case <- function(directory, id) {
    cases <- jsonlite::read_json(file.path(root, directory, "expected.json"))$cases
    cases[[which(vapply(cases, function(x) x$id == id, logical(1)))]]
}
vec <- unlist
mat <- function(rows) do.call(rbind, lapply(rows, vec))
control <- survival::coxph.control(eps = 1e-12, toler.chol = 1e-14)

records <- function(input, x) {
    d <- data.frame(start = vec(input$start), stop = vec(input$time), event = vec(input$status), x1 = x[, 1], x2 = x[, 2])
    d$base <- if (is.null(input$model_strata)) "common" else vec(input$model_strata)
    d
}

add_columns <- function(data, prefix, values) {
    names <- paste0(prefix, seq_len(ncol(values)))
    data[names] <- as.data.frame(values)
    list(data = data, formula = reformulate(names))
}

make_paths <- function(stratified) {
    d <- data.frame(start = c(3, 0, 6, 8, 9, -3, 4), stop = c(6, 4, 14, 15, 14, 4, 9),
        x1 = c(-.4, .8, 1.1, -.2, .3, .7, -.6), x2 = c(0, 1, 1, 0, 0, 0, 1), event = 0L,
        path = c("late", "switch", "late", "gap", "switch", "gap", "switch"))
    d$base <- if (stratified) c("A", "B", "A", "B", "B", "A", "A") else "common"
    grid <- c(-3, 0, 3, 4, 6, 7, 8, 9, 10, 14, 17, 6)
    list(data = d, ids = sort(unique(d$path)), time = grid, input = list(start = d$start, stop = d$stop,
         covariates = as.matrix(d[c("x1", "x2")]), path_ids = d$path, times = grid,
         model_strata = if (stratified) d$base else NULL))
}

fit_training <- function(form, data, w, ties, timefix = TRUE) {
    active <- w > 0
    d <- data[active, , drop = FALSE]
    d$w <- w[active] / max(w)
    fit <- survival::coxph(form, data = d, weights = w, ties = ties, robust = FALSE, y = TRUE, model = TRUE,
                           timefix = timefix, control = control)
    list(fit = fit, data = d)
}

hazards <- function(fit, data, paths) {
    profiles <- paths$data
    output <- matrix(0, nrow = length(paths$ids), ncol = length(paths$time))
    coefficients <- coef(fit)
    eta <- drop(as.matrix(data[c("x1", "x2")]) %*% coefficients)
    relative <- exp(drop(as.matrix(profiles[c("x1", "x2")]) %*% coefficients))
    risk <- data$w * exp(eta)
    y <- fit$y
    for (g in unique(profiles$base)) {
        same <- data$base == g
        event <- same & y[, "status"] == 1L
        times <- sort(unique(y[event, "stop"]))
        increments <- vapply(times, function(t) sum(data$w[event & y[, "stop"] == t]) /
            sum(risk[same & y[, "stop"] >= t & y[, "start"] < t]), numeric(1))
        for (row in which(profiles$base == g)) {
            index <- match(profiles$path[row], paths$ids)
            window <- times > profiles$start[row] & times <= profiles$stop[row]
            output[index, ] <- output[index, ] + relative[row] * vapply(paths$time, function(t) {
                sum(increments[window & times <= t])
            }, numeric(1))
        }
    }
    output
}

curve_outputs <- function(hazard, variance) {
    survivor <- exp(-hazard)
    list(cumulative_hazard = unname(hazard), survival = unname(survivor), variance_log_survival = unname(variance),
         standard_errors = unname(survivor * sqrt(variance)))
}

linearized <- function(design, paths, ties, stratified, design_type) {
    w <- weights(design)
    form <- if (stratified) Surv(start, stop, event) ~ x1 + x2 + strata(base) else Surv(start, stop, event) ~ x1 + x2
    data <- model.frame(design)
    if (stratified) data$base <- factor(data$base)
    calculate <- function(weight) {
        fitted <- fit_training(form, data, weight, ties)
        hazards(fitted$fit, fitted$data, paths)
    }
    expected <- calculate(w)
    derivative <- matrix(0, nrow = length(w), ncol = length(expected))
    for (j in which(w > 0)) {
        ratio <- rep(0, length(w)); ratio[j] <- 3e-5
        derivative[j, ] <- as.numeric(calculate(w * (1 + ratio)) - calculate(w * (1 - ratio))) / (6e-5)
    }
    covariance <- if (design_type == "taylor") survey::svyrecvar(derivative, design$cluster, design$strata, design$fpc) else
        survey::twophase2var(derivative, design)
    out <- curve_outputs(expected, matrix(diag(covariance), nrow = length(paths$ids)))
    if (design_type == "taylor") {
        # Contiguous path with a change of baseline stratum, through the public survival interface.
        contiguous <- paths$data[paths$data$path == "switch", ]
        contiguous <- contiguous[order(contiguous$start), ]
        contiguous$base <- factor(contiguous$base, levels = levels(data$base))
        fitted <- fit_training(form, data, w, ties)
        public <- survival::survfit(fitted$fit, contiguous, id = path, stype = 2, ctype = 1, se.fit = FALSE, censor = FALSE)
        out$public_curve <- list(path_id = "switch", time = I(unname(public$time)), survival = I(unname(public$surv)))
    }
    out
}

taylor <- function() {
    id <- "two-stage-domain-strata"
    input <- read_case("survey_cox_counting", id)$input
    d <- records(input, mat(input$covariates))
    d$w <- vec(input$weights)
    unit <- add_columns(d, "unit", mat(input$psu))
    layer <- add_columns(unit$data, "stratum", mat(input$strata))
    fpc <- add_columns(layer$data, "fpc", mat(input$fpc))
    design <- svydesign(ids = unit$formula, strata = layer$formula, fpc = fpc$formula, weights = ~w, data = fpc$data, nest = TRUE)
    design <- design[vec(input$subset), ]
    paths <- make_paths(TRUE)
    list(source_directory = "survey_cox_counting", source_case = id, method = "taylor", intervals = paths$input,
         path_ids = paths$ids, result = linearized(design, paths, input$ties, TRUE, "taylor"))
}

two_phase <- function() {
    id <- "multiple-records-domain"
    input <- read_case("survey_cox_twophase", id)$input
    d <- records(input, mat(input$covariates))
    d$id <- vec(input$unit_index) + 1L
    d$site <- vec(input$phase1_strata)[d$id]
    d$population <- unlist(input$phase1_population)[d$site]
    d$facility <- vec(input$phase2_psu)[d$id]
    d$band <- vec(input$phase2_strata)[d$id]
    d$phase2 <- vec(input$phase2)[d$id]
    d$include <- vec(input$subset)[d$id]
    design <- twophase(list(~id, ~facility + id), strata = list(~site, ~band), fpc = list(~population, NULL),
                       subset = ~phase2, data = d, method = "full")
    design <- design[model.frame(design)$include, ]
    paths <- make_paths(FALSE)
    list(source_directory = "survey_cox_twophase", source_case = id, method = "twophase", intervals = paths$input,
         path_ids = paths$ids, result = linearized(design, paths, input$ties, FALSE, "twophase"))
}

replicated <- function(convention) {
    id <- "counting-domain"
    input <- read_case("survey_cox_replicates", id)
    d <- records(input, mat(input$moderators))
    d$w <- vec(input$design$weights)
    d$base <- factor(d$base)
    raw <- mat(input$design$repweights)
    design <- svrepdesign(data = d, weights = ~w, repweights = raw, type = "other",
                          combined.weights = TRUE, scale = input$design$scale, rscales = vec(input$design$rscales), mse = FALSE)
    design <- design[vec(input$subset), ]
    d <- model.frame(design)
    paths <- make_paths(TRUE)
    form <- Surv(start, stop, event) ~ x1 + x2 + strata(base)
    full <- fit_training(form, d, d$w, input$ties)
    d$start <- full$fit$y[, "start"]
    d$stop <- full$fit$y[, "stop"]
    if (convention == "positive_weights") {
        sampled <- withReplicates(design, function(w, unused) {
            fit <- fit_training(form, d, w, input$ties, timefix = FALSE)
            as.numeric(t(hazards(fit$fit, fit$data, paths)))
        }, return.replicates = TRUE)
        estimate <- sampled$theta
        replicates <- sampled$replicates
        covariance <- attr(estimate, "var")
    } else {
        analysis <- weights(design, type = "analysis")
        slope <- mat(input[[convention]]$replicate_estimates)
        estimate <- as.numeric(t(hazards(full$fit, full$data, paths)))
        replicates <- t(vapply(seq_len(ncol(analysis)), function(i) {
            model <- full$fit
            model$coefficients <- slope[i, ]
            source <- d
            source$w <- analysis[, i] / mean(analysis[, 1L]) + 1e-10
            as.numeric(t(hazards(model, source, paths)))
        }, numeric(length(estimate))))
        covariance <- vcov(design, replicates = replicates, centre = estimate)
    }
    shape <- function(values) matrix(values, nrow = length(paths$ids), byrow = TRUE)
    out <- curve_outputs(shape(estimate), shape(diag(covariance)))
    out$covariance_log_survival <- unname(covariance)
    out$replicate_cumulative_hazard <- lapply(seq_len(nrow(replicates)), function(i) shape(replicates[i, ]))
    list(source_directory = "survey_cox_replicates", source_case = id, method = "replicates", intervals = paths$input,
         convention = convention, path_ids = paths$ids, result = out)
}

out <- list(taylor(), two_phase(), replicated("positive_weights"), replicated("survey_4.5"))
encode <- function(value) jsonlite::toJSON(value, auto_unbox = TRUE, digits = NA, null = "null", na = "null")
cat('{"survey":', encode(as.character(packageVersion("survey"))), ', "survival":',
    encode(as.character(packageVersion("survival"))), ', "cases":[\n',
    paste(vapply(out, encode, character(1)), collapse = ',\n'), '\n]}\n', sep = "")
