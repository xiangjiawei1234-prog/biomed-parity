args <- commandArgs(trailingOnly = TRUE)
stopifnot(length(args) == 1L)
cases <- jsonlite::read_json(args[[1L]], simplifyVector = FALSE)
suppressPackageStartupMessages(library(prodlim))
suppressPackageStartupMessages(library(survival))
strat <- rms::strat

i <- 0:53
j <- 0:41
development <- data.frame(time = 1.5 + 1.1*i + .04*(i %% 3L), status = ((7L*i + i %/% 3L) %% 3L),
                          marker = i %% 2L, site = (i %/% 4L) %% 2L)
external <- data.frame(time = 1 + j + cos(j)/5, status = ((j + j %/% 4L) %% 3L),
                       marker = (j + 1L) %% 2L, site = (j %/% 3L) %% 2L, z = sin(j/2))
models <- list(marker = Hist(time, status) ~ marker, site = Hist(time, status) ~ site)
times <- c(8.5, 20.5, 33.5)

reference <- function(case) {
    score <- function(train, test) {
        dataset <- external[test, , drop = FALSE]
        hs <- times[times <= max(dataset$time)]
        estimates <- array(NA_real_, dim = c(2L, length(times), 3L))
        if (!length(hs)) return(estimates)
        predictions <- lapply(models, function(formula) {
            model <- prodlim(formula, data = development[train, , drop = FALSE])
            riskRegression::predictRisk(model, newdata = dataset, times = hs, cause = case$cause)
        })
        formula <- if (isTRUE(case$cox)) Hist(time, status) ~ z else Hist(time, status) ~ 1
        if (isTRUE(case$strata)) formula <- update(formula, . ~ . + strat(site))
        invisible(capture.output(ans <- suppressMessages(riskRegression::Score(
            predictions, formula, data = dataset, times = hs, cause = case$cause,
            metrics = c("auc", "brier"), cens.model = if (isTRUE(case$cox)) "cox" else "km",
            summary = "ibs", null.model = FALSE, se.fit = FALSE, conf.int = FALSE,
            split.method = "none", progress.bar = 0
        ))))
        for (k in seq_along(models)) {
            name <- names(models)[k]
            ix_auc <- ans$AUC$score$model == name
            ix_brier <- ans$Brier$score$model == name
            estimates[k, match(ans$AUC$score$times[ix_auc], times), 1] <- ans$AUC$score$AUC[ix_auc]
            estimates[k, match(ans$Brier$score$times[ix_brier], times), 2] <- ans$Brier$score$Brier[ix_brier]
            estimates[k, match(ans$Brier$score$times[ix_brier], times), 3] <- ans$Brier$score$IBS[ix_brier]
        }
        estimates
    }
    set.seed(case$seed)
    tr <- seq_len(nrow(development)); vl <- seq_len(nrow(external))
    draws <- 6L
    train <- lapply(seq_len(draws), function(i) if (case$resample == "validation") tr else sample(tr, replace = TRUE))
    test <- lapply(seq_len(draws), function(i) if (case$resample == "training") vl else sample(vl, replace = TRUE))
    if (isTRUE(case$short_draw)) test[[draws]] <- rep(seq_len(14L), length.out = length(vl))
    point <- score(tr, vl)
    replicate_values <- lapply(seq_len(draws), function(i) score(train[[i]], test[[i]]))
    metrics <- c("auc", "brier", "integrated_brier")
    boxes <- function(values) {
        mat <- simplify2array(values)
        axes <- seq_len(length(dim(mat)) - 1L)
        combine <- function(op) unname(apply(mat, axes, function(v) {
            x <- v[is.finite(v)]
            if (length(x)) op(x) else NA_real_
        }))
        list(estimate = combine(mean), standard_error = combine(sd),
             lower = combine(function(v) quantile(v, .05)), upper = combine(function(v) quantile(v, .95)),
             replicates = values)
    }
    each <- setNames(lapply(seq_along(metrics), function(j) boxes(lapply(replicate_values, function(x) x[,,j]))), metrics)
    paired <- setNames(lapply(seq_along(metrics), function(j) boxes(lapply(replicate_values, function(x) x[2,,j] - x[1,,j]))), metrics)
    list(id = case$id, training_indices = do.call(rbind, train) - 1L,
         validation_indices = do.call(rbind, test) - 1L,
         point = setNames(lapply(seq_along(metrics), function(j) point[,,j]), metrics),
         summaries = each, contrasts = paired)
}

cat(jsonlite::toJSON(list(riskRegression_version = as.character(packageVersion("riskRegression")),
                         time = external$time, status = external$status, z = external$z, horizons = times,
                         development = as.list(development), groups = as.list(external[c("marker", "site")]),
                         cases = lapply(cases, reference)), auto_unbox = TRUE,
                     digits = NA, pretty = TRUE, na = "null"))
