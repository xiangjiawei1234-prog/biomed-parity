suppressPackageStartupMessages(library(prodlim))
suppressPackageStartupMessages(library(survival))
strat <- rms::strat

i <- 0:59
cohort <- data.frame(time = 1.5 + i + .12*cos(i/3), status = (7L*i + i %/% 3L) %% 3L,
                     marker = i %% 2L, site = (i %/% 4L) %% 2L, z = sin(i / 5) + .14*cos(i/4))
horizons <- c(9.5, 24.5, 43.5)
models <- list(marker = Hist(time, status) ~ marker, site = Hist(time, status) ~ site)
metrics <- c("auc", "brier", "integrated_brier")

compare <- function(id, cause, cox, short, seed) {
    scores <- function(fitted, index) {
        test <- cohort[index, , drop = FALSE]
        supported <- horizons[horizons <= max(test$time)]
        output <- array(NA_real_, dim = c(length(models), length(horizons), length(metrics)))
        if (!length(supported)) return(output)
        risk <- setNames(lapply(names(models), function(name) {
            model <- fitted$models[[name]]
            predicted <- riskRegression::predictRisk(model, newdata = test, times = supported, cause = cause)
            for (group in unique(test[[name]])) {
                rows <- which(test[[name]] == group)
                last <- max(fitted$data$time[fitted$data[[name]] == group])
                tail <- which(supported > last)
                if (length(tail)) {
                    value <- riskRegression::predictRisk(model, newdata = test[rows[1L], , drop = FALSE],
                                                         times = last, cause = cause)
                    predicted[rows, tail] <- as.numeric(value)
                }
            }
            predicted
        }), names(models))
        formula <- if (cox) Hist(time, status) ~ z + strat(site) else Hist(time, status) ~ 1
        invisible(capture.output(scored <- suppressMessages(riskRegression::Score(
            risk, formula, data = test, cause = cause, times = supported, summary = "ibs",
            metrics = c("auc", "brier"), cens.model = if (cox) "cox" else "km", null.model = FALSE,
            conf.int = FALSE, se.fit = FALSE, split.method = "none", progress.bar = 0
        ))))
        for (k in seq_along(models)) {
            select_auc <- scored$AUC$score$model == names(models)[k]
            select_brier <- scored$Brier$score$model == names(models)[k]
            where <- match(scored$Brier$score$times[select_brier], horizons)
            output[k, match(scored$AUC$score$times[select_auc], horizons), 1L] <- scored$AUC$score$AUC[select_auc]
            output[k, where, 2L] <- scored$Brier$score$Brier[select_brier]
            output[k, where, 3L] <- scored$Brier$score$IBS[select_brier]
        }
        output
    }
    all <- seq_len(nrow(cohort))
    train <- function(index) {
        data <- cohort[index, , drop = FALSE]
        list(data = data, models = lapply(models, prodlim, data = data))
    }
    set.seed(seed)
    indices <- c(list(all), replicate(8L, sample(all, replace = TRUE), simplify = FALSE))
    if (short) indices[[length(indices)]] <- rep(seq_len(16L), length.out = length(all))
    point <- scores(train(all), all)
    fitted <- lapply(indices, train)
    apparent <- Map(scores, fitted, indices)
    original <- lapply(fitted, scores, index = all)
    summary <- function(values) {
        draws <- simplify2array(values)
        axes <- seq_len(length(dim(draws)) - 1L)
        scalar <- function(op) apply(draws, axes, function(x) {
            finite <- x[is.finite(x)]
            if (length(finite)) op(finite) else NA_real_
        })
        flat <- do.call(rbind, lapply(values, function(x) as.numeric(t(x))))
        complete <- complete.cases(flat)
        list(estimate = scalar(mean), standard_error = scalar(sd), lower = scalar(function(x) quantile(x, .05)),
             upper = scalar(function(x) quantile(x, .95)), replicates = values, valid = complete,
             covariance = unname(cov(flat[complete, , drop = FALSE])))
    }
    combine <- function(transform = identity) {
        setNames(lapply(seq_along(metrics), function(j) {
            a <- lapply(apparent, function(x) transform(x[, , j]))
            b <- lapply(original, function(x) transform(x[, , j]))
            optimism <- summary(Map(`-`, a, b))
            list(apparent = summary(a), original = summary(b), optimism = optimism,
                 optimism_corrected = transform(point[, , j]) - optimism$estimate)
        }), metrics)
    }
    list(id = id, cox = cox, cause = cause, short = short, train_indices = do.call(rbind, indices) - 1L,
         point = setNames(lapply(seq_along(metrics), function(j) point[, , j]), metrics),
         summaries = combine(), contrasts = combine(function(x) x[2, ] - x[1, ]))
}

out <- list(compare("km-short", 1L, FALSE, TRUE, 273L), compare("stratified-cox", 2L, TRUE, FALSE, 405L))
encode <- function(value) jsonlite::toJSON(value, auto_unbox = TRUE, digits = NA, null = "null", na = "null")
cat('{"riskRegression":', encode(as.character(packageVersion("riskRegression"))), ', "cohort":', encode(as.list(cohort)),
    ', "horizons":', encode(horizons), ', "cases":[\n', paste(vapply(out, encode, character(1)), collapse = ',\n'), '\n]}\n', sep = "")
