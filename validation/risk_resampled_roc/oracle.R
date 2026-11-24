args <- commandArgs(trailingOnly = TRUE)
if (length(args) != 1L) stop("Usage: Rscript oracle.R cases.json")
cases <- jsonlite::read_json(args[[1L]], simplifyVector = TRUE)
suppressPackageStartupMessages(library(prodlim))
suppressPackageStartupMessages(library(survival))
i <- 0:55
data <- data.frame(time = i + 1, status = ((i * 17) %/% 5) %% 3,
                   group = factor(i %% 3), site = factor((i %/% 3) %% 2), z = cos(i))
forms <- list(group = Hist(time, status) ~ group, site = Hist(time, status) ~ site)
models <- list(group = prodlim(Hist(time, status) ~ group, data = data),
               site = prodlim(Hist(time, status) ~ site, data = data))
breaks <- c(0, .05, .10, .20, .35, .50, .65, 1)
grid <- c(0, .10, .35, .50, .75, 1)
B <- 4L

score_reference <- function(case, method) {
    model <- if (case$censoring == "km") Hist(time, status) ~ 1 else Hist(time, status) ~ z
    suppressMessages(riskRegression::Score(
        models, model, data = data, cause = case$cause, times = case$horizons[[1]],
        split.method = case$split, B = B, M = case$m, seed = case$seed,
        metrics = "auc", plots = "roc", cens.model = case$censoring,
        breaks = breaks, roc.grid = grid, roc.method = method,
        null.model = FALSE, conf.int = FALSE, se.fit = FALSE,
        keep = "splitindex", verbose = 0, progress.bar = NULL
    ))
}

# Derive IPCW from a reverse KM product or an ordinary Cox censoring fit.
# Neither branch reads Score's censoring weights.
weights <- function(case, horizon) {
    if (case$censoring == "km") {
        censor_time <- data$time[data$status == 0]
        factors <- 1 - 1 / vapply(censor_time, function(t) sum(data$time >= t), integer(1))
        survival_at <- function(t, left) {
            rep(prod(factors[if (left) censor_time < t else censor_time <= t]), nrow(data))
        }
    } else {
        fit <- coxph(Surv(time, status == 0) ~ z, data = data)
        baseline <- basehaz(fit, centered = FALSE)
        survival_at <- function(t, left) {
            index <- if (left) baseline$time < t else baseline$time <= t
            hazard <- max(c(0, baseline$hazard[index]))
            exp(-hazard * exp(coef(fit)[[1]] * data$z))
        }
    }
    w <- numeric(nrow(data))
    for (r in seq_len(nrow(data))) {
        if (data$time[r] > horizon) {
            w[r] <- 1 / survival_at(horizon, FALSE)[r]
        } else if (data$status[r] > 0) {
            w[r] <- 1 / survival_at(data$time[r], TRUE)[r]
        }
    }
    w
}

replay <- function(case, risk, method) {
    times <- case$horizons[[1]]
    lapply(risk, function(predictions) {
        lapply(seq_along(times), function(j) {
            t <- times[j]
            w <- weights(case, t)
            held <- !is.na(predictions[, j])
            case_rows <- held & data$time <= t & data$status == case$cause
            control_rows <- held & !case_rows
            rate <- function(rows) {
                vapply(rev(breaks), function(b) sum(w[rows & predictions[, j] >= b]) / sum(w[rows]),
                       numeric(1))
            }
            tpr <- rate(case_rows)
            fpr <- rate(control_rows)
            x <- if (method == "vertical") fpr else tpr
            y <- if (method == "vertical") tpr else fpr
            approx(x, y, xout = grid, ties = median, yleft = 0, yright = 1)$y
        })
    })
}

evaluate <- function(case) {
    score <- score_reference(case, "vertical")
    indices <- lapply(seq_len(B), score$split.method$index)
    times <- case$horizons[[1]]
    risks <- lapply(indices, function(index) {
        splits <- if (case$split == "bootcv") {
            list(list(train = index, held = setdiff(seq_len(nrow(data)), index)))
        } else {
            lapply(unique(index), function(fold) list(train = which(index != fold), held = which(index == fold)))
        }
        lapply(forms, function(formula) {
            risk <- matrix(NA_real_, nrow(data), length(times))
            for (split in splits) {
                fit <- prodlim(formula, data = data[split$train, ])
                risk[split$held, ] <- riskRegression::predictRisk(
                    fit, newdata = data[split$held, ], times = times, cause = case$cause
                )
            }
            risk
        })
    })
    get_exact <- function(method) {
        s <- if (method == "vertical") score else score_reference(case, method)
        frame <- s$ROC$plotframe
        x <- if (method == "vertical") "FPR" else "TPR"
        y <- if (method == "vertical") "TPR" else "FPR"
        lapply(names(models), function(model) {
            lapply(times, function(t) {
                rows <- which(frame$model == model & frame$times == t)
                values <- frame[[y]][rows][order(frame[[x]][rows])]
                list(fixed = I(sort(frame[[x]][rows])), interpolated = I(values))
            })
        })
    }
    format_risk <- function(risk) {
        formatted <- matrix(sprintf("%.17g", risk), nrow(risk))
        formatted[is.na(risk)] <- NA_character_
        formatted
    }
    methods <- c("vertical", "horizontal")
    list(index = lapply(indices, function(x) I(x - 1L)),
         predictions = lapply(risks, function(x) lapply(x, format_risk)),
         interpolated = setNames(lapply(methods, function(method) {
             lapply(risks, replay, case = case, method = method)
         }), methods),
         package_curve = setNames(lapply(methods, get_exact), methods))
}

results <- lapply(seq_len(nrow(cases)), function(k) evaluate(cases[k, ]))
names(results) <- cases$id
cat(jsonlite::toJSON(list(r_version = as.character(getRversion()),
    package_version = as.character(packageVersion("riskRegression")),
    breaks = breaks, grid = grid, results = results), auto_unbox = TRUE,
    digits = NA, pretty = TRUE, na = "null"), "\n", sep = "")
