# Public Score::AUC ROC coordinates and independently perturbed IPCW weights.
suppressPackageStartupMessages(library(riskRegression))
suppressPackageStartupMessages(library(survival))
suppressPackageStartupMessages(library(prodlim))
args <- commandArgs(trailingOnly = TRUE)
cases <- jsonlite::read_json(args[[1L]])
num <- function(x) as.numeric(unlist(x))

reference <- function(case) {
    times <- num(case$horizons)
    data <- data.frame(time = num(case$time), status = as.integer(num(case$status)))
    n <- nrow(data)
    covariates <- !is.null(case$covariates)
    if (covariates) data$z <- num(case$covariates)
    i <- seq_len(n)
    predictions <- lapply(seq_len(case$models), function(m) {
        outer(i, seq_along(times), function(row, horizon) {
            ((row * (m + 2L) + 2L * horizon) %% 14L + horizon + m) / 20
        })
    })
    names(predictions) <- paste0("model", seq_along(predictions))
    rhs <- if (covariates) "z" else "1"
    response <- if (max(data$status) > 1) "Hist(time, status)" else "Surv(time, status)"
    formula <- stats::as.formula(paste(response, "~", rhs))
    breaks <- if (is.null(case$thresholds)) NULL else num(case$thresholds)
    cuts <- num(case$cutpoints)
    call <- riskRegression::Score(
        predictions, formula, data = data, cause = case$cause, times = times,
        metrics = "auc", plots = "ROC", breaks = breaks, cutpoints = cuts,
        null.model = FALSE, se.fit = FALSE, conf.int = FALSE, contrasts = FALSE,
        cens.model = if (covariates) "cox" else "km", verbose = 0
    )
    weights_at <- function(weights, horizon) {
        before <- data$time <= horizon
        event <- data$status > 0
        known <- !before | event
        values <- numeric(n)
        if (covariates) {
            fit <- coxph(Surv(time, status == 0L) ~ z, data = data, weights = weights, ties = "efron")
            h <- basehaz(fit, centered = FALSE)
            inclusive <- findInterval(rep(horizon, n), h$time)
            exclusive <- findInterval(data$time, h$time, left.open = TRUE)
            cumulative <- c(0, h$hazard)[1L + ifelse(before, exclusive, inclusive)]
            values[known] <- exp(cumulative[known] * exp(coef(fit) * data$z[known]))
        } else {
            censor_times <- sort(unique(data$time[data$status == 0]))
            at_risk <- vapply(censor_times, function(t) {
                sum(weights[data$time > t | (data$time == t & data$status == 0)])
            }, numeric(1))
            censor_mass <- vapply(censor_times, function(t) {
                sum(weights[data$time == t & data$status == 0])
            }, numeric(1))
            g <- c(1, cumprod(1 - censor_mass / at_risk))
            included <- ifelse(before,
                findInterval(data$time, censor_times, left.open = TRUE),
                findInterval(rep(horizon, n), censor_times)
            )
            values[known] <- 1 / g[included[known] + 1L]
        }
        values
    }
    measure <- function(weights, censor, horizon, prediction, legacy) {
        cases <- data$time <= horizon & data$status == case$cause
        case_weights <- weights * censor * cases
        control_weights <- weights * censor * !cases
        scores <- lapply(cuts, function(cut) {
            positive <- prediction > cut
            tp <- sum(case_weights[positive])
            fp <- sum(control_weights[positive])
            tn <- sum(control_weights[!positive])
            npv_denominator <- if (legacy) sum(weights) - tp - fp else
                sum((case_weights + control_weights)[!positive])
            tolerance <- 8 * .Machine$double.eps * sum(weights)
            c(tp / sum(case_weights), tn / sum(control_weights), tp / (tp + fp),
              if (npv_denominator > tolerance) tn / npv_denominator else NaN)
        })
        do.call(rbind, scores)
    }
    fit_model <- function(m) {
        fit_horizon <- function(j) {
            horizon <- times[j]
            prediction <- predictions[[m]][, j]
            weights <- rep(1, n)
            baseline <- weights_at(weights, horizon)
            ci <- function(legacy) {
                point <- measure(weights, baseline, horizon, prediction, legacy)
                difference <- function(k) {
                    eps <- 2e-5
                    move <- weights
                    move[k] <- weights[k] + eps
                    plus <- measure(move, weights_at(move, horizon), horizon, prediction, legacy)
                    move[k] <- weights[k] - eps
                    minus <- measure(move, weights_at(move, horizon), horizon, prediction, legacy)
                    (plus - minus) * (n / (2 * eps))
                }
                empirical <- lapply(seq_len(n), difference)
                iid <- array(unlist(empirical), c(length(cuts), 4L, n))
                se <- apply(iid, c(1L, 2L), sd) / sqrt(n)
                list(estimate = point, standard_error = se, influence = lapply(seq_len(4L), function(metric) iid[, metric, ]))
            }
            coordinates <- call$ROC$plotframe
            roi <- coordinates[coordinates$model == names(predictions)[m] & coordinates$times == horizon]
            curve <- as.matrix(roi[, c("risk", "TPR", "FPR")])
            if (!is.null(breaks)) {
                # Score's public apparent-performance branch always returns all
                # thresholds. Apply its ROC-grid lookup convention to those rows.
                indexes <- prodlim::sindex(curve[, 1], breaks, comp = "greater", strict = FALSE)
                curve <- cbind(breaks, rbind(c(0, 0), curve[, -1, drop = FALSE])[indexes + 1L, ])
            }
            op <- call$AUC$cutpoints[call$AUC$cutpoints$model == names(predictions)[m] & call$AUC$cutpoints$times == horizon]
            scores <- call$AUC$score[call$AUC$score$model == names(predictions)[m] & call$AUC$score$times == horizon]
            list(
                roc = curve,
                auc = as.numeric(scores$AUC),
                published = as.matrix(op[, c("risk", "TPR", "FPR", "PPV", "NPV")]),
                weighted = ci(FALSE), riskregression = ci(TRUE)
            )
        }
        lapply(seq_along(times), fit_horizon)
    }
    list(risks = unname(predictions), outputs = lapply(seq_along(predictions), fit_model))
}
results <- setNames(lapply(cases, reference), vapply(cases, function(x) x$id, character(1)))
output <- list(R = as.character(getRversion()), riskRegression = as.character(packageVersion("riskRegression")),
               results = results)
cat(jsonlite::toJSON(output, auto_unbox = TRUE, digits = NA, pretty = TRUE, na = "null"), "\n", sep = "")
