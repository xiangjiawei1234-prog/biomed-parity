set.seed(55317L)
args <- commandArgs(trailingOnly = TRUE)
paths <- "--paths" %in% args
ties <- if ("--efron" %in% args) "efron" else "breslow"
n <- 112L
exposure <- rnorm(n)
entry <- sample(0:7, n, replace = TRUE) / 2
failure <- rexp(n, .20 * exp(.42 * exposure + .28 * exposure^2))
censoring <- rexp(n, .12)
time <- entry + ceiling(2 * pmin(failure, censoring)) / 2
event <- as.integer(failure <= censoring)
missing <- runif(n) < plogis(-1.55 + .42 * event + .14 * entry)
exposure[missing] <- NA_real_
data <- data.frame(entry, time, event, exposure)

library(survival)
formula <- Surv(entry, time, event) ~ exposure + I(exposure^2)
records <- transform(data, unit = seq_len(n))
if (paths) {
    has_change <- (time - entry >= 1.5) & (records$unit %% 4L != 0L)
    midpoint <- entry + floor(time - entry) / 2
    early <- records[has_change, ]
    early$time <- midpoint[has_change] - .5 * ((time - entry >= 2.5 & records$unit %% 6L == 0L)[has_change])
    early$event <- 0L
    early$active <- 0L
    records$entry[has_change] <- midpoint[has_change]
    records$active <- as.integer(has_change | records$unit %% 5L == 1L)
    records <- rbind(early, records)
    formula <- update(formula, . ~ . + active + exposure:active)
}
score_at <- function(exposure, beta, rows) {
    score <- beta[1L] * exposure + beta[2L] * exposure^2
    if (paths) score <- score + records$active[rows] * (beta[3L] + beta[4L] * exposure)
    score
}
record_rows <- seq_len(nrow(records))
unit_rows <- split(record_rows, records$unit)
event_times <- records$time[records$event == 1L]
eligible <- outer(event_times, records$entry, `>`) & outer(event_times, records$time, `<=`)
if (ties == "efron") {
    fractions <- ave(seq_along(event_times), event_times, FUN = function(events) (seq_along(events) - 1) / length(events))
    tied <- outer(event_times, records$time, `==`) &
        matrix(records$event == 1L, nrow = length(event_times), ncol = nrow(records), byrow = TRUE)
    eligible <- eligible - fractions * tied
}
risk_log_totals <- function(score) {
    shift <- max(score)
    log(drop(eligible %*% exp(score - shift))) + shift
}
fit <- function(values) {
    model_data <- records
    model_data$exposure <- values[records$unit]
    coxph(formula, data = model_data, ties = ties)
}
seeds <- c(1769L, 3631L, 5317L, 1631L)
draws <- 100L
burn <- 600L
thin <- 18L
initial <- coef(fit(exposure))
chains <- lapply(seeds, function(seed) {
    set.seed(seed)
    x <- exposure
    x[missing] <- mean(exposure[!missing])
    beta <- initial
    variance <- 1
    moments <- matrix(NA_real_, 7L + length(initial), draws)
    for (iteration in seq_len(burn + draws * thin)) {
        location <- rnorm(1L, mean(x), sqrt(variance / n))
        variance <- (1 + sum((x - location)^2)) / rchisq(1L, n - 1L)
        score <- score_at(x[records$unit], beta, record_rows)
        totals <- risk_log_totals(score)
        for (unit in which(missing)) {
            candidate <- rnorm(1L, location, sqrt(variance))
            rows <- unit_rows[[unit]]
            proposed_score <- score
            proposed_score[rows] <- score_at(candidate, beta, rows)
            proposed_totals <- risk_log_totals(proposed_score)
            log_ratio <- sum(records$event[rows] * (proposed_score[rows] - score[rows])) - sum(proposed_totals - totals)
            if (log(runif(1L)) < log_ratio) {
                x[unit] <- candidate
                score <- proposed_score
                totals <- proposed_totals
            }
        }
        model <- fit(x)
        beta <- coef(model)
        step <- iteration - burn
        if (step > 0L && step %% thin == 0L) {
            moments[, step / thin] <- c(mean(x[missing]), mean(x[missing]^2), mean((x * event)[missing]),
                mean((x * entry)[missing]), mean(x[missing & entry >= 2]), mean(x[missing & entry < 2]),
                beta, tail(model$loglik, 1L))
        }
    }
    moments
})
moments <- do.call(cbind, chains)
chain_means <- vapply(chains, rowMeans, numeric(nrow(moments)))
batches <- vapply(split(seq_len(ncol(moments)), rep(seq_len(ncol(moments) / 20L), each = 20L)),
                  function(i) rowMeans(moments[, i]), numeric(nrow(moments)))
mcse <- pmax(apply(batches, 1L, sd) / sqrt(ncol(batches)), apply(chain_means, 1L, sd) / sqrt(ncol(chain_means)))
output <- list(R = as.character(getRversion()), survival = as.character(packageVersion("survival")),
    data = data, draws = ncol(moments), seeds = seeds, expected = rowMeans(moments), mcse = mcse,
    chain_means = t(chain_means))
if (paths) output$records <- records[c("unit", "entry", "time", "event", "active")]
if (ties == "efron") output$ties <- ties
cat(jsonlite::toJSON(output, dataframe = "columns", auto_unbox = TRUE, digits = 17, na = "null"), "\n", sep = "")
