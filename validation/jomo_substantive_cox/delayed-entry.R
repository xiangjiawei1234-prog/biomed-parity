set.seed(55317L)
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
event_times <- time[event == 1L]
eligible <- outer(event_times, entry, `>`) & outer(event_times, time, `<=`)
risk_log_totals <- function(score) {
    shift <- max(score)
    log(drop(eligible %*% exp(score - shift))) + shift
}
fit <- function(data) coxph(formula, data = data, ties = "breslow")
seeds <- c(1769L, 3631L, 5317L, 1631L)
draws <- 100L
burn <- 600L
thin <- 18L
initial <- coef(fit(data))
chains <- lapply(seeds, function(seed) {
    set.seed(seed)
    complete <- data
    complete$exposure[missing] <- mean(exposure[!missing])
    beta <- initial
    variance <- 1
    moments <- matrix(NA_real_, 9L, draws)
    for (iteration in seq_len(burn + draws * thin)) {
        x <- complete$exposure
        location <- rnorm(1L, mean(x), sqrt(variance / n))
        variance <- (1 + sum((x - location)^2)) / rchisq(1L, n - 1L)
        score <- beta[1L] * x + beta[2L] * x^2
        totals <- risk_log_totals(score)
        for (row in which(missing)) {
            candidate <- rnorm(1L, location, sqrt(variance))
            proposed_score <- score
            proposed_score[row] <- beta[1L] * candidate + beta[2L] * candidate^2
            proposed_totals <- risk_log_totals(proposed_score)
            log_ratio <- event[row] * (proposed_score[row] - score[row]) - sum(proposed_totals - totals)
            if (log(runif(1L)) < log_ratio) {
                x[row] <- candidate
                score <- proposed_score
                totals <- proposed_totals
            }
        }
        complete$exposure <- x
        model <- fit(complete)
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
cat(jsonlite::toJSON(list(R = as.character(getRversion()), survival = as.character(packageVersion("survival")),
    data = data, draws = ncol(moments), seeds = seeds, expected = rowMeans(moments), mcse = mcse,
    chain_means = t(chain_means)), dataframe = "columns", auto_unbox = TRUE, digits = 17, na = "null"), "\n", sep = "")
