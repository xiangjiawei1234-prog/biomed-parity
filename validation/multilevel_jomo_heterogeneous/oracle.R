set.seed(6327L)
size <- rep(22:25, 5)
cluster <- rep(seq_along(size), size)
visit <- sequence(size)
n <- length(cluster)
high <- cluster %% 2L == 0L
x <- sin(seq_len(n) * .37)
fixed <- cbind(.65 + .47 * x, -.3 + .22 * x, -.13 + .5 * x)
group <- matrix(rnorm(length(size) * 3L), ncol = 3L) %*%
    rbind(c(.63, .28, .25), c(0, .5, -.16), c(0, 0, .37))
low_cov <- matrix(c(.52, .24, .2,  .24, .64, -.13,  .2, -.13, 1), 3L)
high_cov <- matrix(c(1.7, -.25, -.38,  -.25, 1.12, .34,  -.38, .34, 1), 3L)
residual <- matrix(rnorm(n * 3L), ncol = 3L)
residual[high, ] <- residual[high, ] %*% chol(high_cov)
residual[!high, ] <- residual[!high, ] %*% chol(low_cov)
latent <- fixed + group[cluster, ] + residual
y <- data.frame(marker_a = latent[, 1L], marker_b = latent[, 2L],
                event = factor(latent[, 3L] > 0, levels = c(TRUE, FALSE), labels = c("event", "reference")))
anchor <- visit %in% c(5L, 13L, 22L)
y[anchor | visit %% 7L == 1L, 1L] <- NA
y[anchor | visit %% 7L == 2L, 2L] <- NA
y[anchor | visit %% 7L == 3L, 3L] <- NA
arguments <- commandArgs(trailingOnly = TRUE)
continuous_only <- "--continuous" %in% arguments
if (continuous_only) y <- y[, 1:2]
missing <- is.na(y)

predictive_stats <- function(completed) {
    continuous <- as.matrix(completed[, 1:2]) - fixed[, 1:2]
    if (continuous_only) {
        summarize <- function(mask) {
            values <- continuous[mask & anchor, ]
            c(colMeans(values), colMeans(values ^ 2), mean(values[, 1L] * values[, 2L]))
        }
        return(c(summarize(!high), summarize(high)))
    }
    signal <- cbind(continuous, completed$event == "event")
    summarize <- function(mask) {
        wanted <- mask & anchor
        matched <- mask & missing[, 1L] & !missing[, 3L]
        c(colMeans(signal[wanted, ]), colMeans(continuous[wanted, ]^2),
          mean(continuous[wanted, 1L] * continuous[wanted, 2L]),
          mean(continuous[matched, 1L] * signal[matched, 3L]))
    }
    c(summarize(!high), summarize(high))
}

run <- function(method, seed) {
    draws <- 240L
    set.seed(seed)
    invisible(capture.output(imputed <- jomo::jomo(Y = y, X = data.frame(intercept = 1, x = x),
        clus = data.frame(cluster), meth = method, a = if (continuous_only && method == "random") ncol(y) + 50 else NULL,
        nburn = 2700L, nbetween = 45L, nimp = draws, output = 0L)))
    chunks <- split(imputed[imputed$Imputation > 0, names(y)], imputed$Imputation[imputed$Imputation > 0])
    stopifnot(length(chunks) == draws)
    moments <- vapply(chunks, function(completed) {
        stopifnot(!anyNA(completed), all(vapply(names(y), function(column) {
            known <- !is.na(y[[column]])
            all(completed[[column]][known] == y[[column]][known])
        }, logical(1))))
        predictive_stats(completed)
    }, numeric(if (continuous_only) 10L else 14L))
    batches <- vapply(split(seq_len(draws), rep(seq_len(12L), each = draws / 12L)),
                      function(i) rowMeans(moments[, i]), numeric(nrow(moments)))
    list(draws = draws, expected = rowMeans(moments), mcse = apply(batches, 1L, sd) / sqrt(ncol(batches)))
}

result <- list(R = as.character(getRversion()), jomo = as.character(packageVersion("jomo")))
if (!"--moments-only" %in% arguments) {
    result <- c(result, list(cluster = cluster, x = x, fixed = fixed[, 1:2], high = high, anchor = anchor, y = as.list(y)))
}
result$fixed_covariance <- run("fixed", 717L)
result$random_covariance <- run("random", 718L)
if (continuous_only) result$common_covariance <- run("common", 719L)
cat(jsonlite::toJSON(result, auto_unbox = TRUE, digits = 17, na = "null", null = "null", pretty = TRUE),
    "\n", sep = "")
