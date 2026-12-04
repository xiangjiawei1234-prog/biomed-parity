set.seed(31483L)
arguments <- commandArgs(trailingOnly = TRUE)
method <- if (length(arguments)) match.arg(arguments[[1L]], c("common", "fixed", "random")) else "common"
groups <- 58L
size <- rep(if (method == "common") 8:11 else 18:21, length.out = groups)
cluster <- rep(seq_len(groups), size)
visit <- sequence(size)
n <- length(cluster)
x <- sin(seq_len(n) * .39)
site_x <- cos(seq_len(groups) * .31)
fixed1 <- cbind(.5 + .43 * x, -.2 - .37 * x)
fixed2 <- cbind(.7 + .48 * site_x, .22 + .34 * site_x, -.12 - .29 * site_x)
site <- matrix(rnorm(groups * 5L), ncol = 5L) %*% rbind(
    c(.8, .31, .65, .48, -.32), c(0, .67, -.25, .25, .31), c(0, 0, .68, .25, -.27),
    c(0, 0, 0, .60, .39), c(0, 0, 0, 0, .72))
noise <- matrix(rnorm(n * 2L), ncol = 2L)
high <- cluster %% 2L == 0L
if (method == "common") {
    residual <- noise %*% chol(matrix(c(.84, .28, .28, 1), 2L))
} else {
    residual <- noise
    residual[high, ] <- noise[high, ] %*% chol(matrix(c(1.55, -.29, -.29, 1), 2L))
    residual[!high, ] <- noise[!high, ] %*% chol(matrix(c(.46, .24, .24, 1), 2L))
}
first <- fixed1 + site[cluster, 1:2] + residual
second <- fixed2 + site[, 3:5]
y1 <- data.frame(marker = first[, 1L],
                 event = factor(first[, 2L] > 0, levels = c(TRUE, FALSE), labels = c("event", "control")))
y2 <- data.frame(site_score = second[, 1L],
                 site_class = factor(max.col(cbind(second[, 2:3], 0), ties.method = "first"),
                                     levels = 1:3, labels = c("A", "B", "baseline")))
missing_site_rows <- seq_len(groups) %in% c(3L, 17L, 39L)
missing_joint <- seq_len(groups) %in% c(31L, 53L)
y1[visit %% 4L == 2L, 1L] <- NA
y1[visit %% 4L == 0L, 2L] <- NA
y1[visit == 5L | (method != "fixed" & (missing_site_rows[cluster] | missing_joint[cluster])), ] <- NA
y2[seq_len(groups) %% 4L == 2L, 1L] <- NA
y2[seq_len(groups) %% 4L == 0L, 2L] <- NA
y2[missing_joint | seq_len(groups) %in% c(5L, 27L, 49L), ] <- NA

draws <- 360L
set.seed(7178L)
invisible(capture.output(completed <- jomo::jomo(
    Y = y1, Y2 = y2[cluster, , drop = FALSE], X = data.frame(intercept = 1, x = x),
    X2 = data.frame(intercept = 1, site_x = site_x[cluster]), clus = data.frame(cluster),
    meth = method, nburn = 3200L, nbetween = 45L, nimp = draws, output = 0L
)))
target_names <- c(names(y1), names(y2))
parts <- split(completed[completed$Imputation > 0L, target_names], completed$Imputation[completed$Imputation > 0L])
stopifnot(length(parts) == draws)
first_row <- match(seq_len(groups), cluster)
missing1 <- is.na(y1)
missing2 <- is.na(y2)
site_row_signal <- rowsum(ifelse(missing1[, 1L], 0, y1$marker - fixed1[, 1L]), cluster) /
    pmax(1, rowsum(as.integer(!missing1[, 1L]), cluster))
cross_marker <- !missing_joint & !missing_site_rows & missing2[, 1L]
cross_observed <- missing_site_rows & !missing2[, 1L]

statistics <- function(completed) {
    stopifnot(!anyNA(completed), identical(completed$site_class, completed$site_class[first_row][cluster]),
              all(completed$site_score == completed$site_score[first_row][cluster]))
    observed <- cbind(y1, y2[cluster, , drop = FALSE])
    for (column in target_names) {
        known <- !is.na(observed[[column]])
        stopifnot(all(completed[[column]][known] == observed[[column]][known]))
    }
    marker <- completed$marker - fixed1[, 1L]
    site_score <- completed$site_score[first_row] - fixed2[, 1L]
    site_a <- completed$site_class[first_row] == "A"
    site_b <- completed$site_class[first_row] == "B"
    event <- completed$event == "event"
    site_marker <- as.numeric(rowsum(marker, cluster)) / size
    summary <- c(mean(marker[missing1[, 1L]]), mean(marker[missing1[, 1L]]^2), mean(event[missing1[, 2L]]),
      mean(site_score[missing2[, 1L]]), mean(site_score[missing2[, 1L]]^2),
      mean(site_a[missing2[, 2L]]), mean(site_b[missing2[, 2L]]),
      mean(site_marker[cross_observed] * site_score[cross_observed]),
      mean(site_row_signal[cross_marker] * site_score[cross_marker]),
      mean(site_marker[missing_joint] * site_score[missing_joint]),
      mean(site_marker[missing_joint] * site_a[missing_joint]))
    if (method != "common") {
        summary <- c(summary, mean(marker[high & visit == 5L]^2), mean(marker[!high & visit == 5L]^2))
    }
    summary
}
moments <- vapply(parts, statistics, numeric(if (method == "common") 11L else 13L))
batches <- vapply(split(seq_len(draws), rep(1:12, each = draws / 12L)),
                  function(indices) rowMeans(moments[, indices]), numeric(nrow(moments)))
reference <- list(R = as.character(getRversion()), jomo = as.character(packageVersion("jomo")),
    draws = draws, cluster = cluster, x = x, site_x = site_x, fixed1 = fixed1[, 1L], fixed2 = fixed2[, 1L],
    level1 = as.list(y1), level2 = as.list(y2), site_row_signal = as.numeric(site_row_signal),
    cross_marker = cross_marker, cross_observed = cross_observed, missing_joint = missing_joint,
    expected = rowMeans(moments), mcse = apply(batches, 1L, sd) / sqrt(ncol(batches)))
if (method != "common") {
    fields <- c("cluster", "x", "fixed1", "level1", "site_row_signal", "cross_marker", "cross_observed",
                "missing_joint", "expected", "mcse")
    reference <- c(reference[fields], list(method = method, high = high, anchor = visit == 5L))
}
cat(jsonlite::toJSON(reference,
    auto_unbox = TRUE, digits = 17, na = "null", null = "null", pretty = TRUE), "\n", sep = "")
