# Run the public rms procedure and preserve its actual bootstrap row indices.
args <- commandArgs(trailingOnly = TRUE)
if (length(args) != 1L) stop("usage: Rscript oracle.R cases.json")
suppressPackageStartupMessages(library(rms))
cases <- jsonlite::fromJSON(args[1], simplifyVector = FALSE)
`%or%` <- function(x, default) if (is.null(x)) default else x
RNGkind("Mersenne-Twister", "Inversion", "Rejection")

compare <- function(case) {
    n <- 112L
    set.seed(case$data_seed)
    d <- data.frame(age = rnorm(n), aux = rnorm(n), noise = rnorm(n),
                    group = factor(sample(c("A", "B", "C"), n, TRUE)))
    probability <- plogis(-0.35 + case$signal * d$age + case$category_signal * (d$group == "C"))
    d$y <- rbinom(n, 1, probability)
    cluster <- if (isTRUE(case$clustered)) rep(seq_len(28), rep(c(2, 6, 3, 5), 7)) else NULL
    frequency <- if (isTRUE(case$weighted)) rep(c(1, 1, 2, 3), length.out = n) else rep(1, n)
    index <- rep(seq_len(n), frequency)
    d <- d[index, ]
    fitted <- lrm(y ~ rcs(age, 4) + group + noise + aux, data = d, x = TRUE, y = TRUE, gradtol = 1e-9)
    groups <- setNames(fitted$assign, fitted$Design$name)
    forced <- as.integer(unlist(groups[unlist(case$force)], use.names = FALSE)) - fitted$non.slopes
    settings <- list(rule = case$rule %or% "aic", type = case$type %or% "residual",
                     sls = case$sls %or% .05, aics = case$aics %or% 0, force = forced)
    original <- do.call(fastbw, c(list(fit = fitted), settings))
    set.seed(case$resample_seed)
    units <- if (is.null(cluster)) n else length(unique(cluster))
    method <- case$method %or% "boot"
    order <- rows <- NULL
    if (method == "crossvalidation") order <- sample(n) - 1L else
        rows <- t(replicate(case$replicates, sample(units, replace = method != "randomization"))) - 1L
    extra <- if (is.null(cluster)) list() else list(cluster = cluster[index])
    set.seed(case$resample_seed)
    result <- do.call(validate, c(list(fit = fitted, method = method, bw = TRUE, B = case$replicates,
                                      prmodsel = FALSE, conf.int = case$confidence %or% .95,
                                      emax.lim = unlist(case$emax_limits %or% c(0, 1)), gradtol = 1e-9), settings, extra))
    extract <- function(column) as.list(as.numeric(result[, column]))
    first <- !duplicated(index)
    list(id = case$id, x = fitted$x[first, ], y = I(as.integer(fitted$y[first])),
         cluster = cluster, weights = if (isTRUE(case$weighted)) frequency else NULL,
         terms = lapply(groups, function(indices) I(indices - 1L - fitted$non.slopes)),
         fold_order = order, bootstrap_indices = rows, bootstrap_kept = unname(attr(result, "kept")),
         original_kept = I(original$names.kept), metric_names = as.list(rownames(result)),
         scores = setNames(lapply(colnames(result), extract), colnames(result)))
}

cat(jsonlite::toJSON(list(rms_version = as.character(packageVersion("rms")), cases = lapply(cases, compare)),
                     auto_unbox = TRUE, digits = NA, null = "null", na = "null", pretty = TRUE), "\n", sep = "")
