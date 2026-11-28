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
    fitted <- lrm(y ~ rcs(age, 4) + group + noise + aux, data = d, x = TRUE, y = TRUE, gradtol = 1e-9)
    groups <- setNames(fitted$assign, fitted$Design$name)
    forced <- as.integer(unlist(groups[unlist(case$force)], use.names = FALSE)) - fitted$non.slopes
    settings <- list(rule = case$rule %or% "aic", type = case$type %or% "residual",
                     sls = case$sls %or% .05, aics = case$aics %or% 0, force = forced)
    original <- do.call(fastbw, c(list(fit = fitted), settings))
    set.seed(case$resample_seed)
    rows <- t(replicate(case$replicates, sample(n, replace = TRUE))) - 1L
    set.seed(case$resample_seed)
    result <- do.call(validate, c(list(fit = fitted, method = "boot", bw = TRUE, B = case$replicates,
                                      prmodsel = FALSE, conf.int = case$confidence %or% .95,
                                      emax.lim = unlist(case$emax_limits %or% c(0, 1)), gradtol = 1e-9), settings))
    extract <- function(column) as.list(as.numeric(result[, column]))
    list(id = case$id, x = fitted$x, y = I(as.integer(fitted$y)),
         terms = lapply(groups, function(indices) I(indices - 1L - fitted$non.slopes)),
         bootstrap_indices = rows, bootstrap_kept = unname(attr(result, "kept")),
         original_kept = I(original$names.kept), metric_names = as.list(rownames(result)),
         scores = setNames(lapply(colnames(result), extract), colnames(result)))
}

cat(jsonlite::toJSON(list(rms_version = as.character(packageVersion("rms")), cases = lapply(cases, compare)),
                     auto_unbox = TRUE, digits = NA, null = "null", na = "null", pretty = TRUE), "\n", sep = "")
