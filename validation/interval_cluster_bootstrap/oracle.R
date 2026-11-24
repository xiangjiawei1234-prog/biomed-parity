# Direct icenReg cluster covariance for unweighted fits and expanded-row
# ic_sp replays for fixed clusters with their original case weights.
suppressPackageStartupMessages(library(icenReg))
args <- commandArgs(trailingOnly = TRUE)
cases <- jsonlite::read_json(args[[1L]])

reference <- function(spec) {
    i <- seq_len(40L)
    group <- ifelse(i == length(i), 15L, (i * 9L) %% 13L + 1L)
    x <- ((i * 7L) %% 13L - 6L) / 4
    z <- as.numeric((i * 5L) %% 11L > 5L)
    time <- exp(1.1 - .36 * x + .22 * z + .16 * sin(group * .8) +
                .48 * (sin(i * 1.7) + cos(i * .93)))
    left <- floor(time * 2) / 2
    right <- left + .5
    right[left >= 4.5] <- Inf
    left[left >= 4.5] <- 4.5
    left[right <= 1.5] <- 0
    exact <- i %% 7L == 0L & left > 0 & left < 4.5
    left[exact] <- right[exact] <- time[exact]
    clusters <- sprintf("site-%02d", group)
    d <- data.frame(left, right, x, z)
    weighted <- isTRUE(spec$weights)
    weights <- if (weighted) ifelse(group == 1L, 0, ifelse(i %% 13L == 0L, 0, .5 + (i %% 7L) / 6)) else rep(1, length(i))
    bounds <- if (is.null(spec$bounds)) c(0, 1) else unlist(spec$bounds)
    level <- if (is.null(spec$confidence_level)) .95 else spec$confidence_level
    levels <- sort(unique(clusters))
    codes <- match(clusters, levels)
    eligible <- which(vapply(seq_along(levels), function(id) any(weights[codes == id] > 0), logical(1)))
    set.seed(spec$seed)
    draws <- t(replicate(spec$bootstrap_samples, sample(eligible, length(eligible), replace = TRUE)))
    if (isTRUE(spec$singular_sample)) draws <- rbind(draws, rep(length(levels), length(eligible)))
    if (weighted) {
        fit <- do.call(ic_sp, list(formula = cbind(left, right) ~ x + z,
                                    data = d, weights = weights, model = spec$model, B = bounds))
        set.seed(spec$seed)
        stock_error <- tryCatch({
            ir_clustBoot(fit, clusters, bs_samples = spec$bootstrap_samples)
            NA_character_
        }, error = conditionMessage)
        stopifnot(grepl("weights improper length", stock_error, fixed = TRUE))
    } else {
        fit <- ic_sp(cbind(left, right) ~ x + z, data = d)
        set.seed(spec$seed)
        ir_clustBoot(fit, clusters, bs_samples = spec$bootstrap_samples)
        stock_error <- NULL
    }

    indices <- split(seq_len(nrow(d)), factor(codes, levels = seq_along(levels)))
    coefs <- t(apply(draws, 1L, function(plan) {
        rows <- unlist(indices[plan], use.names = FALSE)
        rows <- rows[weights[rows] > 0]
        dd <- d[rows, , drop = FALSE]
        if (qr(cbind(1, dd$x, dd$z))$rank < 3L) return(rep(NA_real_, 2L))
        result <- ic_sp(cbind(left, right) ~ x + z, data = dd, weights = weights[rows],
                        model = spec$model, B = bounds)
        unname(coef(result))
    }))
    keep <- complete.cases(coefs)
    replicates <- coefs[keep, , drop = FALSE]
    covariance <- unname(cov(replicates))
    if (!weighted) stopifnot(isTRUE(all.equal(unname(vcov(fit)), covariance, tolerance = 3e-6)))
    estimate <- unname(coef(fit))
    error <- sqrt(diag(covariance))
    stat <- estimate / error
    margin <- qnorm((1 + level) / 2) * error
    list(coefficients = estimate, design = unname(cbind(x,z)), left = left, right = right,
         weights = weights, clusters = clusters, cluster_levels = levels,
         bootstrap_indices = unname(draws - 1L), replicates = replicates,
         failed_replicates = I(which(!keep) - 1L), covariance = covariance,
         standard_error = error, z = stat, pvalue = 2 * pnorm(-abs(stat)),
         lower = estimate - margin, upper = estimate + margin, stock_error = stock_error)
}

out <- setNames(lapply(cases, reference), vapply(cases, function(x) x$id, character(1)))
cat(jsonlite::toJSON(list(R = as.character(getRversion()), icenReg = as.character(packageVersion("icenReg")),
    results = out), auto_unbox = TRUE, digits = NA, pretty = TRUE, na = "null"), "\n", sep = "")
