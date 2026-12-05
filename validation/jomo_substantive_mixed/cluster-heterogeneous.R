args <- commandArgs(trailingOnly = TRUE)
ordinal_family <- "--ordinal" %in% args
set.seed(if (ordinal_family) 58723L else 43991L)
groups <- 42L
sizes <- rep(12:15, length.out = groups)
site <- rep(seq_len(groups), sizes)
visit <- sequence(sizes)
n <- length(site)
site_risk <- rnorm(groups)
site_x <- .46 * site_risk + rnorm(groups, sd = .42)
site_y <- .27 * site_risk + rnorm(groups, sd = .74)
adjustment <- .14 * site_risk[site] + rnorm(n)
high <- site %% 2L == 0L
exposure <- site_x[site] + .24 * adjustment + rnorm(n, sd = ifelse(high, 1.27, .49))
arm <- factor(.3 * exposure + .2 * site_risk[site] + rnorm(n) > 0,
              levels = c(FALSE, TRUE), labels = c("control", "active"))
active <- arm == "active"
random_slope <- rnorm(groups, sd = .52)
local_risk <- site_risk[site]
outcome <- .64 + .35 * exposure + .18 * exposure^2 + .44 * active + .21 * adjustment +
    .38 * local_risk + .24 * exposure * local_risk + site_y[site] + random_slope[site] * exposure + rnorm(n, sd = .94)
if (ordinal_family) {
    outcome <- cut(outcome, c(-Inf, .15, .95, 1.75, Inf),
                   labels = c("low", "mild", "moderate", "high"), ordered_result = TRUE)
} else {
    outcome <- factor(outcome > 1.2, levels = c(FALSE, TRUE), labels = c("no", "yes"))
}
event_label <- tail(levels(outcome), 1L)
missing_y <- runif(n) < plogis(-2.75 + .2 * exposure)
observed_y <- ifelse(missing_y, 0, outcome == event_label)
missing_x <- runif(n) < plogis(-1.56 + .24 * observed_y)
missing_arm <- runif(n) < plogis(-1.64 + .15 * observed_y + .23 * adjustment)
missing_site <- seq_len(groups) %% 5L == 2L
data <- data.frame(outcome, exposure, arm, adjustment, risk = local_risk, site)
data[missing_y, "outcome"] <- NA
data[missing_x, "exposure"] <- NA
data[missing_arm, "arm"] <- NA
data[missing_site[site], "risk"] <- NA
level <- c(1L, 1L, 1L, 1L, 2L, 2L)
formula <- outcome ~ exposure * risk + I(exposure^2) + arm + adjustment + (1 + exposure | site)
missing_risk <- missing_site[site]
statistics <- function(imp) {
    stopifnot(!anyNA(imp), identical(levels(imp$outcome), levels(data$outcome)),
              all(vapply(split(imp$risk, imp$site), function(x) length(unique(x)) == 1L, logical(1))))
    for (column in names(data)) {
        known <- !is.na(data[[column]])
        stopifnot(all(as.character(imp[[column]][known]) == as.character(data[[column]][known])))
    }
    z <- imp$risk[!duplicated(site)]
    x <- as.vector(tapply(imp$exposure, imp$site, mean))
    event <- imp$outcome == event_label
    y <- as.vector(tapply(event, imp$site, mean))
    t <- imp$arm == "active"
    values <- c(mean(z[missing_site]), mean(z[missing_site]^2), mean((z * x)[missing_site]), mean((z * y)[missing_site]),
      mean(imp$exposure[missing_x]), mean(imp$exposure[missing_x]^2), mean((imp$exposure * imp$risk)[missing_x & missing_risk]),
      mean(t[missing_arm]), mean((t * imp$risk)[missing_arm & missing_risk]), mean(event[missing_y]),
      mean((event * imp$risk)[missing_risk & !missing_y]), mean(imp$exposure[missing_x & high]^2),
      mean(imp$exposure[missing_x & !high]^2))
    if (ordinal_family) {
        values <- c(values, vapply(levels(outcome), function(label) mean(imp$outcome[missing_y] == label), numeric(1L)))
    }
    values
}
long <- "--long" %in% args
draws <- if (long) 150L else 90L
burn <- if (long) 16000L else 4500L
thin <- if (long) 135L else 70L
seeds <- c(7219L, 13283L, 47779L, 8191L)
impute <- if (ordinal_family) jomo::jomo.clmm else jomo::jomo.glmer
sample_parameters <- if (ordinal_family) jomo::jomo.clmm.MCMCchain else jomo::jomo.glmer.MCMCchain
chains <- lapply(seeds, function(seed) {
    set.seed(seed)
    invisible(capture.output(result <- impute(formula, data, level = level, nburn = burn,
                                              nbetween = thin, nimp = draws, meth = "random", output = 0L)))
    names(result)[names(result) == "clus"] <- "site"
    complete <- result[result$Imputation > 0L, ]
    parts <- split(complete[names(data)], complete$Imputation)
    stopifnot(length(parts) == draws)
    prediction <- vapply(parts, statistics, numeric(if (ordinal_family) 17L else 13L))
    if ("--predictions-only" %in% args) return(prediction)
    set.seed(seed + 10000L)
    keep <- burn + seq_len(draws) * thin
    invisible(capture.output(trace <- sample_parameters(formula, data, level = level,
                                                         nburn = max(keep), meth = "random", output = 0L)))
    stopifnot(all(trace$collectvarY == if (ordinal_family) 0 else 1), dim(trace$collectomega)[1] == groups * 3L)
    covariance <- trace$collectcovuY[, , keep]
    rbind(prediction, trace$collectbetaY[1L, , keep], covariance[1L, 1L, ], covariance[1L, 2L, ], covariance[2L, 2L, ])
})
moments <- do.call(cbind, chains)
chain_means <- vapply(chains, rowMeans, numeric(nrow(moments)))
batches <- vapply(split(seq_len(ncol(moments)), rep(seq_len(ncol(moments) / 30L), each = 30L)),
                  function(i) rowMeans(moments[, i]), numeric(nrow(moments)))
mcse <- pmax(apply(batches, 1L, sd) / sqrt(ncol(batches)), apply(chain_means, 1L, sd) / sqrt(ncol(chain_means)))
package <- if (ordinal_family) "ordinal" else "lme4"
cat(jsonlite::toJSON(c(list(R = as.character(getRversion()), jomo = as.character(packageVersion("jomo"))),
    setNames(list(as.character(packageVersion(package))), package), list(data = as.list(data), outcome_labels = levels(outcome),
    formula = paste(deparse(formula), collapse = " "), draws = ncol(moments), seeds = seeds,
    expected = rowMeans(moments), mcse = mcse, chain_means = t(chain_means))),
    auto_unbox = TRUE, digits = 17, na = "null", null = "null", pretty = TRUE), "\n", sep = "")
