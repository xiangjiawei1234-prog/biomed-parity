set.seed(46932L)
groups <- 42L
sizes <- rep(12:15, length.out = groups)
site <- rep(seq_len(groups), sizes)
visit <- sequence(sizes)
n <- length(site)
site_risk <- rnorm(groups)
site_x <- .46 * site_risk + rnorm(groups, sd = .42)
site_y <- .29 * site_risk + rnorm(groups, sd = .57)
adjustment <- .14 * site_risk[site] + rnorm(n)
exposure <- site_x[site] + .24 * adjustment + rnorm(n, sd = .79)
arm <- factor(.3 * exposure + .2 * site_risk[site] + rnorm(n) > 0,
              levels = c(FALSE, TRUE), labels = c("control", "active"))
active <- arm == "active"
random_slope <- rnorm(groups, sd = .34)
local_risk <- site_risk[site]
region <- cut(.46 * site_risk + rnorm(groups), c(-Inf, -.55, .55, Inf),
              labels = c("urban", "rural", "regional"))[site]
outcome <- .64 + .35 * exposure + .28 * exposure^2 + .44 * active + .21 * adjustment +
    .23 * (region == "rural") - .19 * (region == "regional") + .38 * local_risk + .24 * exposure * local_risk + site_y[site] + random_slope[site] * exposure + rnorm(n, sd = .65)
missing_y <- runif(n) < plogis(-2.75 + .2 * exposure)
observed_y <- ifelse(missing_y, 0, pmin(outcome, 5))
missing_x <- runif(n) < plogis(-1.56 + .24 * observed_y)
missing_arm <- runif(n) < plogis(-1.64 + .15 * observed_y + .23 * adjustment)
missing_site <- seq_len(groups) %% 5L == 2L
data <- data.frame(outcome, exposure, arm, adjustment, risk = local_risk, region = region, site)
data[missing_y, "outcome"] <- NA
data[missing_x, "exposure"] <- NA
data[missing_arm, "arm"] <- NA
data[missing_site[site], "risk"] <- NA
data[site %% 7L == 0L, "region"] <- NA
level <- c(1L, 1L, 1L, 1L, 2L, 2L, 2L)
formula <- outcome ~ exposure * risk + I(exposure^2) + region + arm + adjustment + (1 + exposure | site)
stopifnot(is.factor(data$region))
missing_region <- is.na(data$region)[!duplicated(site)]
statistics <- function(imp) {
    stopifnot(!anyNA(imp), identical(levels(imp$region), levels(data$region)))
    for (column in names(data)) {
        known <- !is.na(data[[column]])
        stopifnot(all(as.character(imp[[column]][known]) == as.character(data[[column]][known])))
    }
    stopifnot(all(vapply(split(imp$risk, imp$site), function(x) length(unique(x)) == 1L, logical(1))),
              all(vapply(split(imp$region, imp$site), function(x) length(unique(x)) == 1L, logical(1))))
    r <- imp$region[!duplicated(site)]
    risk <- imp$risk[!duplicated(site)]
    x <- as.vector(tapply(imp$exposure, imp$site, mean))
    y <- as.vector(tapply(imp$outcome, imp$site, mean))
    fit <- lme4::lmer(formula, data = imp, control = lme4::lmerControl(check.conv.singular = "ignore"))
    c(sapply(levels(r), function(level) mean(r[missing_region] == level)),
      mean((r[missing_region] == "rural") * risk[missing_region]),
      mean((r[missing_region] == "regional") * x[missing_region]),
      mean((r[missing_region] == "rural") * y[missing_region]),
      mean(risk[missing_site]), mean(risk[missing_site]^2), mean(imp$exposure[missing_x]),
      mean(imp$outcome[missing_y]), lme4::fixef(fit))
}
draws <- 90L
seeds <- c(7619L, 62131L, 9813L, 44851L)
chains <- lapply(seeds, function(seed) {
    set.seed(seed)
    invisible(capture.output(result <- jomo::jomo.lmer(formula, data, level = level, nburn = 4700L,
                                                       nbetween = 85L, nimp = draws, output = 0L)))
    names(result)[names(result) == "clus"] <- "site"
    imputed <- result[result$Imputation > 0L, ]
    parts <- split(imputed[names(data)], imputed$Imputation)
    stopifnot(length(parts) == draws)
    vapply(parts, statistics, numeric(19L))
})
moments <- do.call(cbind, chains)
chain_means <- vapply(chains, rowMeans, numeric(nrow(moments)))
batches <- vapply(split(seq_len(ncol(moments)), rep(seq_len(ncol(moments) / 30L), each = 30L)),
                  function(i) rowMeans(moments[, i]), numeric(nrow(moments)))
mcse <- pmax(apply(batches, 1L, sd) / sqrt(ncol(batches)), apply(chain_means, 1L, sd) / sqrt(ncol(chain_means)))
cat(jsonlite::toJSON(list(R = as.character(getRversion()), jomo = as.character(packageVersion("jomo")),
    lme4 = as.character(packageVersion("lme4")), data = as.list(data), visit = visit, region_levels = levels(region),
    formula = paste(deparse(formula), collapse = " "), draws = ncol(moments), seeds = seeds,
    expected = rowMeans(moments), mcse = mcse, chain_means = t(chain_means)),
    auto_unbox = TRUE, digits = 17, na = "null", null = "null", pretty = TRUE), "\n", sep = "")
