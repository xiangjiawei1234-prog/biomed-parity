suppressPackageStartupMessages(library(survey))
Surv <- survival::Surv
strata <- survival::strata

frame <- expand.grid(person = 1:5, clinic = 1:4, site = c("north", "south"), KEEP.OUT.ATTRS = FALSE)
i <- seq_len(nrow(frame))
frame$id <- i
frame$facility <- frame$clinic + 4 * as.integer(frame$site == "south")
frame$population <- ifelse(frame$site == "north", 55L, 60L)
frame$band <- (i + i %/% 6L) %% 3L
frame$start <- (i * 3L) %% 7L
frame$stop <- frame$start + 1 + (i * 2L) %% 11L
frame$event <- as.integer(i %% 5L != 0L)
frame$x1 <- ((13L * i) %% 31L - 15) / 9
frame$x2 <- as.integer(i %% 4L >= 2L)
frame$base <- ifelse(i %% 2L, "A", "B")
frame$include <- i %% 5L != 1L & (frame$site == "north" | frame$clinic != 3L)
profiles <- matrix(c(-.4, 0., .4, 1., 1.2, 0.), ncol = 2L, byrow = TRUE)

summary_curve <- function(time, hazard, variance = NULL) {
    survivor <- exp(-hazard)
    list(time = I(unname(time)), cumulative_hazard = unname(hazard), survival = unname(survivor),
         variance_log_survival = unname(variance),
         standard_errors = if (is.null(variance)) NULL else unname(survivor * sqrt(variance)))
}

compare <- function(id, ties, finite = FALSE, clustered = FALSE, domain = FALSE, counting = FALSE,
                    stratified = FALSE, census = FALSE, repeated = FALSE) {
    d <- frame
    if (counting) {
        d$start <- d$start - 5
        d$stop <- d$stop - 5
        d$start[7L] <- d$start[7L] + 1e-9
    }
    d$selected <- if (census) rep(TRUE, nrow(d)) else if (clustered) d$clinic < 4L & d$person != 3L else i %% 4L != 2L
    sampling_frame <- d
    if (repeated) {
        multiple <- d$id %% 3L != 0L
        split <- ifelse(multiple, (d$start + d$stop) / 2, d$start)
        before <- transform(d, stop = split, event = 0L)
        after <- transform(d, start = split, x1 = x1 + (id %% 5L - 2) / 5)
        d <- rbind(before[multiple, ], after)
    }
    first_stratum <- if (finite) ~site else NULL
    second_stratum <- if (clustered) ~site else ~band
    stage2 <- if (clustered) ~facility + id else ~id
    fpc <- if (finite) list(~population, NULL) else NULL
    design <- twophase(id = list(~id, stage2), strata = list(first_stratum, second_stratum), fpc = fpc,
                       subset = ~selected, data = d, method = "full")
    if (domain) design <- design[d$include[d$selected], ]
    formula <- if (counting) Surv(start, stop, event) ~ x1 + x2 else Surv(stop, event) ~ x1 + x2
    if (stratified) formula <- update(formula, ~. + strata(base))
    w <- weights(design)
    present <- w > 0
    analysis <- model.frame(design)[present, ]
    control <- survival::coxph.control(eps = 1e-12, toler.chol = 1e-14)
    direct <- !(domain && (stratified || counting))
    public_covariance <- NULL
    if (!direct) {
        # In these domains the public fit's residual reconstruction either
        # fails or yields an incorrect coefficient weight derivative.
        analysis$w <- w[present] / mean(w)
        fit <- survival::coxph(formula, data = analysis, weights = w, ties = ties, robust = FALSE, control = control)
        influence <- matrix(0, nrow = length(w), ncol = length(coef(fit)))
        influence[present, ] <- residuals(fit, type = "dfbeta", weighted = TRUE)
        vari <- twophase2var(influence, design)
        naive <- fit$var
        likelihood <- fit$loglik
        if (!stratified) {
            public <- do.call(svycoxph, list(formula, design = design, method = ties))
            public_covariance <- unname(vcov(public))
        }
    } else {
        fit <- do.call(svycoxph, list(formula, design = design, method = ties))
        vari <- vcov(fit)
        naive <- fit$inv.info
        likelihood <- fit$ll
    }
    phase_vars <- attr(vari, "phases")
    sd <- sqrt(diag(vari))
    beta <- coef(fit)
    x <- as.matrix(analysis[c("x1", "x2")])
    groups <- if (stratified) c("A", "B", "A") else NULL
    grid <- c(0, 3, 5, 7, 10, 12, 20) - if (counting) 5 else 0
    independent <- function(weights) {
        source <- analysis
        source$w <- weights
        mod <- survival::coxph(formula, data = source, weights = w, ties = ties, y = TRUE, control = control)
        y <- mod$y
        stop <- y[, if (counting) "stop" else "time"]
        start <- if (counting) y[, "start"] else rep(-Inf, length(stop))
        risk <- weights * exp(drop(x %*% coef(mod)))
        relative <- exp(drop(profiles %*% coef(mod)))
        hazard <- t(vapply(seq_len(nrow(profiles)), function(i) {
            local <- if (stratified) analysis$base == groups[i] else rep(TRUE, nrow(analysis))
            event <- local & y[, "status"] == 1L
            event_times <- sort(unique(stop[event]))
            increments <- vapply(event_times, function(t) sum(weights[event & stop == t]) /
                                     sum(risk[local & stop >= t & start < t]), numeric(1))
            relative[i] * vapply(grid, function(t) sum(increments[event_times <= t]), numeric(1))
        }, numeric(length(grid))))
        list(coefficients = coef(mod), hazard = hazard)
    }
    h <- independent(w[present])$hazard
    delta <- 3e-5
    columns <- ncol(x) + length(h)
    derivative <- matrix(0, nrow = length(w), ncol = columns)
    derivative[present, ] <- t(vapply(seq_len(sum(present)), function(i) {
        shift <- rep(0, sum(present))
        shift[i] <- delta
        high <- independent(w[present] * (1 + shift))
        low <- independent(w[present] * (1 - shift))
        c(high$coefficients - low$coefficients, as.numeric(high$hazard - low$hazard)) / (2 * delta)
    }, numeric(columns)))
    joint_cov <- twophase2var(derivative, design)
    slope_columns <- seq_len(ncol(x))
    curve_columns <- ncol(x) + seq_len(length(h))
    survey <- NULL
    if (!domain && !stratified) {
        p <- as.data.frame(profiles)
        names(p) <- c("x1", "x2")
        survey <- lapply(c(FALSE, TRUE), function(se) {
            curves <- predict(fit, p, se = se, type = "curve")
            cumhaz <- -log(do.call(rbind, lapply(curves, "[[", "surv")))
            variance <- if (se) do.call(rbind, lapply(curves, "[[", "varlog")) else NULL
            summary_curve(curves[[1]]$time, cumhaz, variance)
        })
        names(survey) <- c("point", "variance")
    }
    list(id = id, oracle = if (direct) "svycoxph" else "coxph and twophase2var",
         independent_covariance = unname(joint_cov[slope_columns, slope_columns]),
         public_domain_covariance = public_covariance,
         input = list(time = d$stop, start = if (counting) d$start else NULL, status = d$event,
         covariates = as.matrix(d[c("x1", "x2")]), phase2 = sampling_frame$selected,
         unit_index = if (repeated) d$id - 1L else NULL,
         phase1_population = if (finite) list(north = 55L, south = 60L) else NULL,
         phase1_strata = if (finite) sampling_frame$site else NULL,
         phase2_strata = if (clustered) sampling_frame$site else sampling_frame$band,
         phase2_psu = if (clustered) sampling_frame$facility else NULL,
         model_strata = if (stratified) d$base else NULL,
         subset = if (domain) sampling_frame$include else NULL, ties = ties),
         fit = list(coefficients = unname(beta), covariance = unname(vari),
             phase1_covariance = unname(phase_vars$phase1), phase2_covariance = unname(phase_vars$phase2),
             naive_covariance = unname(naive), standard_errors = unname(sd),
             hazard_ratios = unname(exp(beta)), lower_hazard_ratios = unname(exp(beta - qnorm(.975) * sd)),
             upper_hazard_ratios = unname(exp(beta + qnorm(.975) * sd)), pvalues = unname(2 * pnorm(-abs(beta / sd))),
             log_likelihood = likelihood[2], null_log_likelihood = likelihood[1],
             design_df = degf(design), residual_df = degf(design) + 1L - length(beta)),
         prediction = list(covariates = profiles, model_strata = groups,
             native = summary_curve(grid, h, matrix(diag(joint_cov)[curve_columns], nrow = nrow(profiles))), survey = survey))
}

out <- list(compare("iid-stratified", "efron"),
            compare("finite-crossed-domain", "breslow", finite = TRUE, domain = TRUE, stratified = TRUE),
            compare("clustered-delayed-entry", "efron", finite = TRUE, clustered = TRUE, domain = TRUE, counting = TRUE),
            compare("clustered-full-sample", "efron", finite = TRUE, clustered = TRUE, counting = TRUE),
            compare("second-phase-census", "breslow", finite = TRUE, counting = TRUE, census = TRUE),
            compare("multiple-records", "breslow", finite = TRUE, counting = TRUE, repeated = TRUE),
            compare("multiple-records-domain", "efron", finite = TRUE, clustered = TRUE,
                    domain = TRUE, counting = TRUE, repeated = TRUE))
encode <- function(value) jsonlite::toJSON(value, auto_unbox = TRUE, digits = NA, null = "null", na = "null")
cat('{"survey":', encode(as.character(packageVersion("survey"))), ', "survival":',
    encode(as.character(packageVersion("survival"))), ', "cases":[\n',
    paste(vapply(out, encode, character(1)), collapse = ',\n'), '\n]}\n', sep = "")
