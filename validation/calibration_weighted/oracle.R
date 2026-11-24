args <- commandArgs(trailingOnly = TRUE)
if (length(args) != 1L) stop("Usage: Rscript oracle.R cases.json")
cases <- jsonlite::fromJSON(args[[1L]], simplifyDataFrame = FALSE)

fit_binomial <- function(x, y, weights) {
    positive <- weights > 0
    if (length(unique(y[positive])) < 2L) return(NULL)
    # Quasibinomial uses the same logit score equations and admits fractional case weights.
    fit <- glm.fit(cbind(1, x)[positive, , drop = FALSE], y[positive],
        weights = weights[positive], family = quasibinomial(),
        control = glm.control(epsilon = 1e-13, maxit = 100L))
    if (!fit$converged || any(!is.finite(fit$coefficients))) return(NULL)
    fit$coefficients
}

measure <- function(y, lp, weights, limits, apparent) {
    positive <- weights > 0
    y <- y[positive]
    lp <- lp[positive]
    w <- weights[positive]
    total <- sum(w)
    loss <- function(z) -2 * sum(w * dbinom(y, size = 1, prob = plogis(z), log = TRUE))
    raw <- plogis(lp)
    null <- loss(rep(qlogis(weighted.mean(y, w)), length(y)))
    if (apparent) {
        coefs <- c(0, 1)
        emax <- 0
    } else {
        coefs <- fit_binomial(cbind(lp), y, w)
        if (is.null(coefs)) return(NULL)
        grid <- seq(limits[1L], limits[2L], by = 0.0005)
        emax <- max(abs(grid - plogis(coefs[1L] + coefs[2L] * qlogis(grid))), na.rm = TRUE)
    }
    calibrated <- coefs[1L] + coefs[2L] * lp
    deviance <- loss(calibrated)
    lr <- null - deviance
    d <- (lr - 1) / total
    u <- if (apparent) -2 / total else (loss(pmin(40, pmax(-40, lp))) - deviance - 2) / total

    contrasts <- outer(calibrated[y == 1], calibrated[y == 0], "-")
    pair_weights <- outer(w[y == 1], w[y == 0])
    concordance <- sum(pair_weights * ((contrasts > 0) + 0.5 * (contrasts == 0))) / sum(pair_weights)
    all_pair_weights <- outer(w, w)
    pairs <- lower.tri(all_pair_weights)
    gini <- function(z) {
        sum(abs(outer(z, z, "-"))[pairs] * all_pair_weights[pairs]) / sum(all_pair_weights[pairs])
    }
    c(
        Dxy = 2 * concordance - 1, R2 = expm1(-lr / total) / expm1(-null / total),
        Intercept = coefs[1L], Slope = coefs[2L], Emax = emax, D = d, U = u, Q = d - u,
        B = weighted.mean((y - raw)^2, w), g = gini(calibrated), gp = gini(plogis(calibrated))
    )
}

fit_case <- function(case) {
    x <- as.matrix(case$x)
    y <- case$y
    w <- case$weights
    limits <- case$emax_limits
    design <- cbind(1, x)
    original <- measure(y, drop(design %*% fit_binomial(x, y, w)), w, limits, TRUE)
    test_draw <- function(draw) {
        coefs <- fit_binomial(x[draw, , drop = FALSE], y[draw], w[draw])
        if (is.null(coefs)) return(NULL)
        lp <- drop(design %*% coefs)
        test <- measure(y, lp, w, limits, FALSE)
        if (is.null(test)) return(NULL)
        list(training = measure(y[draw], lp[draw], w[draw], limits, TRUE), test = test)
    }
    measures <- lapply(seq_len(nrow(case$bootstrap_indices)), function(i) {
        test_draw(case$bootstrap_indices[i, ] + 1L)
    })
    failed <- vapply(measures, is.null, logical(1))
    training <- do.call(rbind, lapply(measures[!failed], `[[`, "training"))
    test <- do.call(rbind, lapply(measures[!failed], `[[`, "test"))
    optimism <- colMeans(training) - colMeans(test)
    corrected <- original - optimism
    contrast <- training - 1.25 * test
    if (nrow(contrast) < 10L) {
        lower_width <- upper_width <- apply(contrast, 2L, sd)
    } else {
        centered <- sweep(contrast, 2L, colMeans(contrast))
        sided_sd <- function(x) sqrt(sum(x^2) / (length(x) - 1L))
        lower_width <- apply(centered, 2L, function(x) sided_sd(x[x >= 0]))
        upper_width <- apply(centered, 2L, function(x) sided_sd(x[x <= 0]))
    }
    critical <- qnorm((1 + case$confidence) / 2)
    list(
        id = case$id, metric_names = names(original), original = unname(original),
        training = unname(colMeans(training)), test = unname(colMeans(test)),
        optimism = unname(optimism), corrected = unname(corrected),
        lower = unname(corrected - critical * lower_width),
        upper = unname(corrected + critical * upper_width),
        counts = rep(sum(!failed), length(original)), failed_replicates = as.list(which(failed) - 1L)
    )
}

check_rms_weight_path <- function() {
    suppressPackageStartupMessages(library(rms))
    x <- rep(1:4, each = 12L)
    y <- rep(c(0, 0, 1, 0, 1, 1, 0, 1, 0, 1, 1, 0), 4L)
    w <- ifelse(y == x %% 2, 4, 1)
    messages <- character()
    weighted <- withCallingHandlers(lrm(y ~ x, x = TRUE, y = TRUE, weights = w),
        warning = function(warning) {
            messages <<- c(messages, conditionMessage(warning))
            invokeRestart("muffleWarning")
        })
    ordinary <- lrm(y ~ x, x = TRUE, y = TRUE)
    set.seed(2026)
    a <- validate(weighted, B = 4L)
    set.seed(2026)
    b <- validate(ordinary, B = 4L)
    list(
        fit_warns_weights_ignored = any(grepl("weights are ignored", messages, fixed = TRUE)),
        original_brier_difference = unname(a["B", "index.orig"] - b["B", "index.orig"]),
        maximum_training_test_difference = max(abs(a[, 2:3] - b[, 2:3]))
    )
}

cat(jsonlite::toJSON(list(
    versions = list(R = as.character(getRversion()), rms = as.character(packageVersion("rms"))),
    upstream_audit = check_rms_weight_path(),
    cases = lapply(cases, fit_case)
), auto_unbox = TRUE, digits = NA, null = "null", pretty = TRUE), "\n", sep = "")
