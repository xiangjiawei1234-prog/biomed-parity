args <- commandArgs(trailingOnly = TRUE)
cases <- jsonlite::read_json(args[[1L]])
RNGkind("Mersenne-Twister", "Inversion", "Rejection")

normal <- function(center, covariance) {
    decomposition <- eigen(covariance, symmetric = TRUE)
    drop(center + decomposition$vectors %*% (sqrt(pmax(0, decomposition$values)) * rnorm(length(center))))
}

moments <- function(outcomes) {
    centered <- outcomes - rowMeans(outcomes)
    se <- outer(seq_len(nrow(outcomes)), seq_len(nrow(outcomes)), Vectorize(function(i, j) {
        sd(centered[i, ] * centered[j, ]) / sqrt(ncol(outcomes))
    }))
    list(mean = rowMeans(outcomes), covariance = unname(cov(t(outcomes))), covariance_se = se)
}

fixture <- function(case) {
    set.seed(case$seed)
    n_groups <- case$clusters + 2L
    n_rows <- n_groups * case$per_cluster
    cluster <- rep(seq_len(n_groups), each = case$per_cluster)
    within <- rep(seq_len(case$per_cluster), n_groups)
    has_intercept <- !identical(case$intercept, FALSE) || isTRUE(case$explicit_intercept)
    X <- cbind(x1 = rnorm(n_rows), x2 = rnorm(n_rows), x3 = rnorm(n_rows))
    if (isTRUE(case$singular)) {
        X <- cbind(x1 = ifelse(within <= case$per_cluster / 2, -1, 1))
        rates <- rep(c(1, 2, 4, 6, 7), n_groups)
        y <- as.numeric(1L + (within - 1L) %% (case$per_cluster / 2L) <= rates[cluster])
    } else {
        covariance <- matrix(c(1.35, .53, -.37, .53, .9, .24, -.37, .24, 2.5), 3)
        q <- case$dimension
        effects <- matrix(rnorm(n_groups * q), n_groups) %*% chol(covariance[seq_len(q), seq_len(q)])
        Z <- X[, seq_len(q - as.integer(has_intercept)), drop = FALSE]
        if (has_intercept) Z <- cbind(1, Z)
        eta <- (if (has_intercept) -.45 else 0) + drop(X %*% c(.52, -.27, .28)) + rowSums(Z * effects[cluster, , drop = FALSE])
        y <- rbinom(n_rows, 1L, plogis(eta))
    }
    target <- (cluster %in% c(1, 2, n_groups - 1L, n_groups)) & within %in% c(1, 2, 10)
    if (isTRUE(case$singular)) {
        # Preserve balanced proportions for both slope values in observed clusters.
        target <- ((cluster %in% c(1, 2)) & within %in% c(8, 16)) | (cluster > case$clusters & within %in% c(1, 10))
    }
    y[target | cluster > case$clusters] <- NA_real_
    if (isTRUE(case$explicit_intercept)) X <- cbind(constant = 1, X)
    list(y = y, x = cbind(cluster, X), target = target)
}

reference <- function(case) {
    f <- fixture(case)
    observed <- !is.na(f$y)
    intercept <- !identical(case$intercept, FALSE)
    slopes <- case$dimension - as.integer(intercept)
    types <- c(-2L, rep(2L, slopes), rep(1L, ncol(f$x) - 1L - slopes))
    names(types) <- colnames(f$x)
    fixed <- colnames(f$x)[-1L]
    random <- fixed[seq_len(slopes)]
    term <- paste0("(", as.integer(intercept), " + ", paste(random, collapse = " + "), " | cluster)")
    formula <- reformulate(c(fixed, term), response = "response", intercept = intercept)
    d <- data.frame(response = f$y, f$x)
    control <- lme4::glmerControl(optimizer = "bobyqa", optCtrl = list(rhoend = 1e-11, maxfun = 100000L),
                                 tolPwrss = 1e-12)
    fit <- suppressMessages(lme4::glmer(formula, data = d[observed, ], family = binomial, control = control))
    beta <- unname(lme4::fixef(fit))
    beta_covariance <- unname(as.matrix(suppressWarnings(vcov(fit))))
    modes <- lme4::ranef(fit, condVar = TRUE)$cluster
    conditional <- attr(modes, "postVar")
    fitted_groups <- as.numeric(rownames(modes))
    modes <- unname(as.matrix(modes))
    random_covariance <- unname(as.matrix(lme4::VarCorr(fit)$cluster))
    scatter <- crossprod(modes) + case$dimension * random_covariance
    eig <- eigen(scatter, symmetric = TRUE)
    active <- which(eig$values > max(0, eig$values[1L]) * sqrt(.Machine$double.eps))
    by_cluster <- sort(unique(f$x[f$target, "cluster"]))
    group_position <- match(by_cluster, fitted_groups)
    target_position <- match(f$x[f$target, "cluster"], by_cluster)
    X <- f$x[f$target, fixed, drop = FALSE]
    Z <- f$x[f$target, random, drop = FALSE]
    if (intercept) {
        X <- cbind(1, X)
        Z <- cbind(1, Z)
    }

    population_covariance <- function() {
        if (!length(active)) return(matrix(0, case$dimension, case$dimension))
        W <- stats::rWishart(1L, length(fitted_groups) + case$dimension, diag(length(active)))[, , 1L]
        L <- sweep(eig$vectors[, active, drop = FALSE], 2L, sqrt(eig$values[active]), "*")
        L %*% solve(matrix(W, length(active), length(active))) %*% t(L)
    }
    draw <- function(strategy) {
        fitted <- normal(beta, beta_covariance)
        marginal <- population_covariance()
        effects <- t(vapply(seq_along(by_cluster), function(i) {
            index <- group_position[i]
            if (is.na(index) || strategy == "marginal") return(normal(rep(0, case$dimension), marginal))
            V <- if (strategy == "laplace") conditional[, , index] else marginal
            normal(modes[index, ], V)
        }, numeric(case$dimension)))
        eta <- drop(X %*% fitted) + rowSums(Z * effects[target_position, , drop = FALSE])
        rbinom(nrow(X), 1L, plogis(eta))
    }
    set.seed(case$seed + 300L)
    strategies <- c("laplace", "eb", "marginal")
    distribution <- setNames(lapply(strategies, function(strategy) {
        moments(replicate(case$draws, draw(strategy)))
    }), strategies)
    if (!isTRUE(case$singular) && case$dimension == 2L && (intercept || isTRUE(case$explicit_intercept))) {
        actual <- mice::mice.impute.2l.bin(f$y, observed, f$x, types, wy = f$target, intercept = intercept, control = control)
        stopifnot(length(actual) == sum(f$target), all(actual %in% 0:1))
    }
    list(input = list(predictors = unname(f$x), y = f$y, types = unname(types), where = f$target),
         fit = list(coefficients = beta, coefficient_covariance = beta_covariance, random_covariance = random_covariance,
                    groups = fitted_groups, random_modes = modes,
                    conditional_covariances = lapply(seq_along(fitted_groups), function(i) unname(conditional[, , i])),
                    log_likelihood = as.numeric(logLik(fit))), distribution = distribution)
}

out <- setNames(lapply(cases, reference), vapply(cases, "[[", "", "id"))
cat(jsonlite::toJSON(list(R = as.character(getRversion()), lme4 = as.character(packageVersion("lme4")),
    mice = as.character(packageVersion("mice")), results = out),
    auto_unbox = TRUE, digits = NA, null = "null", na = "null", pretty = TRUE), "\n", sep = "")
