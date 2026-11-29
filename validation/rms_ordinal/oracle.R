args <- commandArgs(trailingOnly = TRUE)
stopifnot(length(args) == 1L)
cases <- jsonlite::read_json(args[[1L]], simplifyVector = FALSE)
suppressPackageStartupMessages(library(rms))

cdf <- list(logistic = plogis, probit = pnorm, cauchit = pcauchy,
            loglog = function(x) exp(-exp(-x)), cloglog = function(x) -expm1(-exp(x)))

compare <- function(spec) {
    set.seed(spec$seed)
    n <- 260L
    i <- seq_len(n)
    x <- cbind(x = sin(i * .71), z = cos(i * .233))
    design <- if (isTRUE(spec$intercept_only)) NULL else x
    if (!is.null(spec$categorical_blocks)) {
        design <- cbind(x[, 1], i %% 3 == 1, i %% 3 == 2)
        colnames(design) <- c("x", "class.b", "class.c")
    }
    p <- ncol(design)
    if (is.null(p)) p <- 0L
    levels <- unlist(spec$levels)
    k <- length(levels) - 1L
    F <- cdf[[spec$family]]
    offset <- if (isTRUE(spec$offset)) .65 * sin(i / 7) else rep(0, n)
    eta <- offset + if (p) drop(design %*% c(.45, -.28, .22)[seq_len(p)]) else 0
    exceed <- F(outer(eta, seq(1.35, -.85, length.out = k), "+"))
    outcome <- levels[1L + rowSums(exceed > runif(n))]
    weights <- if (isTRUE(spec$weights)) ifelse(i %% 19L == 0L, 0, .4 + (i %% 11L) / 5) else rep(1, n)

    base <- if (is.null(spec$penalty_matrix)) {
        if (p) diag(apply(design, 2, var), p) else matrix(numeric(0), 0, 0)
    } else do.call(rbind, lapply(spec$penalty_matrix, unlist))
    for (group in spec$categorical_blocks) {
        cols <- unlist(group) + 1L
        base[cols, cols] <- diag(length(cols)) - 1 / (length(cols) + 1)
    }
    factors <- if (is.null(spec$penalty)) rep(0, p) else rep(unlist(spec$penalty), length.out = p)
    penalty <- base * outer(sqrt(factors), sqrt(factors))
    fit <- rms::orm.fit(design, factor(outcome, levels = levels, ordered = TRUE), family = spec$family,
                       offset = offset, weights = weights, normwt = isTRUE(spec$normwt),
                       penalty.matrix = if (p) penalty else NULL, maxit = 100,
                       eps = 5e-12, gradtol = 1e-8)
    stopifnot(!fit$fail)
    coeff <- unname(coef(fit))
    beta <- if (p) coeff[k + seq_len(p)] else numeric(0)
    alpha <- coeff[seq_len(k)]
    exceedance <- function(newdata, offset) {
        total <- offset + if (p) drop(newdata %*% beta) else 0
        F(outer(total, alpha, "+"))
    }
    category <- function(s) cbind(1, s) - cbind(s, 0)
    row_probability <- category(exceedance(design, offset))[cbind(seq_len(n), match(outcome, levels))]
    normalized <- if (isTRUE(spec$normwt)) n * weights / sum(weights) else weights
    log_likelihood <- sum(normalized * log(row_probability))
    new_rows <- c(5, 36, 112, 170, 216)
    new_design <- if (p) unname(design[new_rows, , drop = FALSE]) else NULL
    new_offset <- offset[new_rows]
    s <- exceedance(new_design, new_offset)
    probabilities <- category(s)
    scores <- if (is.null(spec$scores)) levels else unlist(spec$scores)
    list(id = spec$id, x = unname(design), y = unname(outcome), offset = offset, weights = weights,
         predicted_x = new_design, predicted_offset = new_offset,
         expected = list(parameters = coeff, covariance = unname(vcov(fit, intercepts = "all")),
                         penalty_matrix = unname(penalty), log_likelihood = log_likelihood,
                         penalized_log_likelihood = log_likelihood - drop(.5 * crossprod(beta, penalty %*% beta)),
                         exceedance = s, probabilities = probabilities, mean = drop(probabilities %*% scores)))
}

cat(jsonlite::toJSON(list(rms_version = as.character(packageVersion("rms")), cases = lapply(cases, compare)),
                     auto_unbox = TRUE, digits = NA, null = "null", pretty = TRUE))
