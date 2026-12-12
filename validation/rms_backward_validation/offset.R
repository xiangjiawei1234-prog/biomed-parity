suppressPackageStartupMessages(library(rms))
set.seed(81053)
n <- 150L
x <- matrix(rnorm(n * 3L), ncol = 3, dimnames = list(NULL, c("age", "aux", "noise")))
off <- .6 * sin(seq_len(n) / 7)
w <- rep(c(.75, 1.25, 1, 1.5), length.out = n)
y <- rbinom(n, 1, plogis(.1 + .8 * x[,1] - .4 * x[,2] + .65 * off))
draws <- t(replicate(8L, sample(n, replace = TRUE)))
fit <- function(rows, selection) {
    d <- data.frame(x, y, off, w)[rows, ]
    keep <- colnames(x)
    if (selection) {
        model <- suppressWarnings(lrm(y ~ age + aux + noise + offset(off), weights = w, data = d,
                                      x = TRUE, y = TRUE, gradtol = 1e-9))
        keep <- fastbw(model)$names.kept
    }
    design <- cbind(1, x[, colnames(x) %in% keep, drop = FALSE])
    model <- glm.fit(design[rows, , drop = FALSE], y[rows], weights = w[rows], offset = off[rows],
                     family = quasibinomial(), control = glm.control(epsilon = 1e-12))
    list(lp = drop(design %*% coef(model)) + off, kept = colnames(x) %in% keep)
}
score <- function(f, rows) {
    p <- f$lp[rows]
    weight <- w[rows]
    outcome <- y[rows]
    model <- glm.fit(cbind(1, p), outcome, weights = weight, family = quasibinomial(),
                     control = glm.control(epsilon = 1e-12))
    a <- model$linear.predictors
    g <- function(v) weighted.mean(as.vector(abs(outer(v, v, "-"))), as.vector(outer(weight, weight) * (1 - diag(length(v)))))
    concordance <- outer(a[outcome == 1], a[outcome == 0], "-")
    dxy <- weighted.mean(as.vector(sign(concordance)), as.vector(outer(weight[outcome == 1], weight[outcome == 0])))
    total <- sum(weight)
    lr <- model$null.deviance - model$deviance
    D <- (lr - 1) / total
    raw <- -2 * sum(weight * plogis((2 * outcome - 1) * p, log.p = TRUE))
    U <- (raw - model$deviance - 2) / total
    grid <- seq(0, 1, .0005)
    emax <- max(abs(plogis(coef(model)[1] + coef(model)[2] * qlogis(grid)) - grid))
    c(dxy, expm1(-lr/total) / expm1(-model$null.deviance/total), coef(model), emax, D, U, D-U,
      weighted.mean((outcome-plogis(p))^2, weight), g(a), g(plogis(a)))
}
evaluate <- function(selection) {
    original <- fit(seq_len(n), selection)
    fits <- lapply(seq_len(nrow(draws)), function(i) fit(draws[i, ], selection))
    training <- sapply(seq_along(fits), function(i) score(fits[[i]], draws[i, ]))
    test <- sapply(fits, score, rows = seq_len(n))
    list(original = unname(score(original, seq_len(n))), training = unname(rowMeans(training)),
         test = unname(rowMeans(test)), kept = unname(do.call(rbind, lapply(fits, "[[", "kept"))))
}
cat(jsonlite::toJSON(list(x = unname(x), y = y, offset = off, weights = w, indices = draws - 1L,
                         ordinary = evaluate(FALSE), backward = evaluate(TRUE)), digits = 17, pretty = TRUE))
