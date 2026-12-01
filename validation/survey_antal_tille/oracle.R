args <- commandArgs(trailingOnly = TRUE)
cases <- jsonlite::read_json(args[[1L]], simplifyVector = FALSE)

pair_probabilities <- function(pi) {
    margins <- sampling::inclusionprobabilities((1 - pi) / pi, 2)
    certain <- which(margins == 1)
    if (length(certain)) {
        joint <- matrix(0, length(pi), length(pi))
        joint[certain[1L], ] <- margins
        joint[, certain[1L]] <- margins
        diag(joint) <- margins
    } else {
        joint <- sampling::UPmaxentropypi2(margins)
    }
    list(margins = margins, joint = joint)
}

moments <- function(pi) {
    n <- length(pi)
    uncertain <- which(pi < 1)
    pair <- pair_probabilities(pi[uncertain])
    first <- numeric(n)
    second <- matrix(0, n, n)
    add <- function(x, probability) {
        first <<- first + probability * x
        second <<- second + probability * outer(x, x)
    }
    states <- expand.grid(rep(list(c(FALSE, TRUE)), length(uncertain)))
    for (i in seq_len(nrow(states))) {
        s <- as.logical(states[i, ])
        weight <- prod(ifelse(s, pi[uncertain], 1 - pi[uncertain]))
        missing <- uncertain[!s]
        d <- length(missing)
        if (d == 0L) {
            add(rep(1, n), weight)
        } else if (d == 1L) {
            add(rep(1, n), weight / 2)
            for (j in seq_len(length(uncertain) - 1L)) {
                for (k in (j + 1L):length(uncertain)) {
                    x <- rep(1, n)
                    x[uncertain[c(j, k)]] <- c(0, 2)
                    add(x, weight * pair$joint[j, k] / 4)
                    x[uncertain[c(j, k)]] <- c(2, 0)
                    add(x, weight * pair$joint[j, k] / 4)
                }
            }
        } else {
            halves <- combn(missing, d %/% 2L, simplify = FALSE)
            for (half in halves) {
                x <- rep(1, n)
                x[missing] <- 0
                x[half] <- 2
                w <- weight / length(halves)
                if (d %% 2L == 0L) {
                    add(x, w)
                } else {
                    for (j in half) {
                        y <- x
                        y[j] <- 3
                        add(y, w / (4 * length(half)))
                    }
                    rest <- setdiff(missing, half)
                    for (j in rest) {
                        y <- x
                        y[j] <- 1
                        add(y, .75 * w / length(rest))
                    }
                }
            }
        }
    }
    list(mean = first, covariance = second - outer(first, first), margins = pair$margins, pair_joint = pair$joint)
}

set.seed(72111)
evaluate <- function(case) {
    pi <- unlist(case$pi)
    factor <- svrep::make_doubled_half_bootstrap_weights(10000, seq_along(pi), rep(1L, length(pi)), pi, "factors")
    result <- moments(pi)
    result$public <- list(mean = rowMeans(factor), covariance = cov(t(factor)))
    result
}

downstream <- function() {
    d <- data.frame(psu = c("a", "a", "b", "c", "d", "a", "b", "b", "c", "d"),
                    strata = rep(c("SRS", "PPS"), each = 5L),
                    pi = c(.4, .4, .4, .4, .4, .07, .34, .34, .69, 1))
    i <- seq_len(nrow(d))
    d$weight <- (1 + i / 50) / d$pi
    d$x <- (i * 11L) %% 13L
    d$y <- (i * 5L) %% 7L
    factors <- svrep::make_doubled_half_bootstrap_weights(11, d$psu, d$strata, d$pi, "factors")
    des <- survey::svrepdesign(data = d, weights = ~weight, repweights = factors, type = "other", scale = 1 / ncol(factors),
                               rscales = rep(1, ncol(factors)), combined.weights = FALSE, mse = TRUE)
    extract <- function(fit) list(coef = unname(coef(fit)), cov = unname(vcov(fit)), replicates = fit$replicates)
    list(rows = d, factors = factors, total = extract(survey::svytotal(~x+y, des, return.replicates = TRUE)),
         mean = extract(survey::svymean(~x+y, des, return.replicates = TRUE)), df = survey::degf(des))
}

results <- lapply(cases, evaluate)
names(results) <- vapply(cases, function(case) case$id, character(1))
cat(jsonlite::toJSON(
    list(r_version = as.character(getRversion()), svrep = as.character(packageVersion("svrep")),
         sampling = as.character(packageVersion("sampling")), results = results, downstream = downstream()),
    auto_unbox = TRUE, digits = NA, pretty = TRUE, na = "null"), "\n", sep = "")
