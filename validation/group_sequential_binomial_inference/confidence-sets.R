cases <- list(
    list(id = "score_disjoint", sizes = c(5L, 18L), lower = c(1L, 6L), upper = c(4L, 16L),
         stage = 1L, count = 1L, level = .8, ordering = "score", alternative = "two-sided"),
    list(id = "likelihood_disjoint", sizes = c(11L, 26L, 40L), lower = c(8L, 7L, 6L), upper = c(12L, 21L, 10L),
         stage = 1L, count = 6L, level = .9, ordering = "signed_likelihood", alternative = "two-sided"),
    list(id = "score_singleton", sizes = c(3L, 8L, 9L, 12L), lower = c(2L, 3L, 4L, 3L), upper = c(4L, 6L, 10L, 6L),
         stage = 4L, count = 8L, level = .2, ordering = "score", alternative = "two-sided"),
    list(id = "mle_early_stop", sizes = c(5L, 18L), lower = c(1L, 6L), upper = c(4L, 16L),
         stage = 1L, count = 1L, level = .8, ordering = "mle", alternative = "two-sided"),
    list(id = "score_one_sided", sizes = c(5L, 18L), lower = c(1L, 6L), upper = c(4L, 16L),
         stage = 2L, count = 10L, level = .95, ordering = "score", alternative = "lower"),
    list(id = "likelihood_one_sided", sizes = c(5L, 18L), lower = c(1L, 6L), upper = c(4L, 16L),
         stage = 1L, count = 1L, level = .95, ordering = "signed_likelihood", alternative = "upper"),
    list(id = "score_zero", sizes = c(4L, 9L), lower = c(0L, 2L), upper = c(4L, 7L),
         stage = 1L, count = 0L, level = .95, ordering = "score", alternative = "two-sided"),
    list(id = "likelihood_all", sizes = c(4L, 9L), lower = c(0L, 2L), upper = c(4L, 7L),
         stage = 1L, count = 4L, level = .95, ordering = "signed_likelihood", alternative = "two-sided"),
    list(id = "fixed_look", sizes = 19L, lower = -1L, upper = 20L,
         stage = 1L, count = 6L, level = .95, ordering = "signed_likelihood", alternative = "two-sided"),
    list(id = "mle_median", sizes = c(5L, 18L), lower = c(1L, 6L), upper = c(4L, 16L),
         stage = 1L, count = 1L, level = 0, ordering = "mle", alternative = "two-sided"),
    list(id = "score_median_singleton", sizes = c(3L, 8L, 9L, 12L), lower = c(2L, 3L, 4L, 3L), upper = c(4L, 6L, 10L, 6L),
         stage = 4L, count = 8L, level = 0, ordering = "score", alternative = "two-sided"),
    list(id = "likelihood_median", sizes = c(11L, 26L, 40L), lower = c(8L, 7L, 6L), upper = c(12L, 21L, 10L),
         stage = 1L, count = 6L, level = 0, ordering = "signed_likelihood", alternative = "two-sided")
)

evaluate <- function(case) {
    increments <- diff(c(0L, case$sizes))
    paths <- as.matrix(expand.grid(lapply(increments, function(size) 0:size)))
    counts <- paths %*% upper.tri(matrix(0, ncol(paths), ncol(paths)), diag = TRUE)
    stage <- rep(ncol(paths), nrow(paths))
    for (i in rev(seq_len(ncol(paths) - 1L))) {
        stage[counts[, i] <= case$lower[i] | counts[, i] >= case$upper[i]] <- i
    }
    size <- case$sizes[stage]
    successes <- counts[cbind(seq_along(stage), stage)]
    weight <- rep(1, nrow(paths))
    for (i in seq_along(increments)) {
        weight <- weight * ifelse(stage >= i, choose(increments[i], paths[, i]), paths[, i] == 0)
    }
    paths_at_stop <- aggregate(weight, list(size = size, successes = successes), sum)
    paths_at_stop <- paths_at_stop[paths_at_stop$x > 0, ]
    size <- paths_at_stop$size
    successes <- paths_at_stop$successes
    weight <- paths_at_stop$x / choose(size, successes)
    observed_size <- case$sizes[case$stage]
    estimate <- case$count / observed_size
    alpha <- (1 - case$level) / if (case$alternative == "two-sided") 2 else 1

    rank <- function(count, n, p) {
        if (case$ordering == "mle") return(count / n)
        if (case$ordering == "score") return((count - n * p) / sqrt(n * p * (1 - p)))
        difference <- dbinom(count, n, count / n, log = TRUE) - dbinom(count, n, p, log = TRUE)
        sign(count / n - p) * sqrt(2 * pmax(difference, 0))
    }

    accepted <- function(p) {
        if (p == 0) return(case$alternative == "upper" || case$count == 0)
        if (p == 1) return(case$alternative == "lower" || case$count == observed_size)
        mass <- weight * dbinom(successes, size, p)
        observed <- rank(case$count, observed_size, p)
        scores <- rank(successes, size, p) - observed
        tie <- 16 * .Machine$double.eps * max(1, abs(observed))
        lower <- case$alternative == "upper" || sum(mass[scores >= -tie]) >= alpha
        upper <- case$alternative == "lower" || sum(mass[scores <= tie]) >= alpha
        lower && upper
    }

    # Include the known common estimate as a possible singleton tie. Independently
    # bracket other endpoints by scanning, then bisect the acceptance predicate.
    grid <- sort(unique(c(seq(0, 1, length.out = 10001L), estimate)))
    status <- vapply(grid, accepted, logical(1))
    change <- which(diff(status) != 0L)
    cut <- vapply(change, function(index) {
        left <- grid[index]
        right <- grid[index + 1L]
        for (j in seq_len(45L)) {
            middle <- (left + right) / 2
            if (accepted(middle) == status[index]) left <- middle else right <- middle
        }
        (left + right) / 2
    }, numeric(1))
    if (status[1L]) cut <- c(0, cut)
    if (tail(status, 1L)) cut <- c(cut, 1)
    case$intervals <- unname(split(cut, rep(seq_along(cut)[seq(1L, length(cut), by = 2L)], each = 2L)))
    case
}

cat(jsonlite::toJSON(list(cases = lapply(cases, evaluate)), auto_unbox = TRUE, digits = 16, pretty = TRUE),
    "\n", sep = "")
