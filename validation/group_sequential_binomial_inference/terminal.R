cases <- list(
    list(id = "early_efficacy", sizes = c(4L, 8L, 12L), lower = c(0L, 1L, 3L), upper = c(4L, 7L, 13L),
         stage = 1L, count = 0L, probability = .46, direction = "lower"),
    list(id = "binding_futility", sizes = c(4L, 8L, 12L), lower = c(0L, 1L, 3L), upper = c(4L, 7L, 13L),
         stage = 2L, count = 7L, probability = .46, direction = "lower"),
    list(id = "final", sizes = c(4L, 8L, 12L), lower = c(0L, 1L, 3L), upper = c(4L, 7L, 13L),
         stage = 3L, count = 4L, probability = .46, direction = "lower"),
    list(id = "upper_tail", sizes = c(3L, 7L, 11L), lower = c(0L, 1L, -1L), upper = c(3L, 6L, 12L),
         stage = 2L, count = 6L, probability = .32, direction = "upper"),
    list(id = "same_mle_across_looks", sizes = c(4L, 8L, 12L), lower = c(1L, -1L, -1L), upper = c(5L, 7L, 13L),
         stage = 3L, count = 3L, probability = .5, direction = "lower"),
    list(id = "no_early_stop", sizes = c(4L, 7L, 12L), lower = c(-1L, -1L, -1L), upper = c(5L, 8L, 13L),
         stage = 3L, count = 0L, probability = .25, direction = "lower")
)

evaluate <- function(case) {
    sizes <- case$sizes
    final <- length(sizes)
    bits <- as.matrix(expand.grid(rep(list(0:1), tail(sizes, 1L))))
    counts <- vapply(sizes, function(size) rowSums(bits[, seq_len(size), drop = FALSE]), numeric(nrow(bits)))
    stage <- rep(final, nrow(bits))
    for (i in rev(seq_len(final - 1L))) stage[counts[, i] <= case$lower[i] | counts[, i] >= case$upper[i]] <- i
    terminal <- counts[cbind(seq_len(nrow(bits)), stage)]
    p <- case$probability
    full_count <- rowSums(bits)
    full_support <- 0:ncol(bits)
    path_probability <- function(mask) {
        multiplicity <- tabulate(full_count[mask] + 1L, nbins = length(full_support))
        function(probability) sum(multiplicity * probability^full_support * (1 - probability)^(ncol(bits) - full_support))
    }
    observed <- stage == case$stage & terminal == case$count
    stopifnot(any(observed))
    index <- which(observed)[1L]
    direction <- if (case$direction == "lower") -1 else 1
    observed_size <- sizes[stage]

    stagewise_tail <- function(side) {
        efficacy <- if (side > 0) terminal >= case$upper[stage] else terminal <= case$lower[stage]
        zone <- ifelse(stage == final, 1L, ifelse(efficacy, 2L, 0L))
        stage_order <- ifelse(zone == 2L, -stage, stage)
        zone > zone[index] | (zone == zone[index] & (stage_order > stage_order[index] |
            (stage_order == stage_order[index] & side * terminal >= side * case$count)))
    }
    stagewise <- stagewise_tail(direction)
    rate <- terminal / observed_size
    standardized <- (terminal - observed_size * p) / sqrt(observed_size * p * (1 - p))
    likelihood <- dbinom(terminal, observed_size, rate, log = TRUE) - dbinom(terminal, observed_size, p, log = TRUE)
    signed_likelihood <- sign(terminal - observed_size * p) * sqrt(2 * pmax(likelihood, 0))
    more_extreme <- function(score) direction * score >= direction * score[index] - 16 * .Machine$double.eps * max(1, abs(score[index]))
    ordered <- list(stagewise = stagewise, mle = more_extreme(rate), score = more_extreme(standardized),
                    signed_likelihood = more_extreme(signed_likelihood))
    by_stage <- function(mask) vapply(seq_len(final), function(i) path_probability(mask & stage == i)(p), numeric(1L))
    tails <- lapply(ordered, by_stage)
    low_tail <- path_probability(stagewise_tail(-1))
    high_tail <- path_probability(stagewise_tail(1))
    bounds <- function(alpha) {
        lower <- if (high_tail(0) >= alpha) 0 else uniroot(function(p) high_tail(p) - alpha, c(0, 1), tol = 1e-14)$root
        upper <- if (low_tail(1) >= alpha) 1 else uniroot(function(p) low_tail(p) - alpha, c(0, 1), tol = 1e-14)$root
        c(lower, upper)
    }
    half_tail <- bounds(.5)
    c(case, list(observed_probability = path_probability(observed)(p), stop_by_stage = by_stage(rep(TRUE, nrow(bits))),
                 confidence = bounds(.025), median = c(half_tail, mean(half_tail)),
                 results = lapply(tails, function(tail) list(p_value = sum(tail), tail_by_stage = tail))))
}
cat(jsonlite::toJSON(list(R = as.character(getRversion()), cases = lapply(cases, evaluate)),
                     auto_unbox = TRUE, digits = 17, pretty = TRUE), "\n", sep = "")
