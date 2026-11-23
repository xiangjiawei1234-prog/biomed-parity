# Cross-weight score covariance and Gaussian first crossings from independent R
# quadrature, plus direct gsDesign2 results on compatible public designs.
as_vector <- function(x) as.numeric(unlist(x))
as_matrix <- function(x) do.call(rbind, lapply(x, as_vector))

stratum_case <- function(case, col) {
    for (key in c("control_hazards", "hazard_ratios", "control_dropout",
                  "experimental_dropout", "accrual_rates")) {
        x <- case[[key]]
        if (length(x) && is.list(x[[1]])) case[[key]] <- as_matrix(x)[, col]
    }
    case
}

weights_for <- function(case, pair) {
    powers <- colMeans(as_matrix(case$weights)[pair, , drop = FALSE])
    list(method = "fh", survival_power = powers[1], failure_power = powers[2])
}

enrollment_size <- function(case)
    sum(as_vector(case$accrual_rates) * as_vector(case$accrual_durations))

project_combination <- function(case) {
    strata <- if (is.list(case$control_hazards[[1]])) length(case$control_hazards[[1]]) else 1L
    strata_cases <- lapply(seq_len(strata), function(i) stratum_case(case, i))
    planned <- vapply(strata_cases, enrollment_size, 0.0)
    times <- as_vector(case$analysis_times)
    active <- do.call(rbind, lapply(case$active, unlist))
    component_weights <- seq_len(ncol(active))
    number_of_looks <- nrow(active)
    projections <- function(times, pair) {
        Map(function(s, n) {
            s$analysis_times <- times
            s$event_targets <- NULL
            s$weight <- weights_for(s, pair)
            info <- independent_moments(s)
            info$score <- info$delta * n
            info
        }, strata_cases, planned)
    }
    targets <- as_vector(case$event_targets)
    if (length(targets)) {
        events <- function(time) sum(vapply(projections(time, c(1, 1)), function(info) info$event, 0.0))
        times <- mapply(function(target, minimum) {
            if (events(minimum) >= target) return(minimum)
            uniroot(function(time) events(time) - target, c(minimum, 500), tol = 1e-11)$root
        }, targets, times)
    }
    score <- matrix(0, number_of_looks, length(component_weights))
    cov0 <- cov1 <- array(0, c(length(component_weights), length(component_weights), number_of_looks))
    n <- events <- numeric(number_of_looks)
    for (i in component_weights) {
        for (j in component_weights[component_weights >= i]) {
            moments <- Reduce("+", projections(times, c(i, j)))
            if (i == j) score[, i] <- moments$score
            cov1[i, j, ] <- cov1[j, i, ] <- moments$info
            cov0[i, j, ] <- cov0[j, i, ] <- moments$info0
            n <- moments$n
            events <- moments$event
        }
    }
    active_indices <- which(t(active), arr.ind = TRUE)
    component <- active_indices[, 1]
    look <- active_indices[, 2]
    combine <- function(blocks) {
        outer(seq_along(component), seq_along(component),
              Vectorize(function(i, j) blocks[component[i], component[j], min(look[i], look[j])]))
    }
    by_look <- function(blocks) t(vapply(seq_len(number_of_looks),
                                       function(i) diag(blocks[, , i]), numeric(length(component_weights))))
    list(time = I(times), n = I(n), event = I(events), mean_score = score,
         covariance = combine(cov1), null_covariance = combine(cov0),
         information = by_look(cov1), null_information = by_look(cov0))
}

# Finiteness of all component statistics at a look defines its maximum CDF.
# With a finite previous lower boundary use inclusion-exclusion over earlier
# stage maxima; mvtnorm supplies each multivariate Gaussian CDF independently.
max_probability <- function(limit, active, correlation, mean) {
    z <- limit[active]
    keep <- which(!is.infinite(z) | z < 0)
    if (!length(keep)) return(1)
    if (any(z[keep] == -Inf)) return(0)
    if (length(keep) == 1L) return(pnorm(z[keep] - mean[keep]))
    corr <- correlation[keep, keep, drop = FALSE]
    upper <- as.numeric(z[keep] - mean[keep])
    if (min(eigen(corr, symmetric = TRUE, only.values = TRUE)$values) > 1e-10) {
        method <- mvtnorm::Miwa(steps = 256)
        return(as.numeric(mvtnorm::pmvnorm(lower = rep(-11, length(keep)), upper = upper,
                                            corr = corr, algorithm = method)))
    }
    as.numeric(mvtnorm::pmvnorm(lower = rep(-Inf, length(keep)), upper = upper,
                                corr = corr, seed = 761L,
                                algorithm = mvtnorm::GenzBretz(maxpts = 5e6, abseps = 2e-8)))
}

independent_crossings <- function(case, projection, convention = "separate") {
    active <- do.call(rbind, lapply(case$active, unlist))
    selected <- which(t(active), arr.ind = TRUE)
    look <- selected[, 2]
    active_cell <- cbind(look, selected[, 1])
    corr1 <- cov2cor(projection$covariance)
    drift <- -projection$mean_score[active_cell] / sqrt(projection$information[active_cell])
    if (convention == "gsdesign2") {
        drift <- drift * sqrt(projection$n[look] * tail(projection$n, 1)) /
            sum(as_vector(case$accrual_rates) * as_vector(case$accrual_durations))
        corr0 <- corr1
    } else {
        corr0 <- cov2cor(projection$null_covariance)
    }
    lower <- as_vector(case$lower)
    n <- length(lower)
    upper <- as_vector(case$upper)
    null <- numeric(length(look))
    use_lower <- if (isTRUE(case$binding)) lower else rep(-Inf, n)

    event <- function(k, side, upper, lower, corr, drift) {
        current <- if (side == "lower") lower[k] else upper[k]
        limits <- c(upper[seq_len(k - 1L)], current, rep(Inf, n - k))
        bound_rows <- which(is.finite(lower) & seq_len(n) < k)
        terms <- lapply(seq_len(2^length(bound_rows)) - 1L, function(mask) {
            included <- as.logical(intToBits(mask)[seq_along(bound_rows)])
            bounds <- limits
            bounds[bound_rows[included]] <- lower[bound_rows[included]]
            max_probability(bounds, look, corr, drift) * (-1)^sum(included)
        })
        sum(unlist(terms))
    }

    if (!length(upper)) {
        fractions <- apply(sweep(projection$null_information, 2, projection$null_information[n, ], "/"), 1, min)
        spent <- if (case$spending == "ldof") 2 * pnorm(qnorm(.025 / 2) / sqrt(fractions)) else
            .025 * expm1(4 * fractions) / expm1(4)
        upper <- rep(Inf, n)
        for (k in seq_len(n)) {
            cumulative_before <- sum(diff(c(0, spent))[seq_len(k - 1L)])
            former_lower <- lower
            former_lower[seq_len(k)] <- use_lower[seq_len(k)]
            available <- 1 - cumulative_before
            if (k > 1L && isTRUE(case$binding)) {
                earlier <- vapply(seq_len(k - 1L), event, 0.0, side = "lower", upper = upper,
                                  lower = former_lower, corr = corr0, drift = null)
                available <- available - sum(earlier)
            }
            target <- diff(c(0, spent))[k]
            upper[k] <- uniroot(function(candidate) {
                bounds <- upper
                bounds[k] <- candidate
                available - event(k, "upper", bounds, former_lower, corr0, null) - target
            }, c(max(-9, use_lower[k]), 9), tol = 1e-10)$root
        }
    }
    summarize <- function(effective_lower, corr, drift) {
        before_upper <- vapply(seq_len(n), event, 0.0, side = "upper", upper = upper,
                              lower = effective_lower, corr = corr, drift = drift)
        first_lower <- vapply(seq_len(n), event, 0.0, side = "lower", upper = upper,
                             lower = effective_lower, corr = corr, drift = drift)
        continuing <- before_upper - first_lower
        list(upper = I(c(1, head(continuing, -1)) - before_upper),
             lower = I(first_lower), continuing = I(continuing))
    }
    list(upper_boundaries = I(upper), lower_boundaries = I(lower),
         null = summarize(lower, corr0, null),
         calibration_null = summarize(use_lower, corr0, null),
         alternative = summarize(lower, corr1, drift))
}

package_reference <- function(case) {
    component <- as_matrix(case$weights)
    args <- list(enroll_rate = define_enroll_rate(
        duration = as_vector(case$accrual_durations), rate = as_vector(case$accrual_rates)),
        fail_rate = define_fail_rate(
            duration = c(as_vector(case$hazard_durations), 2000),
            fail_rate = as_vector(case$control_hazards), hr = as_vector(case$hazard_ratios),
            dropout_rate = as_vector(case$control_dropout)),
        ratio = case$allocation_ratio)
    times <- as_vector(case$analysis_times)
    info <- do.call(gs_info_combo, c(args, list(analysis_time = times, rho = component[, 1],
                                              gamma = component[, 2])))
    active <- do.call(rbind, lapply(case$active, unlist))
    cells <- which(active, arr.ind = TRUE)
    fh <- data.frame(rho = component[cells[, 2], 1], gamma = component[cells[, 2], 2],
                     tau = -1, test = cells[, 2], analysis = cells[, 1], analysis_time = times[cells[, 1]])
    set.seed(618L)
    projection <- do.call(gs_power_combo, c(args, list(fh_test = fh, upper = gs_b, lower = gs_b,
        upar = as_vector(case$upper), lpar = as_vector(case$lower), binding = isTRUE(case$binding), seed = 139L)))
    list(information = info, bounds = projection$bound)
}

if (sys.nframe() == 0L) {
    args <- commandArgs(trailingOnly = TRUE)
    if (length(args) != 1L) stop("usage: Rscript oracle.R cases.json")
    source(file.path(dirname(dirname(args[1])), "group_sequential_weighted_logrank", "oracle.R"))
    cases <- jsonlite::read_json(args[1], simplifyVector = FALSE)
    output <- lapply(cases, function(case) {
        info <- project_combination(case)
        result <- list(id = case$id, information = info, power = independent_crossings(case, info))
        if (isTRUE(case$public)) {
            result$gsDesign2 <- package_reference(case)
            result$reference_convention <- independent_crossings(case, info, "gsdesign2")
        }
        result
    })
    cat(jsonlite::toJSON(list(R = as.character(getRversion()), gsDesign2 = as.character(packageVersion("gsDesign2")),
                              mvtnorm = as.character(packageVersion("mvtnorm")), cases = output),
                          auto_unbox = TRUE, digits = 17, pretty = TRUE, na = "string"), "\n", sep = "")
}
