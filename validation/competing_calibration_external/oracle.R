args <- commandArgs(trailingOnly = TRUE)
cases <- jsonlite::read_json(args[[1L]])
Hist <- prodlim::Hist
RNGkind("Mersenne-Twister", "Inversion", "Rejection")

incidence <- function(d, t, cause, require_support = TRUE) {
    if (!nrow(d) || (require_support && max(d$time) < t)) return(NA_real_)
    survival <- 1
    total <- 0
    for (stop in sort(unique(d$time[d$time <= t & d$status > 0]))) {
        events <- d$status[d$time == stop & d$status > 0]
        risk_set <- sum(d$time >= stop)
        total <- total + survival * sum(events == cause) / risk_set
        survival <- survival * (1 - length(events) / risk_set)
    }
    if (require_support && all(1:2 %in% d$status)) {
        fit <- prodlim::prodlim(Hist(time, status) ~ 1, data = d)
        stopifnot(abs(total - predict(fit, times = t, cause = cause)) < 1e-12)
    }
    total
}

pseudo_values <- function(d, t, cause) {
    n <- nrow(d)
    if (max(d$time) < t || n < 2L) return(rep(NA_real_, n))
    removed <- vapply(seq_len(n), function(i) incidence(d[-i, , drop = FALSE], t, cause, FALSE), numeric(1))
    last <- which(d$time == max(d$time))
    if (length(last) == 1L && d$time[last] == t && d$status[last] > 0) removed[last] <- NA_real_
    pseudo <- n * incidence(d, t, cause) - (n - 1L) * removed
    if (all(1:2 %in% d$status) && sum(d$time >= t) > 1L) {
        fit <- prodlim::prodlim(Hist(time, status) ~ 1, data = d)
        stopifnot(max(abs(pseudo - as.numeric(prodlim::jackknife(fit, times = t, cause = cause)))) < 1e-12)
    }
    pseudo
}

boot_band <- function(draws, center, level, bounds) {
    usable <- is.finite(draws)
    count <- colSums(usable)
    retained <- is.finite(center)
    complete <- if (any(retained)) rowSums(usable[, retained, drop = FALSE]) == sum(retained) else rep(FALSE, nrow(draws))
    sd <- rep(NA_real_, length(center))
    intervals <- matrix(NA_real_, length(center), 2L)
    simultaneous <- intervals
    for (j in which(retained & count >= 2L)) {
        values <- draws[usable[, j], j]
        sd[j] <- stats::sd(values)
        intervals[j, ] <- quantile(values, c((1 - level) / 2, (1 + level) / 2), names = FALSE)
    }
    if (sum(complete) >= 2) {
        distances <- abs(sweep(draws[complete, retained, drop = FALSE], 2L, center[retained], "-"))
        critical <- quantile(apply(distances, 1L, max), level, names = FALSE)
        simultaneous[retained, ] <- cbind(center[retained] - critical, center[retained] + critical)
        if (!is.null(bounds)) simultaneous[] <- pmin(bounds[2L], pmax(bounds[1L], simultaneous))
    }
    list(estimate = center, draws = unname(draws), valid_counts = unname(count), complete_count = sum(complete),
         standard_error = sd, pointwise_interval = intervals, simultaneous_interval = simultaneous)
}

reference <- function(case) {
    set.seed(case$seed)
    it <- seq_len(27L)
    develop <- data.frame(marker = (it - 14) / 9, score = 0)
    develop$score <- -.4 + 1.45 * develop$marker + .65 * sin(it * 1.9) + .37 * cos(it / 3)
    iv <- seq_len(38L)
    external <- data.frame(time = .5 + ((iv * 11 + iv %/% 7L) %% 31L) / 4,
                           status = (iv * 2 + iv %/% 5L) %% 3L, marker = (iv - 19.5) / 12)
    external$time[iv <= 3] <- c(.7, 1.2, 1.5)
    predict_fit <- function(train, visit) {
        fit <- lm(score ~ marker, develop[train, , drop = FALSE])
        plogis(unname(predict(fit, external[visit, , drop = FALSE])))
    }
    original <- predict_fit(it, iv)
    cuts <- unlist(case$cutpoints)
    if (length(cuts) == 1L) {
        p <- if (cuts == 1) numeric(0) else seq_len(cuts - 1L) / cuts
        cuts <- unique(c(0, quantile(original, p, names = FALSE), 1))
    }
    to_calibration <- function(visit, risks) {
        d <- external[visit, , drop = FALSE]
        membership <- cut(risks, cuts, include.lowest = TRUE, labels = FALSE)
        by_group <- split(seq_along(visit), factor(membership, levels = seq_len(length(cuts) - 1L)))
        predicted <- unname(vapply(by_group, function(ids) if (length(ids)) mean(risks[ids]) else NA_real_, numeric(1)))
        if (case$estimator == "local") {
            pseudo <- NULL
            observed <- vapply(by_group, function(ids) incidence(d[ids, , drop = FALSE], case$horizon, case$cause), numeric(1))
        } else {
            pseudo <- pseudo_values(d, case$horizon, case$cause)
            observed <- vapply(by_group, function(ids) if (length(ids)) mean(pseudo[ids]) else NA_real_, numeric(1))
        }
        list(horizon = case$horizon, predicted = predicted, observed = unname(observed), observations = unname(lengths(by_group)),
             cutpoints = cuts, pseudo_values = pseudo, bandwidth = NULL)
    }
    point <- to_calibration(iv, original)
    B <- 10L
    train <- if (case$resample == "validation") replicate(B, it, simplify = FALSE) else
        replicate(B, sample(it, replace = TRUE), simplify = FALSE)
    visit <- if (case$resample == "training") replicate(B, iv, simplify = FALSE) else
        c(replicate(B - 1L, sample(iv, replace = TRUE), simplify = FALSE), list(rep(1L, length(iv))))
    draws <- Map(function(i, j) {
        risks <- if (case$resample == "validation") original[j] else predict_fit(i, j)
        to_calibration(j, risks)
    }, train, visit)
    predicted <- do.call(rbind, lapply(draws, "[[", "predicted"))
    observed <- do.call(rbind, lapply(draws, "[[", "observed"))
    obs_bounds <- if (case$estimator == "local") c(0, 1) else NULL
    gap_bounds <- if (case$estimator == "local") c(-1, 1) else NULL
    idx <- function(x) unname(do.call(rbind, x) - 1L)
    list(development = develop, external = external, point = point,
         supplied_training = if (case$resample == "validation") NULL else idx(train),
         supplied_validation = if (case$resample == "training") NULL else idx(visit),
         training_indices = idx(train), validation_indices = idx(visit),
         predicted = boot_band(predicted, point$predicted, case$confidence_level, c(0, 1)),
         observed = boot_band(observed, point$observed, case$confidence_level, obs_bounds),
         gap = boot_band(observed - predicted, point$observed - point$predicted, case$confidence_level, gap_bounds))
}

out <- setNames(lapply(cases, reference), vapply(cases, "[[", "", "id"))
cat(jsonlite::toJSON(list(R = as.character(getRversion()), prodlim = as.character(packageVersion("prodlim")),
    results = out), auto_unbox = TRUE, digits = NA, null = "null", na = "null", dataframe = "columns",
    pretty = TRUE), "\n", sep = "")
