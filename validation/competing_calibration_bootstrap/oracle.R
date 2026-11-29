args <- commandArgs(trailingOnly = TRUE)
stopifnot(length(args) == 1L)
cases <- jsonlite::read_json(args[[1L]], simplifyVector = FALSE)
Hist <- prodlim::Hist

incidence <- function(d, horizon, cause, require_support = TRUE) {
    if (!nrow(d) || (require_support && max(d$time) < horizon)) return(NA_real_)
    survival <- 1
    total <- 0
    for (t in sort(unique(d$time[d$time <= horizon & d$status > 0]))) {
        risk <- sum(d$time >= t)
        failures <- d$status[d$time == t & d$status > 0]
        total <- total + survival * sum(failures == cause) / risk
        survival <- survival * (1 - length(failures) / risk)
    }
    if (require_support && all(1:2 %in% d$status)) {
        public <- predict(prodlim::prodlim(Hist(time, status) ~ 1, data = d), times = horizon, cause = cause)
        stopifnot(abs(total - public) < 1e-13)
    }
    total
}

pseudovalues <- function(d, horizon, cause) {
    n <- nrow(d)
    if (max(d$time) < horizon) return(rep(NA_real_, n))
    full <- incidence(d, horizon, cause)
    removed <- vapply(seq_len(n), function(i) {
        incidence(d[-i, , drop = FALSE], horizon, cause, require_support = FALSE)
    }, numeric(1))
    last <- which(d$time == max(d$time))
    if (length(last) == 1L && d$time[last] <= horizon && d$status[last] > 0) removed[last] <- NA_real_
    points <- n * full - (n - 1) * removed
    if (all(1:2 %in% d$status) && sum(d$time >= horizon) > 1L) {
        public <- prodlim::jackknife(prodlim::prodlim(Hist(time, status) ~ 1, data = d),
                                   times = horizon, cause = cause)
        stopifnot(max(abs(points - as.numeric(public))) < 1e-12)
    }
    points
}

reference <- function(case) {
    set.seed(case$seed)
    rows <- seq_len(57L)
    d <- data.frame(time = .8 + ((rows * 11 + rows %/% 7L) %% 30L) / 4,
                    status = (rows + rows %/% 5L) %% 3L,
                    risk = c(.08, .17, .25, .29, .48, .56, .67, .73, .81)[1 + ((rows * 7L) %% 9L)])
    if (isTRUE(case$short_high_risk)) d$time[d$risk > .77] <- 1 + rows[d$risk > .77] %% 5L / 3
    if (case$method == "quantile") {
        q <- unlist(case$groups)
        cuts <- if (length(q) > 1L) q else unique(quantile(d$risk, seq(0, 1, length.out = q + 1L)))
        group <- if (length(unique(d$risk)) <= length(cuts)) factor(d$risk) else cut(d$risk, cuts, include.lowest = TRUE)
        members <- split(rows, group)
        predicted <- vapply(members, function(ids) mean(d$risk[ids]), numeric(1))
    } else {
        neighborhoods <- prodlim::neighborhood(d$risk, bandwidth = case$bandwidth)
        ranges <- cumsum(c(0, neighborhoods$size.nbh))
        members <- lapply(seq_len(neighborhoods$nu), function(i) {
            neighborhoods$neighbors[seq.int(ranges[i] + 1, ranges[i + 1])]
        })
        predicted <- neighborhoods$values
    }
    estimate <- function(indices) {
        data <- d[indices, , drop = FALSE]
        if (case$estimator == "local") {
            vapply(members, function(ids) incidence(data[indices %in% ids, , drop = FALSE], case$horizon, case$cause),
                   numeric(1))
        } else {
            pv <- pseudovalues(data, case$horizon, case$cause)
            vapply(members, function(ids) mean(pv[indices %in% ids]), numeric(1))
        }
    }
    original <- estimate(rows)
    samples <- c(replicate(15L, sample(rows, replace = TRUE), simplify = FALSE),
                 list(rep(which.min(d$time), length(rows))))
    result <- t(vapply(samples, estimate, numeric(length(original))))
    finite <- is.finite(result)
    covered <- is.finite(original)
    tail <- (1 - case$confidence_level) / 2
    count <- colSums(finite)
    complete <- if (any(covered)) apply(result[, covered, drop = FALSE], 1L, function(x) all(is.finite(x))) else rep(FALSE, length(samples))
    errors <- rep(NA_real_, length(original))
    pointwise <- simultaneous <- matrix(NA_real_, nrow = length(original), ncol = 2)
    for (j in which(count >= 2 & covered)) {
        v <- result[finite[, j], j]
        errors[j] <- sd(v)
        pointwise[j, ] <- quantile(v, c(tail, 1 - tail), names = FALSE)
    }
    if (sum(complete) >= 2) {
        differences <- abs(sweep(result[complete, covered, drop = FALSE], 2L, original[covered]))
        critical <- quantile(apply(differences, 1L, max), case$confidence_level, names = FALSE)
        simultaneous[covered, ] <- cbind(original[covered] - critical, original[covered] + critical)
        if (case$estimator == "local") simultaneous[] <- pmin(1, pmax(0, simultaneous))
    }
    list(id = case$id, time = d$time, status = d$status, risks = d$risk,
         bootstrap_indices = do.call(rbind, samples) - 1L,
         expected = list(observed = unname(original), predicted = unname(predicted),
                         observations = unname(lengths(members)), draws = unname(result),
                         valid_counts = unname(count), complete_count = sum(complete),
                         standard_error = errors, pointwise_interval = pointwise, simultaneous_interval = simultaneous))
}

cat(jsonlite::toJSON(list(prodlim_version = as.character(packageVersion("prodlim")), cases = lapply(cases, reference)),
                     auto_unbox = TRUE, digits = NA, pretty = TRUE, na = "null"))
