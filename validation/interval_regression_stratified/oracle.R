args <- commandArgs(trailingOnly = TRUE)
if (length(args) != 1L) stop("Usage: Rscript oracle.R cases.json")
cases <- jsonlite::read_json(args[[1L]], simplifyVector = FALSE)

inputs <- function(case) {
    i <- seq_len(36L * case$groups)
    g <- rep(seq_len(case$groups), each = 36L)
    x <- ((i * 7L) %% 17L - 8L) / 6
    z <- as.numeric((i * 3L) %% 13L > 6L)
    age <- exp(.7 + .31 * g - .31 * x + .22 * z + .41 * sin(i * 1.7) + .36 * cos(i * .93))
    left <- floor(age * 2) / 2
    right <- left + .5 + .5 * (i %% 5L == 0L)
    late <- left >= 3.5 + .5 * g
    left[late] <- 3.5 + .5 * g[late]
    right[late] <- Inf
    left[right <= 1 + .5 * g] <- 0
    exact <- i %% 7L == 0L & left > 0 & !late
    left[exact] <- right[exact] <- age[exact]
    w <- if (case$weighted) .5 + ((i * 11L) %% 9L) / 8 else rep(1, length(i))
    w[case$weighted & i %% 29L == 0L] <- 0
    list(left = left, right = right, x = cbind(x, z), g = g, w = w, cluster = (i - 1L) %/% 3L)
}

# Enumerate singletons and open gaps, then keep maximal sets of observations.
support <- function(left, right, bounds) {
    times <- sort(unique(c(left, right[is.finite(right)])))
    starts <- rep(times, each = 2L)
    ends <- as.vector(rbind(times, c(times[-1L], Inf)))
    closed <- starts == ends
    points <- ifelse(is.finite(ends), (starts + ends) / 2, starts + 1)
    membership <- outer(left, points, "<") & outer(right, points, ">")
    membership <- membership |
        (outer(left, points, "==") & outer(right, points, ">") & bounds[1L]) |
        (outer(right, points, "==") & outer(left, points, "<") & bounds[2L]) |
        (outer(left, points, "==") & outer(right, points, "=="))
    keys <- apply(membership, 2L, paste, collapse = " ")
    representatives <- which(!duplicated(keys) & colSums(membership) > 0)
    keep <- vapply(representatives, function(i) {
        !any(colSums(membership[membership[, i], , drop = FALSE]) == sum(membership[, i]) &
             colSums(membership) > sum(membership[, i]))
    }, logical(1))
    selected <- representatives[keep]
    endpoints <- t(vapply(selected, function(i) range(which(keys == keys[i])), integer(2)))
    active <- membership[, selected, drop = FALSE]
    list(intervals = cbind(starts[endpoints[, 1L]], ends[endpoints[, 2L]]),
         closed = cbind(closed[endpoints[, 1L]], closed[endpoints[, 2L]]),
         first = max.col(active, ties.method = "first"),
         stop = max.col(active, ties.method = "last") + 1L)
}

link_survival <- function(survival, eta, model) {
    if (model == "ph") survival^exp(eta) else plogis(qlogis(survival) + eta)
}

# Optimize log mass contrasts and slopes jointly with explicit finite support.
joint_fit <- function(data, weights, case) {
    groups <- lapply(sort(unique(data$g[weights > 0])), function(level) {
        rows <- weights > 0 & data$g == level
        c(support(data$left[rows], data$right[rows], case$bounds),
          list(x = data$x[rows, , drop = FALSE], weights = weights[rows], level = level))
    })
    sizes <- vapply(groups, function(g) nrow(g$intervals) - 1L, integer(1))
    offsets <- 2L + cumsum(c(0L, sizes))
    conditional <- function(b, theta, group, derivatives = FALSE) {
        logs <- c(theta, 0)
        mass <- exp(logs - max(logs))
        mass <- mass / sum(mass)
        survival <- c(1, rev(cumsum(rev(mass)))[-1L], 0)
        k <- length(mass)
        if (!derivatives) return(survival)
        eta <- drop(group$x %*% b)
        n <- length(eta)
        endpoints <- c(group$first, group$stop)
        s <- survival[endpoints]
        eta <- rep(eta, 2L)
        pred <- link_survival(s, eta, case$model)
        inside <- s > 0 & s < 1
        d_eta <- d_s <- numeric(length(s))
        if (case$model == "ph") {
            d_eta[inside] <- log(s[inside]) * pred[inside] * exp(eta[inside])
            d_s[inside] <- pred[inside] * exp(eta[inside]) / s[inside]
        } else {
            d_eta[inside] <- pred[inside] * (1 - pred[inside])
            d_s[inside] <- d_eta[inside] / (s[inside] * (1 - s[inside]))
        }
        lo <- seq_len(n)
        hi <- n + lo
        prob <- pred[lo] - pred[hi]
        if (any(!is.finite(prob) | prob <= 0)) return(NULL)
        ratio <- group$weights / prob
        d_mass <- sweep(outer(endpoints, seq_len(k - 1L), "<=") - s, 2L, mass[-k], "*")
        score <- c(crossprod(group$x, (d_eta[lo] - d_eta[hi]) * ratio),
                   colSums((d_mass[lo, , drop = FALSE] * d_s[lo] -
                            d_mass[hi, , drop = FALSE] * d_s[hi]) * ratio))
        list(ll = sum(group$weights * log(prob)), score = score)
    }
    evaluate <- function(par) {
        value <- 0
        gradient <- numeric(length(par))
        for (i in seq_along(groups)) {
            j <- offsets[i] + seq_len(sizes[i])
            out <- conditional(par[1:2], par[j], groups[[i]], TRUE)
            if (is.null(out)) return(list(value = 1e10, gradient = gradient))
            value <- value - out$ll
            gradient[1:2] <- gradient[1:2] - out$score[1:2]
            gradient[j] <- -out$score[-(1:2)]
        }
        list(value = value, gradient = gradient)
    }
    fit <- optim(numeric(tail(offsets, 1L)), function(par) evaluate(par)$value,
                 function(par) evaluate(par)$gradient, method = "BFGS",
                 control = list(reltol = 5e-15, maxit = 4000L))
    if (fit$convergence != 0L || max(abs(evaluate(fit$par)$gradient)) > 3e-5) stop("joint R optimizer failed")
    profiles <- rbind(c(0, 0), c(.3, 1))
    fitted <- lapply(seq_along(groups), function(i) {
        group <- groups[[i]]
        j <- offsets[i] + seq_len(sizes[i])
        survival <- conditional(fit$par[1:2], fit$par[j], group)
        curves <- outer(survival, drop(profiles %*% fit$par[1:2]), link_survival, model = case$model)
        list(level = group$level, intervals = group$intervals, closed = group$closed, survival = curves)
    })
    list(coefficients = fit$par[1:2], log_likelihood = -fit$value, strata = fitted)
}

plan <- function(size, eligible, seed) {
    positions <- integer(size)
    for (j in seq_len(size)) {
        seed <- (seed * 25173 + 13849) %% 65521
        positions[j] <- eligible[1 + seed %% length(eligible)]
    }
    positions
}

group_bounds <- function(group, grid) {
    mass <- -diff(group$survival[, 2L])
    lapply(grid, function(t) {
        guaranteed <- group$intervals[, 1L] > t |
            (group$intervals[, 1L] == t & !group$closed[, 1L])
        possible <- group$intervals[, 2L] > t
        c(sum(mass[guaranteed]), sum(mass[possible]))
    })
}

survival_bounds <- function(fit, grid) lapply(fit$strata, group_bounds, grid = grid)

# For these cases one interior point between successive endpoints reproduces
# the whole open segment. Keep the endpoints themselves for exact-time bounds.
supremum <- function(base, refit, window, transform) {
    max(vapply(seq_along(base$strata), function(i) {
        original <- base$strata[[i]]
        draw <- refit$strata[[i]]
        support <- c(original$intervals, draw$intervals)
        knots <- sort(unique(c(window[1L], support[support > window[1L] & support < window[2L]], window[2L])))
        interiors <- (head(knots, -1L) + tail(knots, -1L)) / 2
        interiors[is.infinite(interiors)] <- head(knots, -1L)[is.infinite(interiors)] + 1
        grid <- c(knots, interiors)
        center <- unlist(group_bounds(original, grid))
        sample <- unlist(group_bounds(draw, grid))
        max(abs(transform(sample) - transform(center)))
    }, numeric(1)))
}

evaluate <- function(case) {
    case$bounds <- unlist(case$bounds)
    data <- inputs(case)
    main <- joint_fit(data, data$w, case)
    if (case$groups == 1L) {
        frame <- data.frame(left = data$left, right = data$right, x = data$x[, 1L], z = data$x[, 2L])
        ref <- icenReg::ic_sp(cbind(left, right) ~ x + z, frame, model = case$model,
                              B = as.integer(case$bounds), weights = data$w)
        curves <- icenReg::getSCurves(ref, newdata = data.frame(x = c(0, .3), z = c(0, 1)))
        main$public <- list(coefficients = unname(coef(ref)), log_likelihood = ref$llk,
                            intervals = unname(curves$Tbull_ints[-1L, , drop = FALSE]),
                            survival = unname(do.call(cbind, curves$S_curves)))
    } else {
        cluster <- case$resampling == "cluster"
        grid <- c(.75, 1.75, 2.65, 3.5, 5.8)
        window <- c(case$prediction_range[[1L]], if (is.null(case$prediction_range[[2L]])) Inf
                    else case$prediction_range[[2L]])
        transform <- if (case$prediction_transform == "identity") identity else function(x) asin(sqrt(pmin(1, pmax(0, x))))
        main$prediction <- survival_bounds(main, grid)
        main$draws <- lapply(c(81L, 137L, 711L, 1097L, 2113L), function(seed) {
            if (cluster) {
                n <- length(unique(data$cluster))
                indices <- plan(n, seq_len(n), seed)
                weights <- data$w * tabulate(indices, n)[data$cluster + 1L]
            } else {
                indices <- plan(ceiling(sum(data$w)), which(data$w > 0), seed)
                weights <- tabulate(indices, length(data$w))
            }
            refit <- joint_fit(data, weights, case)
            list(coefficients = refit$coefficients, prediction = survival_bounds(refit, grid),
                 supremum = supremum(main, refit, window, transform))
        })
        critical <- unname(quantile(vapply(main$draws, function(draw) draw$supremum, numeric(1)), .95, type = 7))
        query <- c(.93, 2.51, 4.2)
        point <- survival_bounds(main, query)
        limits <- if (case$prediction_transform == "identity") {
            list(lower = lapply(point, function(group) lapply(group, function(s) pmax(0, s - critical))),
                 upper = lapply(point, function(group) lapply(group, function(s) pmin(1, s + critical))))
        } else {
            list(lower = lapply(point, function(group) lapply(group, function(s) sin(pmax(0, transform(s) - critical))^2)),
                 upper = lapply(point, function(group) lapply(group, function(s) sin(pmin(pi / 2, transform(s) + critical))^2)))
        }
        main$continuous <- c(list(critical = critical, query = query, estimate = point), limits)
    }
    main
}

results <- lapply(cases, evaluate)
names(results) <- vapply(cases, function(case) case$id, character(1))
cat(jsonlite::toJSON(list(r_version = as.character(getRversion()),
    icenReg = as.character(packageVersion("icenReg")), results = results),
    auto_unbox = TRUE, digits = NA, pretty = TRUE, na = "null"), "\n", sep = "")
