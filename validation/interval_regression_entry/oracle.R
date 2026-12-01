args <- commandArgs(trailingOnly = TRUE)
cases <- jsonlite::read_json(args[[1L]], simplifyVector = FALSE)

make_data <- function(case) {
    i <- seq_len(if (case$stratified) 80L else 64L)
    strata <- if (case$stratified) (i - 1L) %/% 40L + 1L else rep(1L, length(i))
    x <- ((i * 11L) %% 19L - 9L) / 7
    z <- as.numeric((i * 5L) %% 11L > 5L)
    time <- exp(.45 + .3 * strata - .32 * x + .21 * z + .42 * sin(i * 1.7) + .39 * cos(i * .93))
    entry <- pmin(((i * 3L) %% 11L) / 10, time * .6)
    entry[i %% 5L == 0L] <- 0
    left <- floor(time * 2) / 2
    right <- left + .5 + .5 * (i %% 9L == 0L)
    late <- left >= 4
    left[late] <- 4
    right[late] <- Inf
    left[right <= 1.5] <- 0
    exact <- i %% 7L == 0L & !late
    left[exact] <- right[exact] <- time[exact]
    w <- if (case$weighted) ifelse(i %% 29L == 0L, 0, .5 + ((i * 7L) %% 9L) / 8) else rep(1, length(i))
    data.frame(left, right, entry, x, z, strata, w)
}

# Enumerate endpoints and interiors, then merge adjacent pieces with
# identical numerator and inclusion memberships.
split_support <- function(data, case) {
    left <- data$left
    right <- data$right
    entry <- data$entry
    bounds <- unlist(case$bounds)
    times <- sort(unique(c(0, pmax(left, entry), right[is.finite(right)], entry)))
    starts <- rep(times, each = 2L)
    ends <- as.vector(rbind(times, c(times[-1L], Inf)))
    point <- is.finite(ends) & starts == ends
    representatives <- ifelse(is.finite(ends), (starts + ends) / 2, starts + 1)
    included <- outer(entry, representatives, "<")
    exact <- left == right
    event <- included &
        (outer(left, representatives, "<") | ((bounds[1L] | exact) & outer(left, representatives, "=="))) &
        (outer(right, representatives, ">") | ((bounds[2L] | exact) & outer(right, representatives, "==")))
    lo <- if (case$model == "ph") min(which(colSums(included) > 0)) else 2L
    hi <- max(which(colSums(event) > 0))
    selected <- lo:hi
    memberships <- rbind(event, included)[, selected, drop = FALSE]
    changes <- c(1L, which(colSums(memberships[, -1L, drop = FALSE] !=
                                     memberships[, -ncol(memberships), drop = FALSE]) > 0L) + 1L)
    first_atom <- selected[changes]
    last_atom <- selected[c(changes[-1L] - 1L, length(selected))]
    mass_event <- event[, first_atom, drop = FALSE]
    mass_risk <- included[, first_atom, drop = FALSE]
    list(intervals = cbind(starts[first_atom], ends[last_atom]),
         closed = cbind(point[first_atom], point[last_atom]),
         first = max.col(mass_event, ties.method = "first") - 1L,
         stop = max.col(mass_event, ties.method = "last"),
         entered = max.col(mass_risk, ties.method = "first") - 1L)
}

fit_reference <- function(data, case) {
    data <- data[data$w > 0 & (data$left > data$entry | is.finite(data$right)), , drop = FALSE]
    groups <- split(data, data$strata)
    inputs <- lapply(groups, function(d) {
        support <- split_support(d, case)
        c(support, list(design = as.matrix(d[, c("x", "z")]), weights = d$w))
    })
    sizes <- vapply(inputs, function(s) nrow(s$intervals) - 1L, integer(1))
    offsets <- 2L + cumsum(c(0L, sizes))
    n <- sum(data$w)

    transform <- function(h, lp) {
        if (case$model == "ph") {
            s <- exp(-h * exp(lp))
            list(s = s, dl = ifelse(h == Inf, 0, -h * exp(lp) * s), dh = -s * exp(lp))
        } else {
            baseline <- exp(-h)
            r <- exp(-lp)
            denom <- baseline + r * (1 - baseline)
            s <- baseline / denom
            list(s = s, dl = s * (1 - s), dh = -r * baseline / denom^2)
        }
    }

    evaluate <- function(p) {
        value <- 0
        gradient <- numeric(length(p))
        for (j in seq_along(inputs)) {
            d <- inputs[[j]]
            cols <- offsets[j] + seq_len(sizes[j])
            hazard <- c(0, cumsum(p[cols]), Inf)
            lp <- drop(d$design %*% p[1:2])
            a <- transform(hazard[d$first + 1L], lp)
            b <- transform(hazard[d$stop + 1L], lp)
            c <- transform(hazard[d$entered + 1L], lp)
            probability <- a$s - b$s
            if (any(!is.finite(probability) | probability <= 0 | c$s <= 0)) {
                return(list(value = 1e100, gradient = gradient))
            }
            value <- value - sum(d$weights * (log(probability) - log(c$s)))
            numerator <- d$weights / probability
            denominator <- d$weights / c$s
            gradient[1:2] <- gradient[1:2] - drop(crossprod(
                d$design, numerator * (a$dl - b$dl) - denominator * c$dl
            ))
            # Direct derivative with respect to each increment of the cumulative hazard.
            h <- seq_len(sizes[j])
            gradient[cols] <- -drop(crossprod(outer(d$first, h, ">="), numerator * a$dh)) +
                 drop(crossprod(outer(d$stop, h, ">="), numerator * b$dh)) +
                 drop(crossprod(outer(d$entered, h, ">="), denominator * c$dh))
        }
        list(value = value / n, gradient = gradient / n)
    }
    fn <- function(p) evaluate(p)$value
    gr <- function(p) evaluate(p)$gradient
    init <- unlist(lapply(sizes, function(k) -diff(log((k + 1L):1L / (k + 1)))))
    lower <- c(-Inf, -Inf, rep(0, length(init)))
    solutions <- lapply(c(.6, 1.8), function(multiplier) {
        solved <- nloptr::nloptr(c(0, 0, init * multiplier), fn, eval_grad_f = gr, lb = lower,
                                 opts = list(algorithm = "NLOPT_LD_SLSQP", maxeval = 4000L, ftol_rel = 1e-14))
        p <- solved$solution
        for (i in seq_len(3L)) {
            active <- seq_along(p) <= 2L | p > 1e-10 | gr(p) < 0
            p[!active] <- 0
            combine <- function(q) {
                result <- p
                result[active] <- q
                result
            }
            polished <- nlminb(p[active], function(q) fn(combine(q)), function(q) gr(combine(q))[active],
                              lower = lower[active], control = list(iter.max = 3000L, eval.max = 6000L,
                                                                   rel.tol = 2e-15, x.tol = 1e-13))
            p <- combine(polished$par)
        }
        for (i in seq_len(6L)) {
            score <- gr(p)
            active <- seq_along(p) <= 2L | p > 1e-10 | score < -1e-8
            p[!active] <- 0
            combine <- function(q) {
                result <- p
                result[active] <- q
                result
            }
            q <- p[active]
            hessian <- optimHess(q, function(q) fn(combine(q)), function(q) gr(combine(q))[active],
                                 control = list(ndeps = rep(1e-5, length(q))))
            e <- eigen(hessian, symmetric = TRUE)
            retain <- e$values > max(e$values) * 1e-9
            move <- -drop(e$vectors[, retain, drop = FALSE] %*%
                (drop(crossprod(e$vectors[, retain, drop = FALSE], score[active])) / e$values[retain]))
            if (max(abs(move)) < 1e-9) break
            for (step in 2^-(0:12)) {
                trial <- combine(pmax(lower[active], q + step * move))
                if (fn(trial) <= fn(p) + 1e-14) {
                    p <- trial
                    break
                }
            }
        }
        list(par = p, value = fn(p))
    })
    fit <- solutions[[which.min(vapply(solutions, function(sol) sol$value, numeric(1)))]]
    if (fit$value > 1e90) stop("invalid R solution")
    projected <- gr(fit$par)
    blocked <- seq_along(fit$par) > 2L & fit$par < 1e-10 & projected > 0
    fit$par[blocked] <- 0
    fit$value <- fn(fit$par)
    projected[blocked] <- pmin(0, projected[blocked])
    if (max(abs(projected)) > 3e-7) stop("R reference optimization did not reach the likelihood maximum")
    result <- lapply(seq_along(inputs), function(j) {
        d <- inputs[[j]]
        h <- c(0, cumsum(fit$par[offsets[j] + seq_len(sizes[j])]), Inf)
        lp <- sum(c(.2, 1) * fit$par[1:2])
        mass <- -diff(transform(h, lp)$s)
        prediction <- t(vapply(c(.37, .9, 1.75, 2.45, 3.67, 4.6), function(t) {
            guaranteed <- d$intervals[, 1L] > t | (d$intervals[, 1L] == t & !d$closed[, 1L])
            possible <- d$intervals[, 2L] > t
            c(sum(mass[guaranteed]), sum(mass[possible]))
        }, numeric(2)))
        list(intervals = d$intervals, closed = d$closed, mass = mass, prediction = prediction)
    })
    names(result) <- names(groups)
    list(coefficients = fit$par[1:2], log_likelihood = -n * fit$value, strata = result)
}

conditional <- function(group, times, entry) {
    t(vapply(times, function(time) {
        feasible <- lapply(seq_along(group$mass), function(i) {
            l <- group$intervals[i, 1L]
            r <- group$intervals[i, 2L]
            cuts <- sort(unique(c(l, r, entry, time)))
            finite <- cuts[is.finite(cuts)]
            mid <- (head(finite, -1L) + tail(finite, -1L)) / 2
            grid <- c(finite, mid, max(finite) + 1)
            compatible <- (grid > l | (grid == l & group$closed[i, 1L])) &
                (grid < r | (grid == r & group$closed[i, 2L]))
            loc <- grid[compatible]
            unique(ifelse(loc <= entry, 0L, ifelse(loc <= time, 1L, 2L)))
        })
        states <- as.matrix(expand.grid(feasible))
        survival <- drop((states > 0L) %*% group$mass)
        numerator <- drop((states == 2L) %*% group$mass)
        range(numerator[survival > 0] / survival[survival > 0])
    }, numeric(2)))
}

add_bootstrap <- function(data, case, original) {
    n <- nrow(data)
    plan <- list(seq_len(n), c(seq_len(n - 2L), 5L, 7L), c(3L:n, 9L, 14L))
    draws <- lapply(plan, function(draw) {
        copy <- data
        copy$w <- tabulate(draw, nbins = n)
        fit_reference(copy, case)
    })
    entry <- .68
    grid <- c(.37, .9, 1.75, 2.45, 3.67, 4.6)
    base <- original$strata[[1L]]
    boot <- lapply(draws, function(fit) {
        sample <- fit$strata[[1L]]
        cuts <- sort(unique(c(grid[1L], grid[length(grid)], entry, base$intervals, sample$intervals)))
        cuts <- cuts[cuts >= min(grid) & cuts <= max(grid)]
        mid <- (cuts[-1L] + cuts[-length(cuts)]) / 2
        full <- c(cuts, mid)
        list(coefficients = fit$coefficients, prediction = conditional(sample, grid, entry),
             supremum = max(abs(conditional(sample, full, entry) - conditional(base, full, entry))))
    })
    list(entry = entry, estimate = conditional(base, grid, entry), draws = boot,
         critical = unname(quantile(vapply(boot, function(draw) draw$supremum, numeric(1)), .95, type = 7)))
}

results <- lapply(cases, function(case) {
    data <- make_data(case)
    original <- fit_reference(data, case)
    if (!case$stratified) original$bootstrap <- add_bootstrap(data, case, original)
    original
})
names(results) <- vapply(cases, function(case) case$id, character(1))
km_data <- data.frame(entry = c(0, 0, 0, .5, .5, 1, 1, 2), exit = c(1, 2, 3, 1, 3.5, 2, 4, 4.5),
                      event = c(1, 1, 0, 1, 0, 1, 1, 0))
km_times <- c(.5, 1, 1.5, 2, 2.5, 3, 4, 4.5)
km_fit <- survival::survfit(survival::Surv(entry, exit, event) ~ 1, data = km_data)
km <- list(data = km_data, times = km_times, survival = summary(km_fit, times = km_times, extend = TRUE)$surv)
cat(jsonlite::toJSON(list(r_version = as.character(getRversion()), results = results, kaplan_meier = km),
    auto_unbox = TRUE, digits = NA, pretty = TRUE, na = "null"), "\n", sep = "")
