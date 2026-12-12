evaluate <- function(entry_model) {
    set.seed(if (entry_model) 6143 else 5821)
    n <- 56L
    x <- rnorm(n)
    group <- rep(1:2, each = n / 2)
    start <- if (entry_model) floor(4 * runif(n, 0, 1.2)) / 4 else rep(0, n)
    stratum <- if (entry_model) rep(1:2, length.out = n) else rep(1L, n)
    weight <- if (entry_model) rep(c(.75, 1.25, 1.5, 1), length.out = n) else rep(1, n)
    offset <- if (entry_model) .27 * cos(seq_len(n) / 4) else rep(0, n)
    slope <- .32 + .65 * sin(seq_len(n) / 8)
    z <- if (entry_model) matrix(slope, ncol = 1L) else model.matrix(~ 0 + factor(group))
    kernel <- if (entry_model) matrix(1, 1, 1) else matrix(c(1, .34, .34, 1), 2, 2)
    multiplier <- if (entry_model) .73 else 1.08
    covariance <- multiplier * kernel
    precision <- solve(covariance)
    q <- ncol(z)
    frailty <- if (entry_model) .85 else c(.46, -.37)
    event_time <- rexp(n, rate = .45 * exp(.32 * x + offset + drop(z %*% frailty)))
    censor <- rexp(n, rate = .16)
    stop <- ceiling(4 * (start + pmin(event_time, censor))) / 4
    event <- event_time <= censor
    ties <- if (entry_model) "efron" else "breslow"
    sets <- lapply(unique(stratum), function(group) {
        times <- sort(unique(stop[event & stratum == group]))
        lapply(times, function(time) list(
            risk = which(start < time & stop >= time & stratum == group),
            deaths = which(event & stop == time & stratum == group)))
    })
    partial <- function(beta, random) {
        eta <- x * beta + drop(z %*% random) + offset
        sum(vapply(unlist(sets, recursive = FALSE), function(set) {
            log_risk <- log(weight[set$risk]) + eta[set$risk]
            maximum <- max(log_risk)
            risk <- sum(exp(log_risk - maximum))
            d <- set$deaths
            fraction <- if (ties == "efron") seq(0, length(d) - 1L) / length(d) else 0
            removed <- sum(exp(log(weight[d]) + eta[d] - maximum))
            sum(weight[d] * eta[d]) - sum(weight[d]) * mean(log(risk - fraction * removed) + maximum)
        }, numeric(1)))
    }
    loss <- function(par) -partial(par[1], par[-1]) + drop(crossprod(par[-1], precision %*% par[-1])) / 2
    fit <- optim(rep(0, q + 1), loss, method = "BFGS", control = list(reltol = 1e-14))
    stopifnot(fit$convergence == 0L)
    information <- optimHess(fit$par, loss, control = list(ndeps = rep(1e-4, q + 1)))
    random_information <- information[-1, -1, drop = FALSE]
    approximate <- -fit$value - sum(log(diag(chol(covariance)))) - sum(log(diag(chol(random_information))))
    # For two random intercepts the common shift cancels, leaving a scalar
    # normal integral in the contrast. The explicit slope is scalar already.
    sd <- sqrt(if (entry_model) covariance[1, 1] else drop(c(1, -1) %*% covariance %*% c(1, -1)))
    integrated <- integrate(Vectorize(function(u) {
        effects <- if (entry_model) u else c(u, 0)
        exp(partial(fit$par[1], effects) - approximate) * dnorm(u, sd = sd)
    }), -12 * sd, 12 * sd, rel.tol = 1e-11)
    probes <- matrix(seq(-4, 4, length.out = 5 * q), nrow = 5)
    probe_loglik <- apply(probes, 1, function(value) partial(fit$par[1], value))
    reference <- data.frame(start, stop, event, weight, stratum,
                            eta = x * fit$par[1] + drop(z %*% fit$par[-1]) + offset)
    curves <- lapply(split(reference, reference$stratum), function(rows) {
        model <- survival::coxph(survival::Surv(start, stop, event) ~ offset(eta),
                                data = rows, weights = weight, ties = ties)
        survival::survfit(model, newdata = data.frame(eta = 0), se.fit = FALSE)
    })
    times <- c(0, .5, 1.25, 2.5, 4, 7.5)
    profile <- data.frame(x = c(-.2, .2, 1, -1), entry = c(0, 1, 2.25, .75), offset = c(.1, .3, 0, -.24),
                          stratum = if (entry_model) c(1, 2, 2, 1) else rep(1, 4), group = c(1, 2, 1, 2))
    profile_z <- if (entry_model) matrix(c(-.6, 0, .55, 1), ncol = 1) else model.matrix(~ 0 + factor(profile$group))
    profile_eta <- profile$x * fit$par[1] + drop(profile_z %*% fit$par[-1]) + profile$offset
    hazard_at <- function(curve, query) {
        c(0, curve$cumhaz)[1 + findInterval(query, curve$time)]
    }
    cumulative <- t(vapply(seq_len(nrow(profile)), function(i) {
        curve <- curves[[as.character(profile$stratum[i])]]
        pmax(0, hazard_at(curve, times) - hazard_at(curve, profile$entry[i])) * exp(profile_eta[i])
    }, numeric(length(times))))
    # The R survival kernel accepts the inverse joint penalized information.
    # Each new profile uses one counting-process interval starting at its entry.
    joint <- solve(information)
    interval_curves <- survival::coxsurv.fit(
        ctype = if (entry_model) 2 else 1, stype = 2, se.fit = TRUE, varmat = joint, cluster = NULL,
        y = survival::Surv(start, stop, event), x = cbind(x, z), wt = weight, risk = exp(reference$eta),
        position = NULL, strata = stratum, oldid = NULL,
        y2 = survival::Surv(profile$entry, rep(max(times) + 1, nrow(profile)), rep(0, nrow(profile))),
        x2 = cbind(profile$x, profile_z), risk2 = exp(profile_eta), strata2 = factor(profile$stratum),
        id2 = seq_len(nrow(profile)), unlist = FALSE
    )
    intervals <- lapply(interval_curves, function(curve) {
        i <- 1L + findInterval(times, curve$time)
        h <- c(0, curve$cumhaz)[i]
        se <- c(0, curve$std.err)[i]
        stopifnot(all(is.finite(se)))
        surv <- exp(-h)
        bounds <- survival:::survfit_confint(surv, se, logse = TRUE, conf.type = "log-log", conf.int = .90)
        list(cumulative = h, hazard_se = se, survival_se = surv * se, lower = bounds$lower, upper = bounds$upper)
    })
    v <- rowSums((profile_z %*% covariance) * profile_z)
    marginal_eta <- profile$x * fit$par[1] + profile$offset
    marginal <- t(vapply(seq_len(nrow(profile)), function(i) {
        curve <- curves[[as.character(profile$stratum[i])]]
        probability <- function(hazard) {
            if (hazard == 0) return(1)
            integrate(function(z) dnorm(z) * exp(-hazard * exp(marginal_eta[i] + sqrt(v[i]) * z)),
                      -13, 13, rel.tol = 1e-11)$value
        }
        relative <- pmin(1, vapply(hazard_at(curve, times), probability, 1.) /
                            probability(hazard_at(curve, profile$entry[i])))
        relative
    }, numeric(length(times))))
    baseline <- unname(lapply(curves, function(curve) {
        event_rows <- curve$n.event > 0
        list(times = I(curve$time[event_rows]), hazard = I(curve$cumhaz[event_rows]))
    }))
    # Differentiate the entire ratio numerically, including recalculated risk
    # denominators and separate baseline noise before and after entry.
    marginal_intervals <- lapply(seq_len(nrow(profile)), function(i) {
        risk_sets <- sets[[profile$stratum[i]]]
        event_times <- vapply(risk_sets, function(s) stop[s$deaths[1]], 1.)
        risk_moments <- function(par) {
            wrisk <- weight * exp(x * par[1] + drop(z %*% par[-1]) + offset)
            vapply(risk_sets, function(s) {
                d <- s$deaths
                frac <- if (ties == "efron") (seq_along(d) - 1) / length(d) else 0
                inv <- 1 / (sum(wrisk[s$risk]) - frac * sum(wrisk[d]))
                sum(weight[d]) * c(mean(inv), mean(inv^2))
            }, numeric(2))
        }
        moments <- risk_moments(fit$par)
        before <- event_times <= profile$entry[i]
        curve <- function(param) {
            par <- param[seq_along(fit$par)]
            jumps <- risk_moments(par)[1, ]
            initial <- if (any(before)) sum(jumps[before]) + param[length(par) + 1] else 0
            eta <- par[1] * profile$x[i] + profile$offset[i]
            logS <- function(h) log(integrate(function(b) dnorm(b) * exp(-h * exp(eta + sqrt(v[i]) * b)),
                                              -13, 13, rel.tol = 1e-12)$value)
            vapply(times, function(t) {
                after <- !before & event_times <= t
                if (!any(after)) return(0.)
                logS(initial) - logS(initial + sum(jumps[after]) + param[length(par) + 2])
            }, 1.)
        }
        center <- c(fit$par, 0, 0)
        grad <- vapply(seq_along(center), function(k) {
            delta <- numeric(length(center))
            delta[k] <- 1e-5
            (curve(center + delta) - curve(center - delta)) / 2e-5
        }, numeric(length(times)))
        G <- grad[, seq_along(fit$par), drop = FALSE]
        beforevar <- sum(moments[2, before])
        aftervar <- vapply(times, function(t) sum(moments[2, !before & event_times <= t]), 1.)
        se <- sqrt(rowSums((G %*% joint) * G) + grad[, ncol(grad) - 1]^2 * beforevar +
                   grad[, ncol(grad)]^2 * aftervar)
        C <- curve(center)
        r <- ifelse(C > 0, qnorm(.95) * se / C, 0)
        list(hazard_se = se, survival_se = se * exp(-C), lower = exp(-C * exp(r)), upper = exp(-C * exp(-r)))
    })
    prediction <- list(times = times, profiles = as.list(profile), z = unname(profile_z), eta = profile_eta,
                       cumulative = unname(cumulative), survival = unname(exp(-cumulative)), baseline = baseline,
                       marginal = unname(marginal), variance = v, joint_covariance = unname(joint),
                       intervals = unname(intervals), marginal_intervals = marginal_intervals)
    package <- NULL
    if (!entry_model && requireNamespace("coxme", quietly = TRUE)) {
        input <- data.frame(time = stop, event = event, x = x, site = factor(group))
        methods <- c("control", "direct")
        package <- setNames(lapply(methods, function(method) {
            set.seed(6073)
            ref <- coxme::coxme(
                survival::Surv(time, event) ~ x + (1 | site), input, ties = "breslow",
                varlist = coxme::coxmeMlist(list(kernel)), vfixed = multiplier, refine.n = 16000L,
                control = coxme::coxme.control(refine.method = method, eps = 1e-10),
            )
            unname(ref$refine)
        }), methods)
    }
    list(id = if (entry_model) "entry_weighted_efron" else "cluster_breslow", time = stop, event = event,
         start = start, stratum = stratum, weight = weight, offset = offset, x = unname(matrix(x, ncol = 1)),
         z = unname(z), group = group, covariance_kernel = unname(kernel), scale = multiplier, ties = ties,
         parameters = fit$par, laplace = approximate, correction = log(integrated$value),
         probes = unname(probes), probe_loglik = probe_loglik, package = package, prediction = prediction)
}

log_marginal <- function(log_risk, variance) {
    sigma <- sqrt(variance)
    log_density <- function(z) dnorm(z, log = TRUE) - exp(log_risk + sigma * z)
    derivative <- function(log_hazard) log_hazard - log_risk + variance * exp(log_hazard)
    log_peak_hazard <- uniroot(derivative, c(min(log_risk, 0) - 30, max(log_risk, 0)), tol = 1e-13)$root
    center <- -sigma * exp(log_peak_hazard)
    height <- log_density(center)
    # Scale each segment by the peak log density so tiny absolute probabilities
    # can be compared on the log scale. Segment boundaries resolve steep hazards.
    spread <- 1 / sqrt(1 - center * sigma)
    cuts <- sort(unique(c(center - 14, center - 4 * spread, center, center + 4 * spread, center + 14,
                          (c(-16, -4, 1, 6) - log_risk) / sigma)))
    cuts <- cuts[cuts >= center - 14 & cuts <= center + 14]
    integral <- sum(vapply(seq_len(length(cuts) - 1L), function(i) {
        integrate(function(z) exp(log_density(z) - height), cuts[i], cuts[i + 1L],
                  abs.tol = 1e-14, rel.tol = 1e-12)$value
    }, 1.))
    log(integral) + height
}
probes <- list(log_risk = c(-20, -2, 1, 20, 200, 500, -1000, 0, 20, -2),
               variance = c(1.4, 12, 3, 2, 4, 85, 1e5, 85, 1000, 1e5))
probes$log_survival <- mapply(log_marginal, probes$log_risk, probes$variance)
cat(jsonlite::toJSON(list(cases = list(evaluate(FALSE), evaluate(TRUE)), marginal_probes = probes),
                     digits = 16, auto_unbox = TRUE,
                     pretty = TRUE), "\n", sep = "")
