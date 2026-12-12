# Differentiate weighted Efron refits by sampling unit. Keep all records
# for a given person or primary sampling unit together in each perturbation.
curve_gradient <- function(analysis, unit, refit, start, stop, domain) {
    curve <- function(weight) {
        analysis$case_weight <- weight / mean(weight)
        fit <- refit(analysis)
        eta <- predict(fit, type = "lp") + analysis$known_offset
        event_times <- sort(unique(stop[domain & analysis$event == 1]))
        w <- analysis$case_weight
        hazard <- cumsum(vapply(event_times, function(t) {
            deaths <- which(domain & stop == t & analysis$event == 1)
            risk <- domain & start < t & stop >= t
            denominator <- sum(w[risk] * exp(eta[risk]))
            tied <- sum(w[deaths] * exp(eta[deaths]))
            fractions <- (seq_along(deaths) - 1) / length(deaths)
            sum(w[deaths]) * mean(1 / (denominator - fractions * tied))
        }, 1.))
        q <- c(0, hazard)[1 + findInterval(c(.75, 2, 5), event_times)] * exp(sum(coef(fit) * c(.4, -.2)))
        logS <- vapply(q, function(h) log(integrate(function(b) dnorm(b) * exp(-h * exp(sqrt(.65) * b)),
                                                   -13, 13, rel.tol = 1e-11)$value), 1.)
        c(q[-1] - q[1], logS[1] - logS[-1])
    }
    t(vapply(unique(unit), function(i) {
        delta <- 1e-4 * (unit == i)
        (curve(analysis$case_weight * (1 + delta)) - curve(analysis$case_weight * (1 - delta))) / 2e-4
    }, numeric(4)))
}
