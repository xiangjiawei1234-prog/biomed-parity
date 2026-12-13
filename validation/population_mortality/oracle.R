# Generate synthetic modern ratetables and evaluate using public survival::survexp.
args <- commandArgs(trailingOnly = TRUE)
cases <- jsonlite::read_json(args[[1L]])$cases

num <- function(x) as.numeric(unlist(x))
nullable <- function(values, missing) {
    vapply(values, function(x) if (is.null(x)) missing else x, numeric(1))
}

check_case <- function(case) {
    age <- num(case$age_breakpoints)
    calendar <- num(case$calendar_breakpoints)
    strata <- length(case$hazards[[1L]][[1L]])
    labels <- paste0("stratum", seq_len(strata))
    table <- array(
        NA_real_, c(length(age), length(calendar), strata),
        dimnames = list(age = as.character(age), year = as.character(calendar), strata = labels)
    )
    for (i in seq_along(age)) {
        for (j in seq_along(calendar)) {
            table[i, j, ] <- num(case$hazards[[i]][[j]])
        }
    }
    calendar_input <- num(case$calendar)
    calendar_type <- 2L
    if (isTRUE(case$calendar_date)) {
        calendar <- as.Date(calendar, origin = "1970-01-01")
        calendar_input <- as.Date(calendar_input, origin = "1970-01-01")
        calendar_type <- 3L
    }
    attr(table, "cutpoints") <- list(age, calendar, NULL)
    attr(table, "dimid") <- names(dimnames(table))
    attr(table, "type") <- c(2L, calendar_type, 1L)
    class(table) <- "ratetable"
    stopifnot(survival::is.ratetable(table))
    stratum <- if (is.null(case$strata)) 1L else num(case$strata) + 1L
    subjects <- data.frame(age = num(case$age), year = calendar_input, strata = labels[stratum])
    at <- function(time, method) {
        unname(survival::survexp(
            followup ~ 1, data = transform(subjects, followup = time), ratetable = table, method = method
        ))
    }
    times <- num(case$times)
    death_rates <- function(time) {
        # All positive cutpoints in the synthetic cases are 0.5 units apart or
        # more. The short right increment extracts the exact rate on its cell.
        increment <- 0.25
        (at(time + increment, "individual.h") - at(time, "individual.h")) / increment
    }
    cumulative <- t(sapply(times, at, method = "individual.h"))
    survival <- t(sapply(times, at, method = "individual.s"))
    hazards <- t(sapply(times, death_rates))
    cohort <- survival::survexp(
        ~1, data = subjects, ratetable = table, method = "ederer", times = times
    )
    stopifnot(identical(cohort$time, times))
    subjects$followup <- rep(c(0, 7, 7, 19, 13, 21), length.out=nrow(subjects))
    subjects$group <- rep(c("west", "east"), length.out=nrow(subjects))
    expected <- function(method, grouped) {
        formula <- if (grouped) followup ~ group else followup ~ 1
        fit <- survival::survexp(formula, data=subjects, ratetable=table, method=method, times=times)
        list(method=method, grouped=grouped, survival=unname(as.matrix(fit$surv)),
             at_risk=unname(as.matrix(fit$n.risk)))
    }
    estimates <- list(expected("hakulinen", FALSE), expected("conditional", FALSE),
                      expected("hakulinen", TRUE), expected("conditional", TRUE))
    weights <- num(case$weights)
    left <- nullable(case$left, 0)
    right <- nullable(case$right, Inf)
    entry <- num(case$entry)
    finish <- ifelse(is.finite(right), right, left)
    start <- pmax(left, entry)
    exact <- is.finite(right) & left == right
    interval <- is.finite(right) & !exact
    background <- rep(NA_real_, length(left))
    background[exact] <- death_rates(finish)[exact]
    background[interval] <- -expm1(
        at(start, "individual.h")[interval] - at(finish, "individual.h")[interval]
    )
    list(
        cumulative_hazard = cumulative,
        hazard = hazards,
        survival = survival,
        ederer = cohort$surv,
        followup = subjects$followup, group = subjects$group, estimates = estimates,
        weighted = colSums(t(survival) * weights) / sum(weights),
        background_hazard = background
    )
}

results <- setNames(lapply(cases, check_case), vapply(cases, function(x) x$id, character(1)))
output <- list(r = as.character(getRversion()), survival = as.character(packageVersion("survival")),
               results = results)
cat(jsonlite::toJSON(output, auto_unbox = TRUE, digits = NA, pretty = TRUE, na = "null"), "\n", sep = "")
