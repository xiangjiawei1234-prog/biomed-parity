# Independent exponential predictive densities and the public JMbayes2 EPCE.
cases <- jsonlite::fromJSON(commandArgs(TRUE)[1L], simplifyVector = FALSE)
have_joint <- requireNamespace("JMbayes2", quietly = TRUE)
vec <- function(case, name) as.numeric(unlist(case[[name]]))

cohort <- function(case, compatibility) {
    landmark <- case$landmark + if (compatibility) 1e-6 else 0
    horizon <- case$horizon + if (compatibility) 1e-6 else 0
    tt <- vec(case, "time")
    event <- vec(case, "event") == 1
    entry <- if (is.null(case$entry)) rep(0, length(tt)) else vec(case, "entry")
    included <- tt > landmark & entry <= landmark
    tstar <- pmin(tt, horizon)
    timely <- if (compatibility) tt < horizon else tt <= horizon
    cases <- included & timely & event
    censored <- included & timely & !event
    tab <- data.frame(time = tt, event = event, rate = vec(case, "rate"))
    list(
        table = tab, landmark = landmark, horizon = horizon, included = I(included),
        cases = cases, n_events = sum(cases), n_censored = sum(censored), times = I(tstar),
        gap = tstar - landmark
    )
}

standard <- function(case) {
    dat <- cohort(case, FALSE)
    log_survival <- pexp(dat$gap, rate = dat$table$rate, lower.tail = FALSE, log.p = TRUE)
    loss <- ifelse(dat$cases, -dexp(dat$gap, rate = dat$table$rate, log = TRUE), -log_survival)
    positive <- I(ifelse(dat$included, loss, 0))
    short <- vapply(vec(case, "eps"), function(eps) {
        p <- pexp(eps, rate = dat$table$rate)
        probability <- exp(log_survival)
        probability[dat$cases] <- probability[dat$cases] * (p[dat$cases] / eps)
        -mean(log(probability[dat$included]))
    }, numeric(1L))
    c(dat[c("included", "n_events", "n_censored", "times")],
      list(losses = positive, score = mean(loss[dat$included]), difference_scores = short))
}

# The installed public EPCE implementation calls predict twice at each
# subject's own time. The underlying exponential predictions are fixed.
predict_fixed_exponential <- function(object, newdata, times, times_per_id, ...) {
    stopifnot(isTRUE(times_per_id))
    ids <- unique(newdata$id)
    starts <- newdata$duration[match(ids, newdata$id)]
    stopifnot(length(ids) == length(times), all(times >= starts))
    risk <- pexp(times - starts, rate = object$rate[ids])
    list(id = rep(ids, each = 2L), pred = c(rbind(0, risk)))
}
if (have_joint) {
    registerS3method("predict", "fixed_exponential", predict_fixed_exponential, envir = asNamespace("stats"))
}

package_reference <- function(case) {
    dat <- cohort(case, TRUE)
    times <- dat$table$time
    info <- list(var_names = list(idVar = "id", Time_var = "duration", time_var = "visit",
                                 event_var = "event"), CR_MS = FALSE, type_censoring = "right")
    data <- data.frame(id = seq_along(times), duration = times, event = as.integer(dat$table$event), visit = 0)
    baseline <- structure(list(model_info = info, rate = dat$table$rate), class = c("fixed_exponential", "jm"))
    scores <- vapply(vec(case, "eps"), function(eps) {
        result <- suppressWarnings(JMbayes2::tvEPCE(baseline, newdata = data, Tstart = case$landmark,
                                                    Thoriz = case$horizon, eps = eps, cores = 1L))
        stopifnot(result$nr == sum(dat$included), result$nint == dat$n_events,
                  result$ncens == dat$n_censored)
        result$EPCE
    }, numeric(1L))
    c(dat[c("included", "n_events", "n_censored", "times")], list(difference_scores = scores))
}

out <- setNames(lapply(cases, function(case) {
    list(standard = standard(case), jmbayes2 = if (have_joint && is.null(case$entry)) package_reference(case))
}), vapply(cases, "[[", character(1L), "id"))
cat(jsonlite::toJSON(
    list(versions = list(R = as.character(getRversion()),
                         JMbayes2 = if (have_joint) as.character(packageVersion("JMbayes2"))),
         cases = out),
    digits = NA, auto_unbox = TRUE, null = "null", pretty = TRUE
), "\n", sep = "")
