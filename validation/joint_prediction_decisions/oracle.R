# Independent interval-weighted utility and public JMbayes2 decision methods.
cases <- jsonlite::fromJSON(commandArgs(TRUE)[1L], simplifyVector = FALSE)
have_joint <- requireNamespace("JMbayes2", quietly = TRUE)
vec <- function(case, field) as.numeric(unlist(case[[field]]))

input <- function(case, compatibility, weighting) {
    tt <- vec(case, "time")
    event <- vec(case, "event") != 0
    entry <- if (is.null(case$entry)) rep(0, length(tt)) else vec(case, "entry")
    shift <- if (compatibility) 1e-6 else 0
    landmark <- case$landmark + shift
    horizon <- case$horizon + shift
    included <- tt > landmark & if (compatibility) entry < landmark else entry <= landmark
    cohort <- data.frame(time = tt[included], event = event[included], entry = entry[included])
    case_event <- cohort$event & if (compatibility) cohort$time < horizon else cohort$time <= horizon
    censored <- !cohort$event & if (compatibility) cohort$time < horizon else cohort$time <= horizon
    after <- cohort$time > horizon
    residual <- vec(case, "censored_risks")
    external <- rep(NA_real_, length(residual))
    external[which(included)[censored]] <- residual[which(included)[censored]]
    case_weight <- as.numeric(case_event)
    control_weight <- as.numeric(after)
    if (weighting == "model-based") {
        case_weight[censored] <- residual[included][censored]
        control_weight[censored] <- 1 - residual[included][censored]
    } else {
        km <- survival::survfit(survival::Surv(entry, time, !event) ~ 1, data = cohort,
                                timefix = compatibility)
        G <- function(t, before = FALSE) c(1, km$surv)[1 + findInterval(t, km$time, left.open = before)]
        case_weight[case_event] <- 1 / G(cohort$time[case_event], before = !compatibility)
        control_weight[after] <- 1 / G(horizon)
    }
    to_input <- function(values) {
        result <- numeric(length(tt))
        result[included] <- values
        I(result)
    }
    list(included = I(included), n_events = sum(case_event), n_censored = sum(censored),
         risk = vec(case, "risks")[included], case_weights = to_input(case_weight),
         control_weights = to_input(control_weight), response = tt, status = as.integer(event),
         entry = entry, external = external)
}

manual <- function(case, data, risks) {
    shape <- vec(case, "beta_shape")
    thresholds <- vec(case, "thresholds")
    cases_weight <- data$case_weights[data$included]
    controls_weight <- data$control_weights[data$included]
    n <- length(risks)
    ec <- function(pt) {
        treat <- risks > pt
        sum(pt * controls_weight[treat] + 0) / n + sum((1 - pt) * cases_weight[!treat]) / n
    }
    benefit <- function(pt) {
        treat <- risks > pt
        sum(cases_weight[treat] - controls_weight[treat] * pt / (1 - pt)) / n
    }
    breaks <- sort(unique(c(0, risks, 1)))
    weighted <- sum(vapply(seq_len(length(breaks) - 1L), function(j) {
        # Fix the class assignments within each interval and integrate smooth costs.
        treat <- risks > (breaks[j] + breaks[j + 1L]) / 2
        a <- sum(controls_weight[treat]) / n
        b <- sum(cases_weight[!treat]) / n
        integrate(function(pt) (a * pt + b * (1 - pt)) * dbeta(pt, shape[1L], shape[2L]),
                  breaks[j], breaks[j + 1L], rel.tol = 2e-11, abs.tol = 2e-12,
                  subdivisions = 80L)$value
    }, numeric(1L)))
    list(net_benefit = vapply(thresholds, benefit, numeric(1L)),
         expected_cost = vapply(thresholds, ec, numeric(1L)),
         weighted_expected_cost = weighted)
}

direct <- function(case, weighting, data) {
    thresholds <- vec(case, "thresholds")
    shape <- vec(case, "beta_shape")
    risk <- vec(case, "risks")
    args <- list(Time = data$response, event = data$status, LT_Time = data$entry,
                 Tstart = case$landmark, Thoriz = case$horizon,
                 type_weights = weighting, preds_MB = data$external)
    curves <- lapply(c("NB", "EC"), function(type) {
        suppressWarnings(do.call(JMbayes2::decision_curves, c(
            list(object = risk, decision_threshold_range = thresholds, type = type), args)))
    })
    scalar <- function(scoring, pt) suppressWarnings(do.call(scoring, c(
        list(object = risk, decision_threshold = pt), args)))$metric
    stopifnot(isTRUE(all.equal(curves[[1L]]$metric_c[[1L]],
                   vapply(thresholds, function(t) scalar(JMbayes2::tvNB, t), numeric(1L)))),
              isTRUE(all.equal(curves[[2L]]$metric_c[[1L]],
                   vapply(thresholds, function(t) scalar(JMbayes2::tvEC, t), numeric(1L)))))
    stopifnot(curves[[1L]]$nr == sum(data$included), curves[[1L]]$nint == data$n_events,
              curves[[1L]]$ncens == data$n_censored)
    rules <- list(risk, rep(1, length(risk)), rep(0, length(risk)))
    lapply(seq_along(rules), function(j) {
        weighted <- suppressWarnings(do.call(JMbayes2::tvIWEC, c(
            list(object = rules[[j]], shape1 = shape[1L], shape2 = shape[2L]), args)))$metric
        list(net_benefit = curves[[1L]]$metric_c[[j]], expected_cost = curves[[2L]]$metric_c[[j]],
             weighted_expected_cost = weighted)
    })
}

summarize <- function(case, weighting, compatibility) {
    data <- input(case, compatibility, weighting)
    n <- length(data$risk)
    scores <- if (compatibility) {
        direct(case, weighting, data)
    } else {
        lapply(list(data$risk, rep(1, n), rep(0, n)), function(risk) manual(case, data, risk))
    }
    c(data[c("included", "n_events", "n_censored", "case_weights", "control_weights")],
      setNames(scores, c("model", "treat_all", "treat_none")))
}

weightings <- c("model-based", "IPCW")
results <- setNames(lapply(cases, function(case) {
    list(standard = setNames(lapply(weightings, function(w) summarize(case, w, FALSE)), weightings),
         jmbayes2 = if (have_joint) setNames(lapply(weightings, function(w) summarize(case, w, TRUE)), weightings))
}), vapply(cases, "[[", character(1L), "id"))
cat(jsonlite::toJSON(
    list(versions = list(R = as.character(getRversion()), survival = as.character(packageVersion("survival")),
                         JMbayes2 = if (have_joint) as.character(packageVersion("JMbayes2"))),
         cases = results),
    digits = NA, auto_unbox = TRUE, null = "null", pretty = TRUE
), "\n", sep = "")
