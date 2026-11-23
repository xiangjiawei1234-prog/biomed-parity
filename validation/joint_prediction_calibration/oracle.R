# Direct survival Cox fits and public JMbayes2 calibration with supplied risks.
cases <- jsonlite::fromJSON(commandArgs(TRUE)[1L], simplifyVector = FALSE)
have_joint <- requireNamespace("JMbayes2", quietly = TRUE)
stopifnot(requireNamespace("survival", quietly = TRUE))
`%or%` <- function(x, default) if (is.null(x)) default else x
cloglog <- function(x) log(-log1p(-x))
Surv <- survival::Surv
nsk <- survival::nsk

synthetic <- function(case) {
    set.seed(case$seed)
    n <- case$n
    risk <- if (isTRUE(case$tied_risk)) {
        sample(c(0.04, 0.13, 0.36, 0.63, 0.81, 0.96), n, replace = TRUE,
               prob = c(0.11, 0.13, 0.49, 0.11, 0.08, 0.08))
    } else runif(n, 0.04, 0.96)
    landmark <- case$landmark
    horizon <- case$horizon
    entry <- if (isTRUE(case$delayed)) runif(n, 0, landmark + 0.55) else rep(0, n)
    if (isTRUE(case$delayed)) entry[2L] <- landmark
    observed <- rexp(n, rate = case$rate * exp(0.65 * cloglog(risk) - 0.28 * cloglog(risk)^2))
    censor <- runif(n, 0.05, 7)
    time <- pmax(entry, landmark) + pmin(observed, censor)
    event <- as.integer(observed <= censor)
    time[1L] <- max(time[1L], horizon + 1)
    if (isTRUE(case$boundaries)) {
        time[2:8] <- c(landmark, landmark + 5e-7, horizon, horizon, horizon + 1e-6, horizon + 1e-6, 2.7)
        event[2:8] <- c(0L, 1L, 1L, 0L, 1L, 0L, 1L)
    }
    data.frame(id = seq_len(n), risk = risk, time = time, event = event, entry = entry,
               visit = pmin(entry, landmark))
}

components <- function(case, data, compatibility) {
    shift <- if (compatibility) 1e-6 else 0
    landmark <- case$landmark + shift
    horizon <- case$horizon + shift
    included <- data$entry <= landmark & data$time > landmark
    cohort <- data[included, , drop = FALSE]
    response <- data.frame(TTime = pmin(cohort$time, horizon), observed = cohort$event * (cohort$time <= horizon),
                           value = cloglog(cohort$risk))
    count <- sum(response$observed)
    df <- case$df %or% if (count > 25) 3L else 2L
    list(included = I(included), cohort = cohort, response = response,
         n_events = count, df = df, horizon = horizon)
}

manual <- function(case, data, compatibility) {
    prepared <- components(case, data, compatibility)
    df <- prepared$df
    response <- prepared$response
    p <- prepared$cohort$risk
    design <- nsk(response$value, df = df)
    fit <- survival::coxph(Surv(TTime, observed) ~ nsk(value, df = df), data = response,
                           control = survival::coxph.control(eps = 1e-12, toler.chol = 1e-14, iter.max = 50L))
    ci <- case$confidence_level %or% 0.95
    grid <- unlist(case$grid %or% seq(quantile(p, 0.01), quantile(p, 0.99), length.out = 101))
    at <- function(risk) summary(survival::survfit(fit, newdata = data.frame(value = cloglog(risk)),
        conf.int = ci), times = prepared$horizon, extend = TRUE)
    curve <- at(grid)
    calibrated <- 1 - c(at(p)$surv)
    abs_error <- abs(p - calibrated)
    key <- list(included = prepared$included, n_events = prepared$n_events,
                knots = sort(c(attr(design, "Boundary.knots"), attr(design, "knots"))),
                coefficients = I(unname(coef(fit))), covariance = unname(vcov(fit)),
                log_likelihood = as.numeric(logLik(fit)))
    c(key, list(predicted = grid, observed = 1 - c(curve$surv),
        interval = cbind(1 - c(curve$upper), 1 - c(curve$lower)),
        subject_predicted = p, subject_calibrated = calibrated,
        metrics = unname(c(mean(abs_error), quantile(abs_error, c(0.5, 0.9))))))
}

predict_calibration_fixture <- function(object, newdata, times, ...) {
    ids <- unique(newdata$id)
    entry <- newdata$time[match(ids, newdata$id)]
    list(id = rep(ids, each = 2L), times = c(rbind(entry, rep(times, length(ids)))),
         pred = c(rbind(rep(0, length(ids)), object$risk[ids])))
}
if (have_joint) {
    registerS3method("predict", "fixed_calibration", predict_calibration_fixture, envir = asNamespace("stats"))
}

public <- function(case, data) {
    metadata <- list(var_names = list(idVar = "id", time_var = "visit", event_var = "event",
                                     Time_var = "time"), CR_MS = FALSE, type_censoring = "right")
    model <- structure(list(model_info = metadata, risk = data$risk), class = c("fixed_calibration", "jm"))
    calc <- JMbayes2::calibration_plot(model, newdata = data, Tstart = case$landmark, Thoriz = case$horizon,
                                      df_ns = case$df, plot = FALSE)
    metrics <- JMbayes2::calibration_metrics(model, newdata = data, Tstart = case$landmark,
                                             Thoriz = case$horizon, df_ns = case$df)
    list(predicted = calc$predicted, observed = calc$observed, interval = cbind(calc$upp, calc$low),
         subject_predicted = c(calc$pi_u_t), subject_calibrated = calc$obs_pi_u_t,
         metrics = unname(metrics))
}

output <- setNames(lapply(cases, function(case) {
    data <- synthetic(case)
    list(data = as.list(data[c("time", "event", "risk", "entry")]),
         standard = manual(case, data, FALSE),
         jmbayes2 = manual(case, data, TRUE),
         public = if (have_joint && !isTRUE(case$delayed)) public(case, data))
}), vapply(cases, "[[", character(1L), "id"))
cat(jsonlite::toJSON(
    list(versions = list(R = as.character(getRversion()), survival = as.character(packageVersion("survival")),
                         JMbayes2 = if (have_joint) as.character(packageVersion("JMbayes2"))),
         cases = output),
    digits = NA, auto_unbox = TRUE, null = "null", pretty = TRUE
), "\n", sep = "")
