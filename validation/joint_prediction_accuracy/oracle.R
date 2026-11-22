# Independent calculation with survival::survfit and optional public JMbayes2 scores.
if (!requireNamespace("jsonlite", quietly = TRUE) || !requireNamespace("survival", quietly = TRUE)) {
  stop("The reference requires jsonlite and survival.")
}
cases <- jsonlite::fromJSON(commandArgs(TRUE)[1L], simplifyVector = FALSE)
have_joint <- requireNamespace("JMbayes2", quietly = TRUE)
thresholds <- seq(0, 1, by = 1 / 1000)
vec <- function(case, field) as.numeric(unlist(case[[field]]))
mat <- function(case, field) do.call(rbind, lapply(case[[field]], as.numeric))

# Keep every transition in the 1001-point reference traces.
compact_curves <- function(TP, FP, nTP, nFP, nFN, nTN, tp, fp) {
  curves <- unname(cbind(TP, FP, nTP, nFP, nFN, nTN, tp, fp))
  n <- nrow(curves)
  changes <- c(1L, 1L + which(rowSums(curves[seq_len(n - 1L), ] != curves[-1L, ]) > 0))
  list(index = I(changes - 1L), values = curves[changes, , drop = FALSE])
}

standard <- function(case, weighting) {
  tt <- vec(case, "time")
  ee <- vec(case, "event") == 1
  entry <- if (is.null(case$entry)) rep(0, length(tt)) else vec(case, "entry")
  included <- entry <= case$landmark & tt > case$landmark
  cohort <- data.frame(entry = entry[included], time = tt[included], censored = !ee[included])
  km <- survival::survfit(survival::Surv(entry, time, censored) ~ 1, data = cohort, timefix = FALSE)
  G <- function(t, before = FALSE) {
    c(1, km$surv)[1L + findInterval(t, km$time, left.open = before)]
  }
  within <- function(horizon, risk_field, censored_field) {
    risk <- vec(case, risk_field)[included]
    prob <- if (is.null(case[[censored_field]])) rep(0, length(risk)) else vec(case, censored_field)[included]
    y <- cohort$time <= horizon & !cohort$censored
    early_cens <- cohort$time <= horizon & cohort$censored
    if (weighting == "model-based") {
      case_mass <- ifelse(early_cens, prob, as.numeric(y))
      control_mass <- 1 - case_mass
      losses <- case_mass * (1 - risk)^2 + control_mass * risk^2
    } else {
      control_mass <- as.numeric(cohort$time > horizon) / G(horizon)
      case_mass <- as.numeric(y) / G(cohort$time, before = TRUE)
      losses <- case_mass * (1 - risk)^2 + control_mass * risk^2
    }
    list(risk = risk, case = case_mass, control = control_mass,
         score = mean(losses), losses = losses, n_events = sum(y), n_censored = sum(early_cens))
  }

  point <- within(case$horizon, "risks", "censored_risks")
  midpoint <- within(mean(c(case$landmark, case$horizon)), "midpoint_risks", "midpoint_censored_risks")
  rates <- function(risk) {
    positive <- outer(1 - risk, thresholds, "<")
    rbind(colSums(positive * point$case), colSums(positive * point$control))
  }
  counts <- rates(point$risk)
  nTP <- counts[1L, ]
  nFP <- counts[2L, ]
  nTN <- sum(point$control) - nFP
  nFN <- sum(point$case) - nTP
  TP <- nTP / sum(point$case)
  FP <- nFP / sum(point$control)
  draw_counts <- lapply(seq_len(length(case$risk_draws)), function(i) rates(mat(case, "risk_draws")[i, included]))
  tp <- do.call(cbind, lapply(draw_counts, function(x) x[1L, ])) / sum(point$case)
  fp <- do.call(cbind, lapply(draw_counts, function(x) x[2L, ])) / sum(point$control)
  f1 <- 2 * nTP / (2 * nTP + nFN + nFP)
  youden <- TP - FP
  ordered_pair <- outer(point$risk, point$risk, ">") + 0.5 * outer(point$risk, point$risk, "==")
  pair_mass <- outer(point$case, point$control)
  to_input <- function(x) {
    result <- numeric(length(tt))
    result[included] <- x
    I(result)
  }
  list(
    auc = sum(pair_mass * ordered_pair) / sum(pair_mass),
    grid_auc = sum(diff(FP) * (head(TP, -1L) + tail(TP, -1L)) / 2),
    f1_threshold = median(thresholds[f1 == max(f1)]),
    youden_threshold = median(thresholds[youden == max(youden)]),
    curves = compact_curves(TP, FP, nTP, nFP, nFN, nTN, tp, fp),
    included = I(included), case_weights = to_input(point$case), control_weights = to_input(point$control),
    brier = point$score, midpoint = midpoint$score,
    integrated = 2 * midpoint$score / 3 + point$score / 6,
    n_events = point$n_events, n_censored = point$n_censored, losses = to_input(point$losses)
  )
}

# Dispatch through the installed S3 generics while substituting only predict().
# Both measured and censored-time predictions are fixed for deterministic tests.
predict_fixed_joint <- function(object, newdata, times, ...) {
  case <- object$case
  ids <- unique(newdata$id)
  last <- newdata$time[match(ids, newdata$id)]
  from_landmark <- all(last == case$landmark + 1e-6)
  end <- abs(times - case$horizon) < 1e-5
  field <- if (end) "risks" else "midpoint_risks"
  if (!from_landmark) field <- paste0(if (end) "" else "midpoint_", "censored_risks")
  risk <- vec(case, field)[ids]
  draws <- if (from_landmark && end) t(mat(case, "risk_draws")[, ids, drop = FALSE]) else matrix(risk, ncol = 1L)
  index <- rep(seq_along(ids), each = 2L)
  mcmc <- draws[index, , drop = FALSE]
  mcmc[seq(1L, nrow(mcmc), by = 2L), ] <- 0
  list(id = ids[index], times = c(rbind(last, rep(times, length(ids)))),
       pred = c(rbind(0, risk)), mcmc = mcmc)
}
if (have_joint) registerS3method("predict", "fixed_joint", predict_fixed_joint, envir = asNamespace("stats"))

package_reference <- function(case, weighting) {
  tt <- vec(case, "time")
  ee <- vec(case, "event")
  entry <- if (is.null(case$entry)) rep(0, length(tt)) else vec(case, "entry")
  data <- data.frame(id = seq_along(tt), time = tt, event = ee, entry = entry, visit = pmin(entry, case$landmark))
  info <- list(var_names = list(idVar = "id", time_var = "visit", event_var = "event",
                               Time_var = if (is.null(case$entry)) "time" else c("entry", "time")),
               CR_MS = FALSE, type_censoring = if (is.null(case$entry)) "right" else "counting")
  object <- structure(list(model_info = info, model_data = list(dataS = data), case = case),
                      class = c("fixed_joint", "jm"))
  roc <- JMbayes2::tvROC(object, newdata = data, Tstart = case$landmark, Thoriz = case$horizon,
                        type_weights = weighting)
  auc <- JMbayes2::tvAUC(roc)$auc
  br <- function(horizon, integrated = FALSE) {
    suppressWarnings(JMbayes2::tvBrier(object, newdata = data, Tstart = case$landmark, Thoriz = horizon,
                                     type_weights = weighting, cores = 1L, integrated = integrated))
  }
  point <- br(case$horizon)
  midpoint <- br(mean(c(case$landmark, case$horizon)))
  integrated <- br(case$horizon, TRUE)
  list(
    auc = auc, grid_auc = auc,
    f1_threshold = roc$F1score, youden_threshold = roc$Youden,
    curves = compact_curves(roc$TP, roc$FP, roc$nTP, roc$nFP, roc$nFN, roc$nTN, roc$tp, roc$fp),
    brier = point$Brier, midpoint = midpoint$Brier, integrated = integrated$Brier,
    n_events = point$nint, n_censored = point$ncens, nr = point$nr
  )
}

modes <- c("model-based", "IPCW")
output <- lapply(cases, function(case) {
  list(standard = setNames(lapply(modes, function(mode) standard(case, mode)), modes),
       jmbayes2 = if (have_joint) setNames(lapply(modes, function(mode) package_reference(case, mode)), modes))
})
names(output) <- vapply(cases, "[[", character(1L), "id")
cat(jsonlite::toJSON(
  list(versions = list(R = as.character(getRversion()), survival = as.character(packageVersion("survival")),
                       JMbayes2 = if (have_joint) as.character(packageVersion("JMbayes2"))),
       cases = output),
  digits = NA, auto_unbox = TRUE, null = "null", pretty = TRUE
), "\n", sep = "")
