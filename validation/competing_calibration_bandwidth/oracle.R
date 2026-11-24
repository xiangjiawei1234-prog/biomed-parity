suppressPackageStartupMessages(library(survival))
suppressPackageStartupMessages(library(riskRegression))
Hist <- prodlim::Hist

args <- commandArgs(trailingOnly = TRUE)
if (length(args) != 1L) stop("Usage: Rscript oracle.R cases.json")
cases <- jsonlite::read_json(args[[1L]], simplifyVector = TRUE)

results <- lapply(seq_len(nrow(cases)), function(i) {
    case <- cases[i, ]
    data <- data.frame(time = case$time[[1L]], status = case$status[[1L]], risk = case$risks[[1L]])
    data <- data[order(data$time, data$status == 0, method = "radix"), ]
    competing <- any(data$status > 1)
    formula <- if (competing) Hist(time, status) ~ 1 else Surv(time, status) ~ 1
    horizon <- case$horizon
    estimator <- case$estimator
    score <- Score(
        list(risk = data$risk), formula, data = data, times = horizon, cause = case$cause,
        plots = "calibration", metrics = NULL, null.model = FALSE,
        cens.method = if (estimator == "jackknife") "pseudo" else "ipcw"
    )
    graph <- tryCatch(
        plotCalibration(
            score, times = horizon, method = "nne", cens.method = estimator,
            bandwidth = NULL, round = case$round_digits, plot = FALSE, legend = FALSE
        )$plotFrames[[1L]],
        error = function(error) error
    )
    if (inherits(graph, "error")) return(list(error = conditionMessage(graph)))

    risk <- if (case$round_digits > 0) round(data$risk, case$round_digits) else data$risk
    if (length(unique(risk)) == 1L) {
        bandwidth <- 1
        counts <- nrow(data)
    } else {
        neighborhood <- prodlim::neighborhood(risk)
        bandwidth <- neighborhood$bandwidth
        counts <- neighborhood$size.nbh
    }
    observed <- as.numeric(graph$Obs)
    plot_observed <- NULL
    if (bandwidth >= 1 && estimator == "local") {
        # The public plot averages event codes in this branch. Compare the
        # native local estimator to the intercept-only cumulative incidence.
        plot_observed <- observed
        fit <- prodlim::prodlim(Hist(time, status) ~ 1, data = data)
        observed <- as.numeric(predict(fit, cause = case$cause, times = horizon, type = "cuminc"))
    }
    list(bandwidth = bandwidth, predicted = as.numeric(graph$Pred), observed = observed,
         observations = as.numeric(counts), plot_observed = plot_observed)
})
names(results) <- cases$id
cat(jsonlite::toJSON(list(
    r_version = as.character(getRversion()),
    package_versions = as.list(vapply(c("riskRegression", "prodlim", "KernSmooth"), function(name) {
        as.character(utils::packageVersion(name))
    }, character(1))),
    results = results
), auto_unbox = TRUE, digits = NA, pretty = TRUE, na = "string", null = "null"), "\n", sep = "")
