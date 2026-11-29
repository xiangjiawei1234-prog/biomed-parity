args <- commandArgs(trailingOnly = TRUE)
if (length(args) != 1L) stop("Usage: Rscript oracle.R cases.json")
input <- jsonlite::read_json(args[[1L]], simplifyVector = FALSE)
default <- function(value, fallback) if (is.null(value)) fallback else value
RNGkind("Mersenne-Twister", "Inversion", "Rejection")

evaluate <- function(case) {
    data <- input$datasets[[case$dataset]]
    paired <- isTRUE(case$paired)
    labels <- list(unlist(data$labels_1), unlist(if (paired) data$labels_1 else data$labels_2))
    scores <- list(unlist(data$scores_1), unlist(if (isTRUE(case$same_scores)) data$scores_1 else data$scores_2))
    smooths <- list(case$smoothing_1, case$smoothing_2)
    directions <- c(default(case$direction_1, "<"), default(case$direction_2, "<"))
    fixed <- if (is.null(case$specificity)) "sensitivity" else "specificity"
    measured <- if (fixed == "sensitivity") "specificity" else "sensitivity"
    target <- case[[fixed]]
    stratified <- default(case$stratified, TRUE)
    alternative <- default(case$alternative, "two.sided")
    count <- 43L

    make_curve <- function(i, rows, direction) {
        curve <- pROC::roc(labels[[i]][rows], scores[[i]][rows], direction = direction,
            percent = isTRUE(case$percent), levels = c(0, 1), quiet = TRUE)
        smooth <- smooths[[i]]
        if (!is.null(smooth)) {
            if (!is.null(smooth$old_coordinates)) {
                smooth$old.coords <- smooth$old_coordinates
                smooth$old_coordinates <- NULL
            }
            if (smooth$method == "fitdistr") {
                smooth$density.controls <- smooth$control_distribution
                smooth$density.cases <- smooth$case_distribution
                smooth$control_distribution <- smooth$case_distribution <- NULL
            }
            curve <- do.call(pROC::smooth, c(list(curve), smooth))
        }
        curve
    }
    curves <- lapply(1:2, function(i) make_curve(i, seq_along(labels[[i]]), directions[i]))
    directions <- vapply(curves, function(curve) curve$direction, character(1L))
    rate <- function(curve) pROC::coords(curve, x = target, input = fixed, ret = measured)[1, 1]
    observed <- vapply(curves, rate, numeric(1L))
    auc <- vapply(curves, function(curve) as.numeric(pROC::auc(curve)), numeric(1L))
    difference <- observed[1L] - observed[2L]

    draw <- function(label) {
        if (!stratified) return(sample.int(length(label), replace = TRUE))
        controls <- which(label == 0)
        cases <- which(label == 1)
        c(controls[sample.int(length(controls), replace = TRUE)],
          cases[sample.int(length(cases), replace = TRUE)])
    }
    set.seed(case$seed)
    draws <- replicate(count, {
        first <- draw(labels[[1L]])
        list(first, if (paired) first else draw(labels[[2L]]))
    }, simplify = FALSE)
    estimates <- vapply(draws, function(rows) {
        vapply(1:2, function(i) suppressWarnings(tryCatch(
            rate(make_curve(i, rows[[i]], directions[i])), error = function(error) NA_real_
        )), numeric(1L))
    }, numeric(2L))
    differences <- estimates[1, ] - estimates[2, ]
    usable <- differences[!is.na(differences)]
    omitted <- count - length(usable)
    standard_error <- sd(usable)
    statistic <- difference / standard_error
    if (is.nan(statistic) && all(usable == 0) && auc[1] == auc[2]) statistic <- 0
    p_value <- switch(alternative, two.sided = 2 * pnorm(-abs(statistic)),
        greater = pnorm(-statistic), less = pnorm(statistic))

    set.seed(case$seed)
    arguments <- c(curves, list(method = fixed, paired = paired,
        boot.n = count, boot.stratified = stratified, alternative = alternative))
    arguments[[fixed]] <- target
    warnings <- character()
    public <- withCallingHandlers(do.call(pROC::roc.test, arguments), warning = function(warning) {
        warnings <<- c(warnings, conditionMessage(warning))
        invokeRestart("muffleWarning")
    })
    equal_number <- function(left, right) {
        if (is.na(left)) return(is.na(right))
        isTRUE(all.equal(as.numeric(left), as.numeric(right), tolerance = 8e-13))
    }
    stopifnot(equal_number(statistic, public$statistic), equal_number(p_value, public$p.value))
    messages <- grep("produced during bootstrap were ignored", warnings, value = TRUE)
    if (omitted) {
        stopifnot(identical(messages, sprintf("%i NA value(s) produced during bootstrap were ignored.", omitted)))
    } else {
        stopifnot(length(messages) == 0L)
    }
    indices <- function(i) do.call(rbind, lapply(draws, `[[`, i)) - 1L
    list(estimate_1 = observed[1L], estimate_2 = observed[2L], difference = difference,
        standard_error = standard_error, statistic = statistic, p_value = p_value,
        auc_1 = auc[1L], auc_2 = auc[2L], n_resamples = count, omitted_resamples = omitted,
        bootstrap_indices_1 = indices(1L), bootstrap_indices_2 = if (paired) NULL else indices(2L))
}
results <- lapply(input$cases, function(case) tryCatch(evaluate(case),
    error = function(error) stop(case$id, ": ", conditionMessage(error), call. = FALSE)))
names(results) <- vapply(input$cases, function(case) case$id, character(1L))
versions <- list(R = as.character(getRversion()), pROC = as.character(packageVersion("pROC")),
    MASS = as.character(packageVersion("MASS")), logcondens = as.character(packageVersion("logcondens")))
cat(jsonlite::toJSON(list(versions = versions, results = results),
    auto_unbox = TRUE, digits = NA, na = "null", null = "null", pretty = TRUE), "\n", sep = "")
