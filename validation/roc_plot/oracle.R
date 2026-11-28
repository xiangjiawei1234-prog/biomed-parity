args <- commandArgs(trailingOnly = TRUE)
input <- jsonlite::read_json(args[[1L]])
default <- function(value, fallback) if (is.null(value)) fallback else value

record_plot <- function(curve, options) {
    plotter <- getS3method("plot.roc", "roc", envir = asNamespace("pROC"))
    recording <- new.env(parent = environment(plotter))
    result <- list(markers = list(), thresholds = list())
    recording$par <- function(...) list()
    recording$box <- function(...) NULL
    recording$plot <- function(x, y, xlim, ylim, xlab, ylab, ...) {
        result$xlim <<- xlim
        result$ylim <<- ylim
        result$xlabel <<- xlab
        result$ylabel <<- ylab
    }
    # Axis positions stand in for the choice made by a particular graphics device.
    recording$axTicks <- function(side) seq(0, if (curve$percent) 100 else 1, length.out = 6L)
    recording$axis <- function(side, at = recording$axTicks(side), labels = at, ...) {
        if (side == 1L) {
            result$tick_locations <<- at
            result$tick_values <<- as.numeric(labels)
        }
    }
    recording$lines <- function(x, y, ...) result$curve <<- cbind(x, y)
    recording$polygon <- function(x, y, col, ...) result[[col]] <<- cbind(x, y)
    recording$abline <- function(a, b, ...) result$identity <<- cbind(c(a, 0), c(a + b*a, a))
    recording$points <- function(x, y, ...) result$markers <<- cbind(x, y)
    recording$text <- function(x, y, labels, ...) {
        result$thresholds <<- I(vapply(strsplit(labels, " ", fixed = TRUE), `[[`, "", 1L))
    }
    environment(plotter) <- recording
    do.call(plotter, c(list(x = curve, auc.polygon = TRUE, max.auc.polygon = TRUE,
        auc.polygon.col = "auc_polygon", max.auc.polygon.col = "max_auc_polygon",
        print.thres.pattern = "%.17g %.17g %.17g"), options))
    result
}

evaluate <- function(case) {
    data <- input$datasets[[case$dataset]]
    roc <- pROC::roc(unlist(data$labels), unlist(data$scores), levels = c(0, 1),
        quiet = TRUE, direction = default(case$direction, "auto"), percent = isTRUE(case$percent), auc = FALSE)
    if (!is.null(case$method)) {
        fitdistr <- identical(case$method, "fitdistr")
        roc <- pROC::smooth(roc, method = case$method, n = default(case$n, 512),
            density.controls = if (fitdistr) "normal" else unlist(case$density_controls),
            density.cases = if (fitdistr) "normal" else unlist(case$density_cases))
    }
    roc$auc <- pROC::auc(roc, partial.auc = default(unlist(case$partial_auc), FALSE),
        partial.auc.focus = default(case$focus, "specificity"))
    record_plot(roc, list(legacy.axes = isTRUE(case$legacy_axes), print.thres = default(unlist(case$cutoffs), FALSE),
        print.thres.best.method = default(case$best_method, "youden"),
        print.thres.best.weights = default(unlist(case$best_weights), c(1, 0.5))))
}

results <- setNames(lapply(input$cases, evaluate), vapply(input$cases, `[[`, "", "id"))
cat(jsonlite::toJSON(list(R = as.character(getRversion()), pROC = as.character(packageVersion("pROC")),
    results = results), auto_unbox = TRUE, digits = NA, pretty = TRUE, na = "string"), "\n", sep = "")
