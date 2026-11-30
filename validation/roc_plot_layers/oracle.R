suppressPackageStartupMessages(library(pROC))
suppressPackageStartupMessages(library(ggplot2))

record_ci <- function(interval) {
    plotter <- getS3method("plot", class(interval)[1], envir = asNamespace("pROC"))
    recording <- new.env(parent = environment(plotter))
    vertices <- NULL
    segments <- list()
    recording$polygon <- function(x, y, ...) vertices <<- cbind(x, y)
    recording$segments <- function(x0, y0, x1, y1, ...) segments[[length(segments) + 1L]] <<- rbind(c(x0, y0), c(x1, y1))
    environment(plotter) <- recording
    plotter(interval, type = "shape", no.roc = TRUE)
    cap <- if (attr(interval, "roc")$percent) 1.35 else .0135
    plotter(interval, type = "bars", length = cap)
    at_specificity <- inherits(interval, "ci.se")
    input <- if (at_specificity) "specificity" else "sensitivity"
    positions <- attr(interval, if (at_specificity) "specificities" else "sensitivities")
    list(input = input, positions = positions, intervals = unname(unclass(interval)),
         polygon = unname(vertices), segments = segments, cap = cap)
}

labels <- rep(0:1, each = 14L)
first <- c(2, 7, 11, 2, 8, 6, 9, 8, 3, 9, 5, 6, 8, 3, 9, 8, 8, 10, 10, 12, 13, 7, 8, 7, 3, 13, 8, 10)
second <- c(14, 11, 8, 12, 5, 10, 7, 9, 15, 12, 12, 7, 10, 9, 5, 6, 7, 4, 14, 10, 7, 11, 4, 5, 8, 8, 12, 3)

panel <- function(percent) {
    original <- roc(labels, first, direction = "<", percent = percent, quiet = TRUE)
    alternative <- roc(labels, second, direction = ">", percent = percent, quiet = TRUE)
    fitted <- smooth(original, method = "binormal", n = 24)
    curves <- list(`First marker` = original, `Reversed marker` = alternative, `Smoothed first marker` = fitted)
    scale <- if (percent) 100 else 1
    comparison <- function(legacy) {
        empirical <- ggplot_build(ggroc(curves[1:2], legacy.axes = legacy))$data[[1]]
        smoothed <- ggplot_build(ggroc(curves[[3]], legacy.axes = legacy))$data[[1]]
        rows <- c(split(empirical, empirical$group), list(smoothed))
        unname(lapply(rows, function(x) cbind(if (legacy) scale - x$x else -x$x, x$y)))
    }
    polygon <- function(focus, limits) {
        chosen <- auc(original, partial.auc = limits, partial.auc.focus = focus)
        layer <- geom_polygon_auc(chosen)
        vertices <- layer$data[, c("specificity", "sensitivity")]
        list(focus = focus, limits = if (isFALSE(limits)) NULL else limits,
             area = as.numeric(chosen), vertices = unname(as.matrix(vertices)))
    }
    set.seed(2199)
    grid <- seq(.12, .92, length.out = 17) * scale
    ci_sensitivity <- record_ci(ci.se(original, specificities = grid, boot.n = 40))
    ci_specificity <- record_ci(ci.sp(alternative, sensitivities = grid, boot.n = 40))
    list(percent = percent, names = names(curves), specificity_axis = comparison(FALSE), legacy_axis = comparison(TRUE),
         polygons = list(polygon("specificity", FALSE), polygon("specificity", c(.82, .24) * scale),
                         polygon("sensitivity", c(.91, .18) * scale)),
         confidence = list(ci_sensitivity, ci_specificity))
}

cat(jsonlite::toJSON(list(pROC = as.character(packageVersion("pROC")), ggplot2 = as.character(packageVersion("ggplot2")),
       labels = labels, first = first, second = second, cases = list(panel(FALSE), panel(TRUE))),
       auto_unbox = TRUE, digits = NA, null = "null", pretty = TRUE), "\n", sep = "")
