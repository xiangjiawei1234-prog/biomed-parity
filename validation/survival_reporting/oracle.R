# Compare to actual survival::print.survdiff on a synthetic cohort and edge cases.
args <- commandArgs(trailingOnly = TRUE)
if (length(args) != 1L) stop("usage: Rscript oracle.R cases.json")
suppressPackageStartupMessages(library(survival))
script <- sub("^--file=", "", grep("^--file=", commandArgs(), value = TRUE))
formula_dir <- file.path(dirname(script), "..", "survival_formula")
base <- new.env()
base$commandArgs <- function(trailingOnly = FALSE) file.path(formula_dir, "cases.json")
invisible(capture.output(sys.source(file.path(formula_dir, "oracle.R"), envir = base)))
cases <- jsonlite::fromJSON(args[1], simplifyVector = FALSE)

compare <- function(case) {
    if (isTRUE(case$extreme)) {
        d <- data.frame(time = c(1:80, 101:180), event = rep(1:0, each = 80), group = rep(c("a", "b"), each = 80))
    } else if (!is.null(case$data)) {
        d <- as.data.frame(lapply(case$data, function(col) unlist(lapply(col, function(value) {
            if (is.null(value)) NA else value
        }))))
    } else {
        d <- base$d
    }
    rows <- if (isTRUE(case$subset)) which(d$eligible) else seq_len(nrow(d))
    rho <- if (is.null(case$rho)) 0 else case$rho
    fit <- suppressWarnings(survdiff(as.formula(case$formula), d, subset = rows, na.action = na.omit, rho = rho))
    fit$call <- NULL
    report <- suppressWarnings(capture.output({
        if (is.null(case$digits)) print(fit) else print(fit, digits = case$digits)
    }))
    list(id = case$id, lines = I(sub("[ ]+$", "", report)))
}

cat(jsonlite::toJSON(list(survival_version = as.character(packageVersion("survival")), cases = lapply(cases, compare)),
                     auto_unbox = TRUE, pretty = TRUE), "\n", sep = "")
