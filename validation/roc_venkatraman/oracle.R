# Trace the actual random choices and statistics of public pROC::roc.test.
args <- commandArgs(trailingOnly = TRUE)
cases <- jsonlite::read_json(args[[1L]])
namespace <- asNamespace("pROC")

capture <- function(name, where, expression) {
    invisible(capture.output(suppressMessages(trace(name, where = where, print = FALSE, exit = expression))))
}
capture("runif", parent.env(namespace), quote({
    store <- .GlobalEnv$traced
    store$uniform[[length(store$uniform) + 1L]] <- returnValue()
}))
capture("runif", asNamespace("stats"), quote({
    store <- .GlobalEnv$traced
    store$uniform[[length(store$uniform) + 1L]] <- returnValue()
}))
capture("sample", baseenv(), quote({
    store <- .GlobalEnv$traced
    store$sample[[length(store$sample) + 1L]] <- match(returnValue(), x) - 1L
}))
for (name in c("venkatraman.paired.test", "venkatraman.unpaired.test")) {
    capture(name, namespace, quote(.GlobalEnv$traced$statistics <- returnValue()))
}
invisible(capture.output(suppressMessages(trace(
    "venkatraman.unpaired.stat", where = namespace, print = FALSE,
    tracer = quote({
        override <- .GlobalEnv$traced$pooled_fraction
        if (!is.null(override)) mp <- override
        .GlobalEnv$traced$weight <- mp
    })
))))

value <- function(x, default) {
    if (is.null(x)) default else x
}
reference <- function(case, pooled = FALSE) {
    first_labels <- unlist(case$labels)
    second_labels <- unlist(value(case$labels_2, first_labels))
    first <- pROC::roc(first_labels, unlist(case$scores_1), levels = c(0, 1),
                       direction = value(case$direction_1, "<"), quiet = TRUE)
    second <- pROC::roc(second_labels, unlist(case$scores_2), levels = c(0, 1),
                        direction = value(case$direction_2, "<"), quiet = TRUE)
    count <- case$permutations
    paired <- case$paired
    ties <- case$ties
    set.seed(case$seed)
    traced <<- new.env(parent = emptyenv())
    traced$uniform <- traced$sample <- list()
    if (pooled) {
        traced$pooled_fraction <- sum(first_labels, second_labels) / (length(first_labels) + length(second_labels))
    }
    warnings <- character()
    comparison <- withCallingHandlers(
        pROC::roc.test(first, second, method = "venkatraman", paired = paired, boot.n = count, ties.method = ties),
        warning = function(cnd) {
            warnings <<- c(warnings, conditionMessage(cnd))
            invokeRestart("muffleWarning")
        }
    )
    observed <- unname(comparison$statistic)
    draws <- traced$statistics[[2L]]
    stopifnot(observed == traced$statistics[[1L]],
              unname(comparison$parameter) == length(draws))
    output <- list(statistic = observed, p_value = comparison$p.value, permutation_statistics = draws,
                   direction_warning = any(grepl("different directions", warnings, fixed = TRUE)))
    if (!paired) output$case_fraction <- traced$weight
    if (pooled) return(output)
    offset <- if (ties == "random") 2L else 0L
    stride <- 2L + paired + offset
    index <- offset + 1L + stride * seq.int(0L, count - 1L)
    stopifnot(length(traced$uniform) == offset + count * stride)
    rows <- function(a) do.call(rbind, a)
    plan <- list(jitter_1 = rows(traced$uniform[index]), jitter_2 = rows(traced$uniform[index + 1L]))
    if (paired) {
        plan$swap <- rows(lapply(traced$uniform[index + 2L], function(u) u > 0.5))
    } else {
        stopifnot(length(traced$sample) == 2L * count)
        plan$control_order <- rows(traced$sample[seq.int(1L, 2L * count, by = 2L)])
        plan$case_order <- rows(traced$sample[seq.int(2L, 2L * count, by = 2L)])
    }
    if (ties == "random") {
        a <- index + 2L + paired
        plan$tie_breakers <- list(rows(traced$uniform[c(1L, a)]), rows(traced$uniform[c(2L, a + 1L)]))
    }
    output$plan <- plan
    output
}

result <- setNames(lapply(cases, function(case) {
    output <- reference(case)
    if (isTRUE(case$pooled)) output$pooled <- reference(case, pooled = TRUE)
    output
}), vapply(cases, function(case) case$id, character(1)))
answer <- list(r = as.character(getRversion()), pROC = as.character(packageVersion("pROC")), cases = result)
cat(jsonlite::toJSON(answer, auto_unbox = TRUE, digits = 17, pretty = TRUE), "\n", sep = "")
