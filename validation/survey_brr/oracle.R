args <- commandArgs(trailingOnly = TRUE)
if (length(args) != 1L) stop("Usage: Rscript --vanilla oracle.R cases.json")
suppressPackageStartupMessages(library(survey))
invisible(Sys.setlocale("LC_COLLATE", "C"))
fixture <- jsonlite::read_json(args[[1L]])
default <- function(x, fallback) if (is.null(x)) fallback else x

pack <- function(fit) {
    list(estimate = unname(as.numeric(coef(fit))), covariance = unname(vcov(fit)),
        standard_errors = unname(as.numeric(SE(fit))), replicate_estimates = unname(fit$replicates))
}

results <- lapply(fixture$cases, function(case) {
    original <- fixture$designs[[case$design]]
    settings <- case$options
    strata <- unlist(original$strata)
    if (!is.null(settings$strata_order)) {
        strata <- sprintf("%06d", match(strata, unlist(settings$strata_order)))
    }
    row <- seq_along(strata) - 1
    rows <- data.frame(stratum = strata, w = 0.5 + ((row * 7) %% 17) / 8,
        y1 = 100 + ((row * 9) %% 29), y2 = 30 + ((row * 5) %% 7) / 2)
    if (!is.null(original$psu)) rows$psu <- unlist(original$psu)
    if (isTRUE(case$inherit_fpc)) rows$fpc <- 0.4
    design <- svydesign(ids = if (is.null(original$psu)) ~1 else ~psu, strata = ~stratum,
        weights = ~w, fpc = if (isTRUE(case$inherit_fpc)) ~fpc else NULL, data = rows, nest = TRUE)
    matrix <- if (is.null(settings$matrix)) NULL else {
        do.call(rbind, lapply(fixture$matrices[[settings$matrix]], unlist))
    }
    rho <- default(settings$rho, 0)
    warnings <- character()
    converted <- tryCatch(withCallingHandlers(
        as.svrepdesign(design, type = if (rho == 0) "BRR" else "Fay", fay.rho = rho,
            match = unlist(settings$match), small = default(settings$small, "fail"),
            large = default(settings$large, "split"), fpc = settings$fpc,
            hadamard.matrix = matrix, mse = default(settings$mse, FALSE)),
        warning = function(warning) {
            warnings <<- c(warnings, conditionMessage(warning))
            invokeRestart("muffleWarning")
        }), error = identity)
    if (inherits(converted, "error")) {
        if (is.null(case$error) || !grepl(case$error, conditionMessage(converted), fixed = TRUE)) stop(converted)
        return(list(error = conditionMessage(converted)))
    }
    if (!is.null(case$error)) stop("Expected conversion failure for ", case$name)

    list(type = converted$type, scale = converted$scale, rscales = converted$rscales,
        combined_weights = converted$combined.weights, mse = converted$mse, design_df = degf(converted),
        sampling_weights = unname(weights(converted, "sampling")),
        replicate_weights = unname(weights(converted, "replication")),
        analysis_weights = unname(weights(converted, "analysis")),
        mean = pack(svymean(~y1 + y2, converted, return.replicates = TRUE)),
        total = pack(svytotal(~y1 + y2, converted, return.replicates = TRUE)),
        domain = pack(svytotal(~y1 + y2, subset(converted, y1 >= 110), return.replicates = TRUE)),
        warnings = I(warnings))
})
names(results) <- vapply(fixture$cases, function(case) case$name, character(1))

hadamard <- lapply(c(1:180, 200, 233, 255, 256, 300, 500), function(n) {
    H <- survey::hadamard(n)
    temporary <- tempfile()
    on.exit(unlink(temporary))
    writeChar(paste0(t(H), collapse = ""), temporary, eos = NULL, useBytes = TRUE)
    list(strata = n, order = ncol(H), md5 = unname(tools::md5sum(temporary)))
})
cat(jsonlite::toJSON(list(r_version = as.character(getRversion()),
    survey_version = as.character(packageVersion("survey")), results = results, hadamard = hadamard),
    auto_unbox = TRUE, digits = NA, pretty = TRUE, na = "string"), "\n", sep = "")
