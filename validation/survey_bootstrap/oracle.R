args <- commandArgs(trailingOnly = TRUE)
if (length(args) != 1L) stop("Usage: Rscript --vanilla oracle.R cases.json")
suppressPackageStartupMessages(library(survey))
fixture <- jsonlite::fromJSON(args[[1L]], simplifyVector = FALSE)
options(survey.drop.replicates = TRUE)

# Capture the selected units of the package's public conversion. For
# Preston, the parent frame names the stage, sampling group and replicate.
invisible(trace("sample", where = baseenv(), print = FALSE, exit = quote({
    local({
        sample_frames <- sys.frames()
        is_preston <- vapply(sample_frames, function(frame)
            all(vapply(c("thisstratum", "i", "k"), exists, logical(1),
                       envir = frame, inherits = FALSE)), logical(1))
        frame <- if (any(is_preston)) sample_frames[[tail(which(is_preston), 1L)]] else NULL
        .GlobalEnv$draw_log[[length(.GlobalEnv$draw_log) + 1L]] <- list(
            selected = as.character(returnValue()),
            stage = if (is.null(frame)) 1L else frame$i,
            replicate = if (is.null(frame)) NULL else frame$k)
    })
})))

row_matrix <- function(x) {
    if (is.null(x)) return(NULL)
    do.call(rbind, lapply(x, unlist))
}
add_columns <- function(rows, values, prefix) {
    if (is.null(values)) return(list(rows = rows, formula = NULL))
    names <- paste0(prefix, seq_len(ncol(values)))
    for (i in seq_along(names)) rows[[names[i]]] <- values[, i]
    list(rows = rows, formula = reformulate(names))
}
pack <- function(fit) {
    list(estimate = unname(as.numeric(coef(fit))), covariance = unname(vcov(fit)),
        standard_errors = unname(as.numeric(SE(fit))), replicate_estimates = unname(fit$replicates))
}

collect <- function(case) {
    design <- fixture$designs[[case$design]]
    weights <- unlist(design$weights)
    psu <- add_columns(data.frame(w = weights), row_matrix(design$psu), "psu")
    strata <- add_columns(psu$rows, row_matrix(design$strata), "strata")
    fpc <- add_columns(strata$rows, if (is.null(case$fpctype)) NULL else row_matrix(design$fpc), "fpc")
    original <- svydesign(ids = if (is.null(psu$formula)) ~1 else psu$formula,
        strata = strata$formula, weights = ~w, fpc = fpc$formula, data = fpc$rows, nest = TRUE)
    draw_log <<- list()
    set.seed(case$seed)
    converted <- withCallingHandlers(
        as.svrepdesign(original, type = case$type, mse = isTRUE(case$mse),
                       replicates = case$replicates, compress = FALSE),
        warning = function(w) {
            if (grepl("Design is sampled with replacement: only first stage used",
                      conditionMessage(w), fixed = TRUE)) invokeRestart("muffleWarning")
        })

    # Mapping factors before generating any estimate keeps the random draws
    # separate from the expected public output.
    as_input_rows <- function(sample) {
        matched <- match(sample$selected, as.character(original$cluster[, sample$stage]))
        if (anyNA(matched)) stop("Could not trace original input row")
        I(matched - 1L)
    }
    population_order <- NULL
    if (case$type == "mrbbootstrap") {
        draws <- lapply(seq_len(case$replicates), function(rep)
            lapply(Filter(function(sample) identical(sample$replicate, rep), draw_log), as_input_rows))
    } else {
        n_strata <- length(unique(original$strata[, 1L]))
        by_stratum <- unname(split(draw_log, rep(seq_len(n_strata), each = case$replicates + 1L)))
        if (case$type == "bootstrap" && !is.null(case$fpctype)) {
            population_order <- lapply(by_stratum, function(samples) as_input_rows(samples[[1L]]))
        }
        draws <- lapply(seq_len(case$replicates), function(rep) lapply(by_stratum, function(samples)
            as_input_rows(samples[[rep + 1L]])))
    }
    outcome <- row_matrix(design$outcomes)
    mask <- unlist(design$domain)
    domain <- converted[mask, ]
    default_total <- NULL
    if (any(converted$selfrep)) {
        default_total <- pack(svytotal(outcome, converted, return.replicates = TRUE))
        previous <- options(survey.drop.replicates = FALSE)
        on.exit(options(previous), add = TRUE)
    }
    list(draws = draws, population_order = population_order, type = converted$type,
         scale = converted$scale, rscales = converted$rscales, design_df = degf(converted),
         sampling_weights = unname(weights(converted, "sampling")),
         replicate_weights = unname(weights(converted, "replication")),
         analysis_weights = unname(weights(converted, "analysis")),
         mean = pack(svymean(outcome, converted, return.replicates = TRUE)),
         total = pack(svytotal(outcome, converted, return.replicates = TRUE)),
         domain_df = degf(domain),
         domain_mean = pack(svymean(outcome[mask, , drop = FALSE], domain, return.replicates = TRUE)),
         domain_total = pack(svytotal(outcome[mask, , drop = FALSE], domain, return.replicates = TRUE)),
         r_default_total = default_total)
}
results <- lapply(fixture$cases, collect)
invisible(untrace("sample", where = baseenv()))
names(results) <- vapply(fixture$cases, function(case) case$id, character(1))
cat(jsonlite::toJSON(list(r_version = as.character(getRversion()),
    survey_version = as.character(packageVersion("survey")), results = results),
    auto_unbox = TRUE, digits = NA, pretty = TRUE, na = "string", null = "null"), "\n", sep = "")
