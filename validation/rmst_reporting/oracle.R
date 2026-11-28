args <- commandArgs(trailingOnly = TRUE)
stopifnot(length(args) == 1L)
cases <- jsonlite::read_json(args[[1]], simplifyVector = FALSE)
by_id <- setNames(cases, vapply(cases, function(x) x$id, ""))
options(width = 200)

compare <- function(case, digits = 3L, names = NULL, time_scale = 1) {
    alpha <- if (is.null(case$alpha)) .05 else case$alpha
    covariates <- case$covariates
    if (!is.null(covariates)) {
        if (is.list(covariates[[1]])) {
            covariates <- do.call(rbind, lapply(covariates, unlist))
            colnames(covariates) <- if (is.null(names)) paste0("x", seq_len(ncol(covariates))) else names
        } else {
            covariates <- unlist(covariates)
        }
    }
    fit <- suppressWarnings(survRM2::rmst2(unlist(case$time) * time_scale,
        unlist(case$status), unlist(case$arm), tau = case$tau,
        covariates = covariates, alpha = alpha))
    report <- paste(capture.output(print(fit, digits = digits)), collapse = "\n")
    list(case = case$id, digits = digits, names = names, time_scale = time_scale, report = report)
}

results <- c(lapply(cases, compare), list(
    compare(by_id[["ties-and-explicit-tau"]], digits = 0L),
    compare(by_id[["event-at-tau-and-nondefault-alpha"]], digits = -1L),
    compare(by_id[["adjusted-baseline-matrix"]], digits = 6L, names = c("age at day 30", "risk score")),
    compare(by_id[["both-tails-fail"]], time_scale = .23456)))
cat(jsonlite::toJSON(list(survRM2_version = as.character(packageVersion("survRM2")),
                         cases = results), digits = NA, auto_unbox = TRUE, pretty = TRUE,
                     null = "null"), "\n", sep = "")
