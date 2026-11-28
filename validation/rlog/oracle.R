suppressPackageStartupMessages(library(DESeq2))
args <- commandArgs(trailingOnly = TRUE)
cases <- jsonlite::read_json(args[[1L]])
numbers <- function(values, missing) vapply(values, function(x) if (is.null(x)) missing else x, numeric(1))
matrix_from_rows <- function(rows) do.call(rbind, lapply(rows, unlist))

reference <- function(case) {
    values <- matrix_from_rows(case$counts)
    colnames(values) <- paste0("S", seq_len(ncol(values)))
    rownames(values) <- paste0("F", seq_len(nrow(values)))
    dds <- DESeqDataSetFromMatrix(values, data.frame(row.names = colnames(values)), design = ~1)
    sizeFactors(dds) <- unlist(case$size_factors)
    if (!is.null(case$normalization_factors)) normalizationFactors(dds) <- matrix_from_rows(case$normalization_factors)
    mcols(dds)$dispFit <- numbers(case$dispersion_fit, NA_real_)
    options <- list(object = dds, blind = FALSE)
    if (!is.null(case$beta_prior_variance)) options$betaPriorVar <- case$beta_prior_variance
    if (!is.null(case$intercept)) options$intercept <- numbers(case$intercept, -Inf)
    fit <- do.call(rlog, options)
    list(transformed = unname(assay(fit)), beta_prior_variance = attr(fit, "betaPriorVar"),
        intercept = I(as.numeric(if (is.null(case$intercept)) mcols(fit)$rlogIntercept else options$intercept)))
}

out <- setNames(lapply(cases, reference), vapply(cases, `[[`, "", "id"))
cat(jsonlite::toJSON(list(R = as.character(getRversion()), DESeq2 = as.character(packageVersion("DESeq2")),
    results = out), auto_unbox = TRUE, digits = NA, pretty = TRUE, na = "null"), "\n", sep = "")
