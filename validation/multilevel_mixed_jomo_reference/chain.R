reference <- jsonlite::fromJSON(commandArgs(trailingOnly = TRUE)[1L])
data <- as.data.frame(reference$outcomes)
data$binary <- factor(data$binary, levels = reference$categories$binary)
data$nominal <- factor(data$nominal, levels = reference$categories$nominal)
data$cluster <- reference$cluster
data$x <- reference$predictor
blocks <- list(outcomes = c("marker_a", "marker_b", "binary", "nominal"))
formulas <- list(outcomes = marker_a + marker_b + binary + nominal ~ x + (1 | cluster))
result <- mice::mice(data, blocks = blocks, formulas = formulas, method = "jomoImpute", m = 2L, maxit = 2L,
                     n.burn = 80L, n.iter = 5L, seed = 61L, printFlag = FALSE)
for (index in seq_len(result$m)) {
    completed <- mice::complete(result, index)
    stopifnot(all(!is.na(completed)))
    for (column in names(data)) {
        known <- !is.na(data[[column]])
        stopifnot(identical(levels(completed[[column]]), levels(data[[column]])),
                  all(completed[[column]][known] == data[[column]][known]))
    }
}
