reference <- jsonlite::fromJSON(commandArgs(trailingOnly = TRUE)[1L])
cluster <- reference$cluster
data <- data.frame(cluster = cluster, x = reference$x, site_x = reference$site_x[cluster],
                   marker = reference$level1$marker,
                   event = factor(reference$level1$event, levels = c("event", "control")),
                   site_score = reference$level2$site_score[cluster],
                   site_class = factor(reference$level2$site_class[cluster], levels = c("A", "B", "baseline")))
formula <- list(marker + event ~ x + (1 | cluster), site_score + site_class ~ site_x)
set.seed(78L)
for (visit in 1:2) {
    completed <- mice::mice.impute.jomoImpute(data, formula = formula, format = "complete", n.burn = 85L, n.iter = 5L)
    stopifnot(!anyNA(completed))
    for (column in names(data)) {
        known <- !is.na(data[[column]])
        stopifnot(identical(levels(completed[[column]]), levels(data[[column]])),
                  all(completed[[column]][known] == data[[column]][known]))
    }
    for (column in c("site_score", "site_class")) {
        values <- completed[[column]]
        stopifnot(all(values == values[match(cluster, cluster)]))
    }
}
