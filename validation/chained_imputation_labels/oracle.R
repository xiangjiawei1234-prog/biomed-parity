set.seed(4429)
n <- 180L
i <- seq_len(n)
risk <- rnorm(n)
facility <- factor(ifelse(i %% 3L == 0L, "clinic_A", "clinic_B"), levels = c("clinic_B", "clinic_A"))
site <- facility == "clinic_A"
binary <- factor(ifelse(runif(n) < plogis(-.2 + .72 * risk + .45 * site), "ill", "well"), levels = c("well", "ill"))
severity <- cut(.65 * risk + .35 * site + rlogis(n), c(-Inf, -.65, .7, Inf),
    labels = c("low", "mid", "high"), ordered_result = TRUE)
binary[i %% 17L == 0L] <- NA
severity[i %% 13L == 0L] <- NA
data <- data.frame(risk = risk, facility = facility, binary = binary, severity = severity)
predictors <- matrix(0L, ncol(data), ncol(data), dimnames = list(names(data), names(data)))
predictors[c("binary", "severity"), c("risk", "facility")] <- 1L
draws <- 600L
fit <- mice::mice(data, m = draws, maxit = 1L, method = c("", "", "logreg", "polr"),
    predictorMatrix = predictors, seed = 28167, printFlag = FALSE)

proportions <- function(name) {
    labels <- levels(data[[name]])
    imputed <- as.matrix(fit$imp[[name]])
    vapply(labels, function(label) rowMeans(imputed == label), numeric(nrow(imputed)))
}
output <- list(R = as.character(getRversion()), mice = as.character(packageVersion("mice")), draws = draws,
    data = lapply(data, function(value) if (is.factor(value)) I(as.character(value)) else I(value)),
    labels = lapply(list(facility, binary, severity), levels),
    binary = unname(proportions("binary")), severity = unname(proportions("severity")))
cat(jsonlite::toJSON(output, auto_unbox = TRUE, digits = NA, na = "null", pretty = TRUE), "\n", sep = "")
