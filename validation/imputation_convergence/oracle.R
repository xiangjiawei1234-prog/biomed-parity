m <- 4L
iterations <- 13L
variables <- c("drift", "separated", "constant", "unimputed", "gaps")
trace <- array(NA_real_, c(length(variables), iterations, m), dimnames = list(variables, NULL, NULL))
t <- seq_len(iterations)
for (j in seq_len(m)) {
    trace["drift", , j] <- .6 * sin(t * (.8 + .1 * j)) + .12 * t + .15 * j * cos(t * .31)
    trace["separated", , j] <- c(0, 1, 4, 8)[j]
    trace["constant", , j] <- .7
    trace["gaps", , j] <- cos(t * .59 + j) + .3 * j
}
trace["gaps", 5L, 1L] <- NA_real_
trace["gaps", 8L, 2L] <- NA_real_
trace <- round(trace * 4096) / 4096
variances <- (.125 + abs(trace))^2
data <- setNames(as.data.frame(matrix(NA_real_, 1L, length(variables))), variables)
model <- structure(list(data = data, m = m, iteration = iterations, chainMean = trace, chainVar = variances), class = "mids")

diagnostics <- function(parameter) {
    values <- mice::convergence(model, parameter = parameter)
    list(autocorrelation = matrix(values$ac, nrow = iterations), psrf = matrix(values$psrf, nrow = iterations))
}

out <- list(R = as.character(getRversion()), mice = as.character(packageVersion("mice")),
    rstan = as.character(packageVersion("rstan")),
    means = lapply(seq_len(m), function(j) unname(t(trace[, , j]))),
    variances = lapply(seq_len(m), function(j) unname(t(variances[, , j]))),
    mean = diagnostics("mean"), sd = diagnostics("sd"))
cat(jsonlite::toJSON(out, auto_unbox = TRUE, digits = 17, na = "string", pretty = TRUE), "\n", sep = "")
