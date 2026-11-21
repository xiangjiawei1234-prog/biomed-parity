args <- commandArgs(trailingOnly = TRUE)
if (length(args) != 1L) stop("Usage: Rscript oracle.R cases.json")
cases <- jsonlite::read_json(args[[1L]], simplifyVector = FALSE)
suppressPackageStartupMessages(library(survival))
i <- seq_len(70L)
x <- ((i * 7) %% 23 - 11) / 10
event <- as.integer(i %% 5 > 0)
time <- exp(1.3 + .2 * x + .55 * sin(3 * i))
entry <- time * ((i %% 6) / 20)

evaluate <- function(case) {
    weights <- NULL
    if (isTRUE(case$weighted)) {
        weights <- 1 + ((i * 11) %% 9) / 6
    }
    if (is.null(case$interval)) {
        response <- if (isTRUE(case$entry)) Surv(entry, time, event) else Surv(time, event)
    } else {
        left <- floor(time * 4) / 4
        upper <- ifelse(event == 1, left + .25, Inf)
        if (case$interval == "mixed") {
            exact <- event == 1 & i %% 3 != 0
            left[exact] <- upper[exact] <- time[exact]
            left[c(3, 12, 36)] <- -Inf
            upper[c(3, 12, 36)] <- time[c(3, 12, 36)] + .25
        }
        response <- Surv(left, upper, type = "interval2")
    }
    fit <- flexsurv::flexsurvspline(response ~ x, data = data.frame(x), weights = weights,
                                  k = case$k, timescale = case$timescale,
                                  control = list(reltol = 1e-14, maxit = 5000L,
                                                 ndeps = rep(1e-6, case$k + 3L)))
    list(knots = I(fit$knots), coefficient = I(unname(coef(fit))), likelihood = fit$loglik)
}
results <- lapply(cases, evaluate)
names(results) <- vapply(cases, function(case) case$id, character(1))
cat(jsonlite::toJSON(list(r_version = as.character(getRversion()),
    package_version = as.character(packageVersion("flexsurv")), results = results),
    auto_unbox = TRUE, digits = NA, pretty = TRUE, na = "null"), "\n", sep = "")
