args <- commandArgs(trailingOnly = TRUE)
if (length(args) != 1L) stop("Usage: Rscript oracle.R cases.json")
cases <- jsonlite::read_json(args[[1L]], simplifyVector = FALSE)
suppressPackageStartupMessages(library(survival))
i <- 1:70
x <- ((i * 7) %% 23 - 11) / 10
arm <- i %% 2
event <- as.integer(i %% 5 > 0)
time <- exp(1.3 - .4 * arm + .2 * x + (.55 + .16 * arm) * sin(3 * i))
case_weights <- 1 + (i %% 4) / 3
times <- c(.7, 2.5, 6)
probabilities <- c(.25, .5)

evaluate <- function(case) {
    data <- data.frame(x, arm, event, time)
    knots <- unlist(case$knots)
    w <- if (isTRUE(case$weighted)) case_weights else rep(1, length(i))
    ancillary <- if (isTRUE(case$ancillary)) list(gamma1 = ~ arm) else NULL
    fit <- flexsurv::flexsurvspline(
        Surv(time, event) ~ arm + x, data = data, knots = knots[-c(1, length(knots))],
        bknots = knots[c(1, length(knots))], scale = case$scale, weights = w, anc = ancillary,
        control = list(reltol = 1e-13, maxit = 2000)
    )
    reference <- if (is.null(case$reference)) 1 else case$reference + 1
    measures <- lapply(case$measures, function(measure) {
        transformation <- if (measure == "rmst" && !is.null(case$rmst_transform)) {
            case$rmst_transform
        } else case$transform
        output <- suppressMessages(flexsurv::standsurv(
            fit, at = list(list(arm = 0), list(arm = 1)), atreference = reference,
            t = if (measure == "quantile") NULL else times, quantiles = probabilities,
            type = measure, contrast = case$contrast, trans = transformation,
            ci = TRUE, se = TRUE, cl = 0.90
        ))
        extract <- function(stem) unname(as.matrix(output[paste0(stem, c("", "_se", "_lci", "_uci"))]))
        list(at1 = extract("at1"), at2 = extract("at2"),
             contrast = extract(paste0("contrast", 3 - reference, "_", reference)))
    })
    names(measures) <- unlist(case$measures)
    list(coefficients = I(unname(coef(fit))), covariance = unname(vcov(fit)), measures = measures)
}
results <- lapply(cases, evaluate)
names(results) <- vapply(cases, function(case) case$id, character(1))
cat(jsonlite::toJSON(list(r_version = as.character(getRversion()),
    package_version = as.character(packageVersion("flexsurv")), results = results),
    auto_unbox = TRUE, digits = NA, pretty = TRUE, na = "null"), "\n", sep = "")
