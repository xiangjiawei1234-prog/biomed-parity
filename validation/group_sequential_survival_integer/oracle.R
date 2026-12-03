args <- commandArgs(trailingOnly = TRUE)
if (length(args) != 1L) stop("Usage: Rscript oracle.R cases.json")
cases <- jsonlite::read_json(args[[1L]], simplifyVector = FALSE)
ns <- asNamespace("gsDesign")

evaluate <- function(case) {
    looks <- length(case$fractions)
    sfu <- get(if (case$spending == "hsd") "sfHSD" else "sfLDOF", ns)
    options <- list(k = looks, test.type = case$test_type, ratio = case$ratio, lambdaC = case$hazard,
        hr = case$hr, beta = case$beta, timing = unlist(case$fractions), R = unlist(case$durations),
        gamma = unlist(case$rates), T = case$final, minfup = case$followup,
        sfu = sfu, sfupar = if (case$spending == "hsd") -3 else NULL, sfl = get("sfHSD", ns),
        sflpar = -2, tol = 1e-8)
    if (!is.null(case$astar)) options$astar <- case$astar
    continuous <- do.call(gsDesign::gsSurv, options)
    ratio <- if (is.null(case$multiple)) case$ratio else case$multiple - 1L
    design <- gsDesign::toInteger(continuous, ratio = ratio, roundUpFinal = case$ceil)
    vec <- function(x) I(as.numeric(x))
    list(targets = vec(design$n.I), times = vec(design$T),
        enrollment = vec(design$eNC + design$eNE), events = vec(design$eDC + design$eDE),
        upper = vec(design$upper$bound), lower = if (case$test_type == 1) NULL else vec(design$lower$bound),
        effect = tail(design$theta, 1L) * sqrt(tail(design$n.I, 1L)),
        power = sum(design$upper$prob[, ncol(design$upper$prob)]))
}

out <- setNames(lapply(cases, evaluate), vapply(cases, function(case) case$id, ""))
cat(jsonlite::toJSON(list(R = as.character(getRversion()), gsDesign = as.character(packageVersion("gsDesign")),
    results = out), auto_unbox = TRUE, digits = NA, pretty = TRUE, null = "null"), "\n", sep = "")
