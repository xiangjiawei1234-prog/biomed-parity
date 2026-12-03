args <- commandArgs(trailingOnly = TRUE)
if (!length(args) || length(args) > 3L || (length(args) == 3L && args[[3L]] != "--profiles")) {
    stop("Usage: Rscript oracle.R cases.json [targets.json [--profiles]]")
}
cases <- jsonlite::read_json(args[[1L]])
targets <- if (length(args) > 1L) jsonlite::read_json(args[[2L]]) else NULL
profiles <- length(args) == 3L
if (!is.null(targets)) {
    selected <- if (profiles) names(targets) else unlist(targets)
    cases <- Filter(function(case) case$id %in% selected, cases)
}
vec <- function(x) unname(as.numeric(x))

reference <- function(case) {
    d <- expand.grid(slot = 1:5, study = 1:14, KEEP.OUT.ATTRS = FALSE)
    i <- seq_len(nrow(d))
    d$time <- (d$slot - 3) / 2 + .08 * ((d$study %% 3) - 1)
    d$dose <- (((i * 9) %% 19) - 9) / 6
    d$centre <- ((3 * d$study + d$slot) %% 9) + 1L
    d$site <- (d$study %% 4) + 1L
    d$between <- sin(d$study * .41)
    study_a <- .48 * sin(d$study * .93) + .23 * cos(d$study * .59)
    study_b <- .42 * sin(d$study * .93) + .33 * cos(d$study * 1.42)
    centre_a <- .21 * sin(d$centre * 1.1)
    centre_b <- .33 * cos(d$centre * 1.3)
    d$y <- .24 + .19 * d$time - .13 * d$dose + .17 * d$between +
        study_a + study_b * d$time + centre_a + centre_b * d$dose +
        .14 * cos(d$site * 1.7) + .15 * cos(i * 1.81)
    V <- diag(.026 + ((i * 5) %% 17) / 260) +
        .015 * outer(d$study, d$study, "==") + .002 * tcrossprod(cos(i * .63))
    terms <- switch(case$id,
        gen_with_scalar = list(~time | study, ~1 | centre),
        gdiag_no_intercept = ~0 + time + dose | study,
        list(~time | study, ~dose | centre, ~1 | site)
    )
    options <- list(yi = d$y, V = V, mods = ~time+dose+between, data = d, random = terms,
                    struct = unlist(case$structure), method = case$method, test = case$test, dfs = case$dfs,
                    control = list(rel.tol = 1e-10, iter.max = 5000, eval.max = 10000))
    if (length(case$structure) > 1L) options$sigma2 <- .023
    if (case$id == "fixed_study") {
        options$tau2 <- c(.08, .045)
        options$rho <- -.32
    }
    if (profiles) {
        spec <- targets[[case$id]]
        for (parameter in intersect(names(spec), c("tau2", "rho", "gamma2", "phi"))) {
            options[[parameter]] <- vapply(as.list(spec[[parameter]]), function(value) {
                if (is.null(value)) NA_real_ else value
            }, numeric(1L))
        }
    }
    f <- do.call(metafor::rma.mv, options)
    if (profiles) {
        intervals <- lapply(spec$intervals, function(target) {
            parameter <- target[[1L]]
            index <- target[[2L]]
            ans <- do.call(stats::confint, c(
                list(object = f, level = 90, control = list(tol = 1e-7)),
                setNames(list(index), parameter)))
            list(parameter = paste(parameter, index, sep = "."), estimate = ans$random[1L, 1L],
                 endpoints = I(unname(ans$random[1L, 2:3])), lower_sign = ans$lb.sign, upper_sign = ans$ub.sign)
        })
        return(list(first = unname(f$G), second = unname(f$H), intervals = intervals))
    }
    if (!is.null(targets)) {
        labels <- unique(d$site)
        studentized <- suppressWarnings(stats::rstudent(f, cluster = d$site))
        order <- match(labels, studentized$cluster$slab)
        deleted <- lapply(labels, function(label) {
            refit <- do.call(metafor::rma.mv, c(options, list(subset = d$site != label)))
            covariances <- list(study = unname(refit$G))
            if (length(case$structure) > 1L) covariances$centre <- unname(refit$H)
            list(coefficients = I(vec(coef(refit))), covariances = covariances, sigma2 = I(vec(refit$sigma2)))
        })
        return(list(
            labels = I(labels), deleted = deleted,
            cook = I(vec(stats::cooks.distance(f, cluster = d$site)[order])),
            dfbetas = unname(as.matrix(stats::dfbetas(f, cluster = d$site))[order, , drop = FALSE]),
            studentized = I(vec(studentized$obs$z)), se = I(vec(studentized$obs$se)),
            chi_squared = I(vec(studentized$cluster$X2[order]))
        ))
    }
    g <- list(study = unname(f$G))
    if (length(case$structure) > 1L) g$centre <- unname(f$H)
    sigma2 <- if (case$id == "gdiag_no_intercept") NULL else setNames(as.list(f$sigma2),
                 if (case$id == "gen_with_scalar") "centre" else "site")
    list(covariances = g, variances = sigma2, coefficients = vec(coef(f)),
         coefficient_covariance = unname(vcov(f)), likelihood = vec(logLik(f)),
         df = if (case$test == "z") NULL else vec(f$ddf), se = vec(f$se),
         confidence_intervals = unname(cbind(f$ci.lb, f$ci.ub)), p = vec(f$pval),
         omnibus = vec(f$QM), omnibus_p = vec(f$QMp), heterogeneity = vec(f$QE),
         marginal_diag = vec(diag(f$M)))
}

out <- setNames(lapply(cases, reference), vapply(cases, "[[", "", "id"))
cat(jsonlite::toJSON(list(R = as.character(getRversion()), metafor = as.character(packageVersion("metafor")),
                         results = out), auto_unbox = TRUE, digits = NA, pretty = TRUE, na = "null"), "\n", sep = "")
