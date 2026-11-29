args <- commandArgs(trailingOnly = TRUE)
cases <- jsonlite::read_json(args[[1L]])
suppressPackageStartupMessages(library(svrep))
RNGkind("Mersenne-Twister", "Inversion", "Rejection")

fixture <- function(case) {
    if (case$id == "two_stage_survey_design") {
        psu <- c("A", "B", "A", "C", "B", "D", "D", "A", "C", "C", "B", "D")
        ssu <- c(1, 1, 2, 1, 2, 1, 2, 3, 2, 3, 3, 3)
        return(data.frame(h = "H", psu, lower = "F", ssu,
            pi1 = c(A = .33, B = .54, C = .83, D = 1)[psu], pi2 = c(A = 3 / 8, B = 3 / 5, C = 1, D = .5)[psu]))
    }
    if (case$id == "certainty_parents_implicit_ssu") {
        return(data.frame(h = c("S1", "S2", "S1", "S2", "S1"), psu = "A", lower = "F", ssu = 1:5,
                          pi1 = 1, pi2 = c(.5, 1, .5, 1, .5)))
    }
    data.frame(
        h = c("N", "S", "N", "N", "S", "N", "N", "S", "N", "S", "S", "S"),
        psu = c("X", "X", "X", "X", "X", "Y", "X", "Z", "Y", "X", "Z", "Z"),
        lower = c("early", "early", "early", "early", "early", "early", "late", "early", "early", "late", "early", "early"),
        ssu = c(1, 1, 1, 2, 2, 1, 1, 1, 2, 1, 2, 2),
        pi1 = c(.6, 1, .6, .6, 1, .8, .6, .7, .8, 1, .7, .7),
        pi2 = c(.4, .5, .4, .4, .5, 1, .5, .7, 1, 1, .7, .7)
    )
}

pack <- function(fit) list(estimate = unname(as.numeric(coef(fit))), covariance = unname(vcov(fit)),
                           standard_errors = unname(as.numeric(SE(fit))), replicate_estimates = unname(fit$replicates))

reference <- function(case) {
    d <- fixture(case)
    i <- seq_len(nrow(d))
    B <- case$replicates
    adjusted <- case$id == "stratified_fields_and_analysis_weights"
    d$w <- 1 / (d$pi1 * d$pi2)
    if (adjusted) d$w <- d$w * (.8 + i / 25)
    d$y1 <- 0.5 * i + sin(i)
    d$y2 <- as.numeric(i %% 3L != 0L)
    methods <- c("PPSWOR", "SRSWOR")
    units <- d[c("psu", "ssu")]
    strata <- d[c("h", "lower")]
    pi <- as.matrix(d[c("pi1", "pi2")])
    set.seed(case$seed)
    factors <- make_rwyb_bootstrap_weights(B, units, strata, pi, methods, output = "factors")
    set.seed(case$seed)
    weights_from_svrep <- make_rwyb_bootstrap_weights(B, units, strata, pi, methods, output = "weights")
    stopifnot(isTRUE(all.equal(unname(weights_from_svrep), unname(factors / (d$pi1 * d$pi2)))))
    if (case$id == "two_stage_survey_design") {
        set.seed(case$seed)
        native <- svydesign(ids = ~psu + ssu, strata = ~h, fpc = ~pi1 + pi2, pps = "brewer", data = d, nest = TRUE)
        design <- as_bootstrap_design(native, replicates = B, compress = FALSE, mse = case$mse,
                                      samp_method_by_stage = methods)
        stopifnot(isTRUE(all.equal(unname(weights(design, "replication")), unname(factors))))
    } else {
        design <- svrepdesign(data = d, weights = ~w, repweights = factors, combined.weights = FALSE,
                              type = "bootstrap", scale = 1 / B, rscales = rep(1, B), mse = case$mse)
    }

    # Generate the indices for the same uniform multinomial draws for each
    # nested stratum. The R seed is used only to replay these sampled rows.
    cells <- list(d$h, interaction(d$h, d$psu, d$lower, drop = TRUE))
    set.seed(case$seed)
    plans_by_cell <- list()
    for (stage in 1:2) {
        for (cell in unique(cells[[stage]])) {
            rows <- which(cells[[stage]] == cell)
            representatives <- rows[!duplicated(units[rows, stage])]
            n <- length(representatives)
            if (n == 1L) next
            counts <- rmultinom(B, n - 1L, rep(1 / n, n))
            plans_by_cell[[length(plans_by_cell) + 1L]] <- lapply(seq_len(B), function(b) I(rep(representatives - 1L, counts[, b])))
        }
    }
    plans <- lapply(seq_len(B), function(b) lapply(plans_by_cell, `[[`, b))
    mask <- i %% 3L != 2L
    list(input = list(inclusion_probabilities = d$pi1, psu = d$psu, strata = d$h, ssu_probabilities = d$pi2,
                      ssu = if (case$id == "certainty_parents_implicit_ssu") NULL else d$ssu,
                      ssu_strata = if (adjusted) d$lower else NULL, weights = if (adjusted) d$w else NULL),
        draws = plans, outcomes = unname(cbind(d$y1, d$y2)), domain = mask,
        scale = design$scale, rscales = unname(design$rscales), mse = design$mse, design_df = degf(design),
        sampling_weights = unname(weights(design, "sampling")), replicate_weights = unname(factors),
        analysis_weights = unname(weights(design, "analysis")),
        mean = pack(svymean(~y1 + y2, design, return.replicates = TRUE)),
        total = pack(svytotal(~y1 + y2, design, return.replicates = TRUE)),
        domain_mean = pack(svymean(~y1 + y2, design[mask, ], return.replicates = TRUE)))
}

out <- setNames(lapply(cases, reference), vapply(cases, `[[`, "", "id"))
cat(jsonlite::toJSON(list(R = as.character(getRversion()), svrep = as.character(packageVersion("svrep")),
    survey = as.character(packageVersion("survey")), results = out),
    auto_unbox = TRUE, digits = NA, null = "null", pretty = TRUE), "\n", sep = "")
