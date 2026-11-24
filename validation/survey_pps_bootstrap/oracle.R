suppressPackageStartupMessages(library(svrep))
args <- commandArgs(trailingOnly = TRUE)
cases <- jsonlite::read_json(args[[1L]])
RNGkind("Mersenne-Twister", "Inversion", "Rejection")

pack <- function(fit) {
    list(estimate = unname(as.numeric(coef(fit))), covariance = unname(vcov(fit)),
        standard_errors = unname(as.numeric(SE(fit))), replicate_estimates = unname(fit$replicates))
}

reference <- function(case) {
    probabilities <- unlist(case$probabilities)
    i <- seq_along(probabilities)
    psu <- if (is.null(case$psu)) i else unlist(case$psu)
    strata <- if (is.null(case$strata)) rep(1L, length(i)) else unlist(case$strata)
    base_weights <- if (is.null(case$weights)) 1 / probabilities else unlist(case$weights)
    d <- data.frame(p = probabilities, y1 = 0.5 * i + sin(i), y2 = (i %% 3L) != 0L, w = base_weights)
    B <- case$replicates
    set.seed(case$seed)
    factors <- make_rwyb_bootstrap_weights(B, cbind(psu), cbind(strata), cbind(probabilities),
                                         "PPSWOR", output = "factors")
    if (is.null(case$weights)) {
        set.seed(case$seed)
        ordinary <- svydesign(ids = ~1, fpc = ~p, pps = "brewer", data = d)
        design <- as_bootstrap_design(ordinary, replicates = B, compress = FALSE, mse = case$mse)
        stopifnot(isTRUE(all.equal(unname(weights(design, "replication")), unname(factors))))
    } else {
        design <- svrepdesign(data = d, weights = ~w, repweights = factors, combined.weights = FALSE,
                              type = "bootstrap", scale = 1 / B, rscales = rep(1, B), mse = case$mse)
    }
    set.seed(case$seed)
    by_stratum <- lapply(unique(strata), function(s) {
        rows <- which(strata == s)
        representatives <- rows[!duplicated(psu[rows])]
        n <- length(representatives)
        # Match the public API's stratum-major generation, including certainty PSUs.
        multiplicity <- rmultinom(B, n - 1L, rep(1 / n, n))
        if (n == 1L) return(NULL)
        lapply(seq_len(B), function(b) I(rep(representatives - 1L, multiplicity[, b])))
    })
    by_stratum <- Filter(Negate(is.null), by_stratum)
    plans <- lapply(seq_len(B), function(b) lapply(by_stratum, `[[`, b))
    mask <- (i %% 3L) != 2L
    domain <- design[mask, ]
    list(draws = plans, outcomes = unname(cbind(d$y1, as.numeric(d$y2))), domain = mask,
        scale = design$scale, rscales = unname(design$rscales), mse = design$mse, design_df = degf(design),
        sampling_weights = unname(weights(design, "sampling")), replicate_weights = unname(factors),
        analysis_weights = unname(weights(design, "analysis")),
        mean = pack(svymean(~y1 + I(as.numeric(y2)), design, return.replicates = TRUE)),
        total = pack(svytotal(~y1 + I(as.numeric(y2)), design, return.replicates = TRUE)),
        domain_mean = pack(svymean(~y1 + I(as.numeric(y2)), domain, return.replicates = TRUE)))
}

out <- setNames(lapply(cases, reference), vapply(cases, `[[`, "", "id"))
cat(jsonlite::toJSON(list(R = as.character(getRversion()), svrep = as.character(packageVersion("svrep")),
    survey = as.character(packageVersion("survey")), results = out),
    auto_unbox = TRUE, digits = NA, pretty = TRUE), "\n", sep = "")
