args <- commandArgs(trailingOnly = TRUE)
cases <- jsonlite::read_json(args[[1L]])
suppressPackageStartupMessages(library(svrep))
RNGkind("Mersenne-Twister", "Inversion", "Rejection")

fixture <- function(id) {
    if (id == "three_stage_srs") {
        units <- as.matrix(expand.grid(psu = 1:2, ssu = 1:2, tsu = 1:2, KEEP.OUT.ATTRS = FALSE))
        strata <- cbind(h = rep(1, 8), j = units[, 1], k = units[, 2])
        pi <- cbind(pi1 = .5, pi2 = ifelse(units[, 1] == 1, .4, 1), pi3 = ifelse(units[, 2] == 1, .5, .25))
        return(list(units = units, strata = strata, pi = pi, methods = rep("SRSWOR", 3)))
    }
    if (id == "four_stage_mixed") {
        units <- as.matrix(expand.grid(psu = 1:3, ssu = 1:2, tsu = 1:2, response = 1:2, KEEP.OUT.ATTRS = FALSE))
        units <- units[c(24L, 1:23), ]
        strata <- cbind(1, units[, 1], units[, 2], ifelse(units[, 3] == 2, units[, 4], 1))
        pi <- cbind(c(.41, .67, 1)[units[, 1]], c(.31, .78)[units[, 2]], .65,
                    .21 + ((seq_len(nrow(units)) * 7L) %% 13L) / 20)
        return(list(units = units, strata = strata, pi = pi, methods = c("PPSWOR", "PPSWR", "SRSWR", "Poisson")))
    }
    if (id == "poisson_singletons") {
        return(list(units = matrix(c(1, 1, 2, 1, 2), ncol = 1), strata = matrix(c(1, 2, 2, 3, 3), ncol = 1),
                    pi = matrix(c(.2, .45, .81, .6, .65), ncol = 1), methods = "Poisson"))
    }
    list(units = matrix(c(1, 2, 3, 1, 2, 3), ncol = 1), strata = matrix(rep(1:2, each = 3), ncol = 1),
         pi = matrix(c(1.4, .4, .4, .1, .8, 2.1), ncol = 1), methods = "PPSWR")
}

pack <- function(fit) list(estimate = unname(as.numeric(coef(fit))), covariance = unname(vcov(fit)),
                           standard_errors = unname(as.numeric(SE(fit))), replicate_estimates = unname(fit$replicates))

reference <- function(case) {
    f <- fixture(case$id)
    n <- nrow(f$units)
    B <- case$replicates
    # Equation (19) uses the same multinomial adjustment for SRSWR and PPSWR.
    # The SRSWR branch of svrep supplies an independent equation (19) oracle.
    methods <- if (case$id == "published_ppswr") "SRSWR" else f$methods
    d <- data.frame(w = 1 / apply(f$pi, 1, prod))
    adjusted <- case$id == "four_stage_mixed"
    if (adjusted) d$w <- d$w * (.74 + seq_len(n) / 28)
    d$y1 <- .5 * seq_len(n) + sin(seq_len(n))
    d$y2 <- as.numeric(seq_len(n) %% 3L != 0L)
    set.seed(case$seed)
    factors <- make_rwyb_bootstrap_weights(B, f$units, f$strata, f$pi, methods, output = "factors")
    set.seed(case$seed)
    full <- make_rwyb_bootstrap_weights(B, f$units, f$strata, f$pi, methods, output = "weights")
    stopifnot(isTRUE(all.equal(unname(full), unname(factors / apply(f$pi, 1, prod)))))
    if (case$id == "three_stage_srs") {
        d <- cbind(d, f$units, f$strata, f$pi)
        native <- svydesign(ids = ~psu + ssu + tsu, strata = ~h + j + k, fpc = ~pi1 + pi2 + pi3,
                            data = d, nest = TRUE)
        set.seed(case$seed)
        design <- as_bootstrap_design(native, replicates = B, compress = FALSE, mse = case$mse)
        stopifnot(isTRUE(all.equal(unname(weights(design, "replication")), unname(factors))))
    } else {
        design <- svrepdesign(data = d, weights = ~w, repweights = factors, combined.weights = FALSE,
                              type = "bootstrap", scale = 1 / B, rscales = rep(1, B), mse = case$mse)
    }

    # Replay only the independent stage-level random draws.
    set.seed(case$seed)
    cells <- vector("list", 0L)
    parent <- rep(1L, n)
    for (stage in seq_along(methods)) {
        stratum <- interaction(parent, f$strata[, stage], drop = TRUE)
        units <- interaction(stratum, f$units[, stage], drop = TRUE)
        for (cell in unique(stratum)) {
            rows <- which(stratum == cell)
            representatives <- rows[!duplicated(units[rows])]
            count <- length(representatives)
            if (methods[stage] == "Poisson") {
                delta <- 1 - f$pi[representatives, stage]
                gamma <- vapply(delta, function(value) rgamma(B, 1 / value, scale = value), numeric(B))
                cells[[length(cells) + 1L]] <- lapply(seq_len(B), function(b) I(gamma[b, ]))
            } else if (count > 1L) {
                draws <- rmultinom(B, count - 1L, rep(1 / count, count))
                cells[[length(cells) + 1L]] <- lapply(seq_len(B), function(b) I(rep(representatives - 1L, draws[, b])))
            }
        }
        parent <- units
    }
    mask <- seq_len(n) %% 4L != 2L
    convention <- if (case$id == "four_stage_mixed") "svrep_0.9.2" else "beaumont_emond"
    list(input = list(unit_ids = unname(f$units), strata = unname(f$strata), selection_probabilities = unname(f$pi),
                      sampling_methods = I(f$methods), weights = if (adjusted) d$w else NULL, convention = convention),
         draws = lapply(seq_len(B), function(b) lapply(cells, function(cell) cell[[b]])),
         outcomes = unname(cbind(d$y1, d$y2)), domain = mask, scale = design$scale, mse = design$mse,
         design_df = degf(design), sampling_weights = unname(weights(design, "sampling")),
         replicate_weights = unname(factors), analysis_weights = unname(weights(design, "analysis")),
         mean = pack(svymean(~y1 + y2, design, return.replicates = TRUE)),
         total = pack(svytotal(~y1 + y2, design, return.replicates = TRUE)),
         domain_mean = pack(svymean(~y1 + y2, design[mask, ], return.replicates = TRUE)))
}

out <- setNames(lapply(cases, reference), vapply(cases, "[[", "", "id"))
cat(jsonlite::toJSON(list(R = as.character(getRversion()), svrep = as.character(packageVersion("svrep")),
    survey = as.character(packageVersion("survey")), results = out),
    auto_unbox = TRUE, digits = NA, null = "null", pretty = TRUE), "\n", sep = "")
