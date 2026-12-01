args <- commandArgs(trailingOnly = TRUE)
cases <- jsonlite::read_json(args[[1L]])

pack <- function(fit) list(estimate = unname(as.numeric(coef(fit))), covariance = unname(vcov(fit)),
                           standard_errors = unname(as.numeric(survey::SE(fit))),
                           replicate_estimates = unname(fit$replicates))

reference <- function(case) {
    d <- expand.grid(ssu = 1:2, psu = 1:3, h = 1:2, KEEP.OUT.ATTRS = FALSE)
    d <- d[c(nrow(d), seq_len(nrow(d) - 1L)), ]
    n <- nrow(d)
    units <- unname(as.matrix(d[, c("psu", "ssu")]))
    strata <- unname(cbind(d$h, rep(1L, n)))
    methods <- cbind(ifelse(d$h == 1L, "SRSWOR", "PPSWR"),
                     c("Poisson", "SRSWR", "PPSWOR", "PPSWOR", "Poisson", "SRSWOR")[d$psu + 3L * (d$h - 1L)])
    pi <- cbind(ifelse(d$h == 1L, .5, c(.24, .65, .82)[d$psu]),
                ifelse(methods[, 2L] == "SRSWOR", .45, (11L + 7L * d$ssu + 2L * d$h + d$psu) / 43))
    d$w <- (1 + seq_len(n) / 37) / apply(pi, 1, prod)
    d$y1 <- seq_len(n) / 2 + sin(seq_len(n))
    d$y2 <- as.numeric(seq_len(n) %% 3L == 0L)
    B <- case$replicates
    factors <- matrix(1, n, B)
    q <- rep(1, n)
    parent <- rep(1L, n)
    cells <- list()
    for (stage in 1:2) {
        nested <- interaction(parent, strata[, stage], drop = TRUE)
        row_units <- interaction(nested, units[, stage], drop = TRUE)
        for (cell in unique(nested)) {
            rows <- which(nested == cell)
            representatives <- rows[!duplicated(row_units[rows])]
            m <- length(representatives)
            method <- methods[rows[1L], stage]
            replace <- method %in% c("SRSWR", "PPSWR")
            local <- pi[representatives, stage]
            seed <- case$seed + length(cells)
            set.seed(seed)
            # Ask svrep to generate each local cell independently, then
            # compose the cell factors using the parent's variance.
            ref_method <- if (case$convention == "beaumont_emond" && method == "PPSWR") "SRSWR" else method
            f <- svrep::make_rwyb_bootstrap_weights(B, matrix(seq_len(m)), matrix(1L, m, 1),
                                                   matrix(local), ref_method, output = "factors")
            index <- match(row_units[rows], row_units[representatives])
            parent_q <- q[rows[1L]]
            shrink <- sqrt(parent_q / (2 - parent_q))
            factors[rows, ] <- factors[rows, ] * (1 + shrink * (f[index, ] - 1))
            q[rows] <- if (case$convention == "beaumont_emond" && replace) 0 else q[rows] * local[index]
            set.seed(seed)
            if (method == "Poisson") {
                d0 <- 1 - local
                gamma <- vapply(d0, function(v) rgamma(B, 1 / v, scale = v), numeric(B))
                cells[[length(cells) + 1L]] <- lapply(seq_len(B), function(b) I(gamma[b, ]))
            } else {
                counts <- rmultinom(B, m - 1L, rep(1 / m, m))
                cells[[length(cells) + 1L]] <- lapply(seq_len(B), function(b) I(rep(representatives - 1L, counts[, b])))
            }
        }
        parent <- row_units
    }
    design <- survey::svrepdesign(data = d, weights = ~w, repweights = factors, combined.weights = FALSE,
                                  type = "other", scale = 1 / B, rscales = rep(1, B), mse = case$mse)
    mask <- seq_len(n) %% 4L != 2L
    list(input = list(unit_ids = units, strata = strata, selection_probabilities = unname(pi),
                      sampling_methods = unname(methods), weights = d$w, convention = case$convention),
         draws = lapply(seq_len(B), function(b) lapply(cells, function(cell) cell[[b]])),
         outcomes = unname(cbind(d$y1, d$y2)), domain = mask, scale = design$scale, mse = design$mse,
         design_df = survey::degf(design), sampling_weights = unname(weights(design, "sampling")),
         replicate_weights = factors, analysis_weights = unname(weights(design, "analysis")),
         mean = pack(survey::svymean(~y1 + y2, design, return.replicates = TRUE)),
         total = pack(survey::svytotal(~y1 + y2, design, return.replicates = TRUE)),
         domain_mean = pack(survey::svymean(~y1 + y2, design[mask, ], return.replicates = TRUE)))
}

results <- setNames(lapply(cases, reference), vapply(cases, "[[", "", "id"))
cat(jsonlite::toJSON(list(R = as.character(getRversion()), svrep = as.character(packageVersion("svrep")),
    survey = as.character(packageVersion("survey")), results = results), auto_unbox = TRUE,
    digits = NA, null = "null", pretty = TRUE), "\n", sep = "")
