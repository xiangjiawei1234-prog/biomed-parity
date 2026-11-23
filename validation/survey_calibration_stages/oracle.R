# Public survey calibration plus independent weighted cluster aggregation.
suppressPackageStartupMessages(library(survey))
options(survey.lonely.psu = "fail", survey.use_rcpp = FALSE)
cases <- jsonlite::fromJSON(commandArgs(TRUE)[1L], simplifyVector = FALSE)

synthetic <- function() {
    i <- seq_len(32)
    psu <- rep(LETTERS[1:4], each = 8)
    ssu <- rep(rep(c("East", "West"), each = 4), 4)
    stratum <- rep(c("Urban", "Rural"), each = 16)
    p1 <- ifelse(stratum == "Urban", 0.5, 0.4)
    p2 <- rep(c(0.5, 0.5, 0.4, 0.4), each = 8)
    p3 <- rep(c(0.45, 0.65, 0.55, 0.60, 0.42, 0.62, 0.53, 0.51), 4)
    # Each unit's sampling fraction is constant within its final-stage stratum.
    f3 <- rep(c(0.4, 0.5), each = 4, length.out = 32)
    x <- ((i * 17) %% 33) / 13 + rep(c(0.2, 1.2, 0.9, 1.5), each = 8)
    y <- 0.9 + 0.35 * x + sin(i / 2)
    z <- (i %% 8) * 0.11 + cos(i / 3)
    data.frame(psu, ssu, stratum, unit = i, p1, p2, p3, f3, x, y, z, v = 0.7 + (i %% 8) / 9)
}

result <- function(design, original = NULL) {
    totals <- svytotal(~ y + z, design)
    w <- weights(design, type = "sampling")
    controls <- drop(crossprod(cbind(1, design$variables$x), w))
    list(weights = unname(w), totals = unname(coef(totals)), covariance = unname(vcov(totals)),
         controls = controls, df = degf(design), multipliers = if (!is.null(original)) unname(w / original))
}

collapsed <- function(data, index, weights, target, case, v) {
    groups <- unique(index)
    atom <- data.frame(
        w = vapply(groups, function(g) sum(weights[index == g]), numeric(1L)),
        x = vapply(groups, function(g) weighted.mean(data$x[index == g], weights[index == g]), numeric(1L)),
        v = vapply(groups, function(g) weighted.mean(v[index == g], weights[index == g]), numeric(1L))
    )
    # A replicate may omit a unit. Its control distribution is immaterial.
    atom$x[atom$w == 0] <- 0
    atom$v[atom$w == 0] <- 1
    active <- atom$w > 0
    collapsed <- svydesign(~1, weights = ~w, data = atom[active, , drop = FALSE])
    bounds <- if (is.null(case$bounds)) c(-Inf, Inf) else unlist(case$bounds)
    fit <- calibrate(collapsed, ~x, target, calfun = case$calfun, bounds = bounds,
                     variance = if (isTRUE(case$variance)) atom$v[active] else NULL, epsilon = 1e-11)
    factor <- numeric(length(groups))
    factor[active] <- weights(fit) / atom$w[active]
    unname(weights * factor[match(index, groups)])
}

dataset <- synthetic()
design <- svydesign(~psu + ssu + unit, probs = ~p1 + p2 + p3, strata = ~stratum,
                    fpc = ~p1 + p2 + f3, data = dataset, nest = TRUE)
base <- unname(weights(design))
groups <- apply(dataset[, c("psu", "ssu")], 1L, paste, collapse = "/")
control <- cbind("(Intercept)" = 1, "x" = dataset$x)
ref <- lapply(cases, function(case) {
    v <- if (isTRUE(case$variance)) dataset$v else rep(1, nrow(dataset))
    if (case$mode == "within") {
        stage <- case$stage
        prefix <- apply(dataset[, seq.int(5, 4 + stage), drop = FALSE], 1, prod)
        native_groups <- if (stage == 1L) dataset$psu else groups
        qualified <- design$cluster[[stage]]
        native_names <- unique(native_groups)
        known <- lapply(seq_along(native_names), function(index) {
            rows <- which(native_groups == native_names[index])
            count <- sum(base[rows] * prefix[rows])
            moment <- sum(control[rows, 2] * base[rows] * prefix[rows])
            c("(Intercept)" = count * (1.05 + index * 0.004), x = moment * (1.025 + index * 0.006))
        })
        names(known) <- native_names
        ordered <- match(unique(qualified), qualified)
        population <- unname(known[match(native_groups[ordered], names(known))])
        model <- if (isTRUE(case$ultimate)) {
            svydesign(~psu + ssu + unit, probs = ~p1 + p2 + p3, strata = ~stratum,
                      data = dataset, nest = TRUE)
        } else design
        fitted <- calibrate(model, ~x, population, stage = stage, variance = if (isTRUE(case$variance)) v)
        expected <- result(fitted, base)
        achieved <- lapply(native_names, function(g) {
            rows <- which(native_groups == g)
            unname(colSums(control[rows, , drop = FALSE] * expected$weights[rows] * prefix[rows]))
        })
        names(achieved) <- native_names
        return(list(known = known, expected = expected, prefix_weights = 1 / prefix, conditional = achieved))
    }

    total <- setNames(drop(crossprod(control, base)) * c(1.04, 1.072), colnames(control))
    index <- if (case$stage == 1L) dataset$psu else groups
    bounds <- if (is.null(case$bounds)) c(-Inf, Inf) else unlist(case$bounds)
    rv <- if (isTRUE(case$variance)) v else NULL
    if (case$mode == "aggregate") {
        fit <- calibrate(design, ~x, total, aggregate.stage = case$stage, calfun = case$calfun,
                         bounds = bounds, variance = rv, epsilon = 1e-11)
        return(list(population = unname(total), index = index, survey = result(fit, base),
                    standard_weights = collapsed(dataset, index, base, total, case, v)))
    }

    phase <- seq_len(nrow(dataset))
    multipliers <- cbind(
        0.8 + 0.14 * ((phase + 2) %% 5),
        0.75 + 0.16 * ((phase + 5) %% 6),
        0.82 + 0.13 * ((phase * 3) %% 5),
        0.91 + 0.11 * ((phase - 2) %% 4)
    )
    multipliers[seq_len(3), 1L] <- if (isTRUE(case$combined)) 0 else 0.6
    multipliers[dataset$psu == "D" & dataset$ssu == "West", 2L] <- if (isTRUE(case$combined)) 0 else 0.65
    matrix <- if (isTRUE(case$combined)) multipliers * base else multipliers
    replica <- svrepdesign(repweights = matrix, weights = rep(1, nrow(dataset)) * base,
                          data = dataset, type = "other", combined.weights = case$combined,
                          mse = TRUE, scale = 1/ncol(matrix), rscales = rep(1, ncol(matrix)))
    fit <- withCallingHandlers(
        calibrate(replica, ~x, total, aggregate.index = index, calfun = case$calfun,
                  bounds = bounds, variance = rv, epsilon = 1e-11, compress = FALSE),
        warning = function(w) {
            if (grepl("not constant within clusters", conditionMessage(w))) invokeRestart("muffleWarning")
        }
    )
    weights_standard <- collapsed(dataset, index, base, total, case, v)
    replicate_standard <- vapply(seq_len(ncol(matrix)), function(j) {
        collapsed(dataset, index, base * multipliers[, j], total, case, v)
    }, numeric(nrow(dataset)))
    list(index = index, population = unname(total), replicate_input = matrix,
         survey = result(fit, base), survey_analysis = unname(weights(fit, type = "analysis")),
         standard_weights = weights_standard, standard_analysis = replicate_standard)
})
names(ref) <- vapply(cases, "[[", character(1), "id")
data <- list(weights = base, clusters = unname(as.matrix(dataset[, c("psu", "ssu", "unit")])),
             strata = dataset$stratum, variables = unname(control), outcomes = unname(as.matrix(dataset[, c("y", "z")])),
             variance = dataset$v, stage_probs = unname(as.matrix(dataset[, c("p1", "p2", "p3")])),
             fpc = unname(as.matrix(dataset[, c("p1", "p2", "f3")])))
cat(jsonlite::toJSON(list(versions = list(R = as.character(getRversion()), survey = as.character(packageVersion("survey"))),
    data = data, results = ref), digits = NA, auto_unbox = TRUE, null = "null", pretty = TRUE), "\n", sep = "")
