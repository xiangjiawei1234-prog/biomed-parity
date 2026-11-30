args <- commandArgs(trailingOnly = TRUE)
cases <- jsonlite::read_json(args[[1L]])
ns <- loadNamespace("rms")

fixture <- function(id) {
    if (id == "rounded_exact") {
        x <- c(2.003, .99997, 1.00002, 1.998, 1.99799, 5.12346, 5.12347)
        return(cbind(x, x))
    }
    if (id == "right_tail") {
        return(cbind(c(.1, .25, 1.25, 1.75, 2, 3, 3, 4, 1.25, 2),
                     c(Inf, .25, 1.25, Inf, 2, 3, Inf, Inf, Inf, 2)))
    }
    if (id == "mixed_support") {
        x <- rep(c(.03, 2.11, 4.25, 6.27, 8.42), each = 14)
        return(cbind(c(x, -Inf, -Inf, 2.8, 4.5, 1.9, 3.8, 5.7, 1.7, 3.2, 6),
                     c(x, 3.8, 5.8, Inf, Inf, 2.5, 6.4, 6.5, 8.5, 7.1, 8.43)))
    }
    if (id == "without_exact") {
        return(cbind(c(0, .5, 8, 9, 12, 13), c(2, 3, 10, 11, 14, 16)))
    }
    x <- rep(c(0, 10, 16), each = 10)
    cbind(c(x, 0, 2, -Inf, 12), c(x, 4, 10, 5, Inf))
}

open_fit <- function(start, end, x, initial) {
    k <- length(initial) - 1L
    unpack <- function(z) c(z[1], z[1] - cumsum(exp(z[2:k])), z[k + 1L])
    likelihood <- function(z) {
        parameters <- unpack(z)
        exceedance <- plogis(outer(x * parameters[k + 1L], parameters[seq_len(k)], "+"))
        exceedance <- cbind(1, exceedance, 0)
        i <- seq_along(x)
        -sum(log(exceedance[cbind(i, start + 1L)] - exceedance[cbind(i, end + 2L)]))
    }
    start_value <- c(initial[1], log(-diff(initial[seq_len(k)])), 0)
    opt <- optim(start_value, likelihood, method = "BFGS",
                 control = list(reltol = 1e-14, ndeps = rep(1e-5, length(start_value))))
    stopifnot(opt$convergence == 0L)
    list(parameters = unpack(opt$par), log_likelihood = -opt$value)
}

reference <- function(case) {
    input <- fixture(case$id)
    obs <- rms::Ocens(input[, 1], input[, 2])
    absent_exact <- case$id == "without_exact"
    if (absent_exact) {
        error <- tryCatch({rms::Ocens2ord(obs); ""}, error = conditionMessage)
        stopifnot(grepl("no uncensored observations", error))
        scale <- 10^case$precision
        intersection <- get("Ocens_maxintersect", ns)(round(input[, 1] * scale), round(input[, 2] * scale))
        fitted <- get("Ocens_npmle", ns)(intersection$ai, intersection$bi, m = length(intersection$L))
        result <- cbind(intersection$ai, intersection$bi)
        left <- intersection$L / scale
        right <- intersection$R / scale
        survival <- fitted$surv
    } else {
        result <- suppressMessages(rms::Ocens2ord(obs, precision = case$precision,
                                     cons = if (case$consolidate) "intervals" else "none"))
        left <- attr(result, "levels")
        right <- attr(result, "upper")
        if (is.null(right)) right <- left
        survival <- attr(result, "npsurv")$surv
        if (is.null(survival)) {
            survival <- rev(cumsum(rev(tabulate(result[, 1], nbins = length(left)) / nrow(result))))
        }
    }
    right_only <- case$id == "right_tail"
    below <- is.infinite(result[, 1])
    above <- is.infinite(result[, 2]) & !is.na(result[, 1])
    start <- ifelse(below | is.na(result[, 1]), 0L, result[, 1] - 1L + (above & right_only))
    end <- ifelse(above | is.na(result[, 1]) | is.na(result[, 2]), length(left) - 1L, result[, 2] - 1L)
    prediction <- NULL
    x <- NULL
    if (isTRUE(case$fit)) {
        x <- sin(seq_len(nrow(input)) / 1.3)
        initial <- c(qlogis(survival[-1L]), 0)
        fit <- rms::orm.fit(matrix(x, ncol = 1, dimnames = list(NULL, "x")), result, initial = initial,
                            compstats = FALSE, maxit = 100L, eps = 4e-12, gradtol = 1e-8)
        stopifnot(!fit$fail)
        prediction <- list(rms = list(parameters = unname(coef(fit)), log_likelihood = -fit$deviance[2L] / 2),
                           open = open_fit(start, end, x, initial))
    }
    list(input = unname(input), support_lower = left, support_upper = right, lower_codes = start, upper_codes = end,
         left_censored = below, right_censored = above, survival = survival, predictor = x, fit = prediction)
}

out <- setNames(lapply(cases, reference), vapply(cases, "[[", "", "id"))
cat(jsonlite::toJSON(list(R = as.character(getRversion()), rms = as.character(packageVersion("rms")), results = out),
    auto_unbox = TRUE, digits = NA, null = "null", na = "string", pretty = TRUE), "\n", sep = "")
