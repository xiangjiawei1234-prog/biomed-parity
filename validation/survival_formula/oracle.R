args <- commandArgs(trailingOnly = TRUE)
stopifnot(length(args) == 1L)
specs <- jsonlite::fromJSON(args[1], simplifyVector = FALSE)
suppressPackageStartupMessages(library(survival))

d <- expand.grid(arm = c("treated", "control"), hospital = c("North", "South"),
                 block = c(2L, 10L), individual = seq_len(12L), stringsAsFactors = FALSE)
i <- seq_len(nrow(d))
d$arm <- factor(d$arm, levels = c("treated", "waitlist", "control"))
d$t <- (i * 13L %% 47L) / 7 + 0.25
d$event <- as.integer((i * 17L + i %/% 8L) %% 11L < 6L)
d$status12 <- d$event + 1L
d$probability <- exp(-d$t * (0.2 + (i %% 4L) / 20))
d$eligible <- (i %% 6L != 0L) & (i %% 9L != 0L)
d$t[c(3L, 55L)] <- NA_real_
d$event[c(17L, 45L)] <- NA_integer_
d$status12[c(17L, 45L)] <- NA_integer_
d$arm[c(8L, 71L)] <- NA
d$hospital[11L] <- NA_character_
d$block[c(44L, 53L)] <- NA_integer_
d$probability[7L] <- NA_real_
d[["time + weeks"]] <- d$t
d[["hospital region"]] <- d$hospital

retime <- function(x, amount) log1p(x + amount)
event_code <- function(status, observed) status == observed
block_group <- function(x, limit) ifelse(x >= limit, "High", "Low")
keep_row <- function(eligible, block) eligible & (is.na(block) | block >= 5)
site_group <- function(x) ifelse(is.na(x), "Unknown", x)
`reference curve` <- function(x, rate) exp(-x * rate)

compare <- function(case) {
    rows <- if (!is.null(case$subset_expression)) {
        which(eval(parse(text = case$subset_expression), envir = d))
    } else if (isTRUE(case$subset)) which(d$eligible) else i
    arguments <- list(formula = as.formula(case$formula), data = d, subset = rows, na.action = na.omit)
    if (!is.null(case$rho)) arguments$rho <- case$rho
    if (case$id == "administrative_no_events") {
        fit <- suppressWarnings(do.call(survdiff, arguments))
        stopifnot(is.nan(fit$pvalue), sum(fit$obs) == 0)
    } else fit <- do.call(survdiff, arguments)
    if (case$id == "normal_reference") stopifnot(fit$exp == Inf, is.finite(fit$chisq))
    omitted <- as.integer(names(fit$na.action))
    result <- list(observed = unname(fit$obs), expected = unname(fit$exp), variance = unname(fit$var),
                   statistic = fit$chisq, pvalue = fit$pvalue, used_rows = I(setdiff(rows, omitted) - 1L),
                   omitted_rows = I(omitted - 1L), n = as.integer(fit$n))
    if (!is.null(names(fit$n))) {
        result$groups <- I(names(fit$n))
        result$strata <- if (is.null(fit$strata)) NULL else I(names(fit$strata))
        result$strata_counts <- if (is.null(fit$strata)) NULL else I(as.integer(fit$strata))
    }
    list(id = case$id, expected = result)
}

cat(jsonlite::toJSON(list(survival_version = as.character(packageVersion("survival")),
                         data = as.list(d), levels = list(arm = levels(d$arm)), cases = lapply(specs, compare)),
                     auto_unbox = TRUE, digits = NA, null = "null", na = "null", pretty = TRUE))
