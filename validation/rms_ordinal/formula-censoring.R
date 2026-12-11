suppressPackageStartupMessages(library(rms))

set.seed(614)
n <- 145L
x <- rnorm(n)
group <- factor(sample(c("control", "active"), n, replace = TRUE), levels = c("control", "active"))
latent <- .7 * x + .3 * (group == "active") + rlogis(n)
y <- 1L + rowSums(outer(latent, c(-1.2, -.5, .3, 1.1), ">"))
new <- data.frame(x = c(-1, 0, 1, NA), group = group[c(1, 2, 3, 4)])

run <- function(mixed) {
    d <- data.frame(lo = y, hi = y, x = x, group = group)
    d$hi[c(5, 57, 88)] <- Inf
    d$lo[c(5, 57, 88)] <- c(2, 3, 5)
    if (mixed) {
        d$lo[c(10, 50)] <- -Inf
        d$hi[c(10, 50)] <- c(2, 3)
        d$lo[c(24, 91)] <- c(1, 3)
        d$hi[c(24, 91)] <- c(3, 5)
    }
    d$x[c(2, 3)] <- NA
    d$lo[14] <- d$hi[14] <- NA
    fit <- orm(Ocens(lo, hi) ~ x + group, d, x = TRUE, y = TRUE,
               maxit = 100, eps = 5e-13, gradtol = 1e-8)
    stopifnot(!fit$fail)
    list(id = if (mixed) "mixed_censoring" else "right_censored",
         data = as.list(d), used = I(as.integer(rownames(fit$x)) - 1L), levels = I(as.numeric(fit$yunique)),
         coefficients = I(unname(coef(fit))), covariance = unname(vcov(fit, intercepts = "all")),
         probabilities = unname(predict(fit, newdata = new, type = "fitted.ind")))
}

cat(jsonlite::toJSON(list(new_data = as.list(new), cases = list(run(FALSE), run(TRUE))),
                     digits = 16, auto_unbox = TRUE, pretty = TRUE, na = "string"), "\n", sep = "")
