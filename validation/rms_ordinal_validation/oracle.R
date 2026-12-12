suppressPackageStartupMessages(library(rms))
set.seed(4398)
n <- 160L
d <- data.frame(marker = rnorm(n), age = rnorm(n), noise = rnorm(n))
d$y <- as.numeric(cut(.75*d$marker - .4*d$age + rlogis(n), c(-Inf,-1,0,.85,Inf)))
run <- function(family, bw, clustered, aics = 0) {
    fit <- orm(y ~ marker + age + noise, data = d, x = TRUE, y = TRUE, family = family,
               eps = 1e-11, gradtol = 1e-8)
    units <- if (clustered) rep(1:40, rep(c(3, 5), 20)) else seq_len(n)
    args <- list(fit = fit, B = 12L, bw = bw, aics = aics, prmodsel = FALSE,
                 conf.int = .9, eps = 1e-10, gradtol = 1e-7)
    if (clustered) args$cluster <- units
    set.seed(1792)
    draws <- t(replicate(12, sample(max(units), replace = TRUE))) - 1L
    set.seed(1792)
    result <- do.call(validate, args)
    list(family = family, bw = bw, aics = aics, indices = draws, cluster = if (clustered) units else NULL,
         names = rownames(result), scores = unname(unclass(result)), kept = unname(attr(result, "kept")))
}
cases <- list(run("logistic", FALSE, FALSE), run("probit", TRUE, FALSE), run("logistic", TRUE, TRUE),
              run("loglog", FALSE, TRUE), run("cloglog", FALSE, FALSE), run("cauchit", TRUE, FALSE))
cat(jsonlite::toJSON(list(x = unname(as.matrix(d[,1:3])), y = d$y, cases = cases),
                     digits = 17, pretty = TRUE, auto_unbox = TRUE, null = "null", na = "null"))
