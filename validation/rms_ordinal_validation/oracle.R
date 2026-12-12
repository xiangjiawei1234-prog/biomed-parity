suppressPackageStartupMessages(library(rms))
set.seed(4398)
n <- 160L
d <- data.frame(marker = rnorm(n), age = rnorm(n), noise = rnorm(n))
d$y <- as.numeric(cut(.75*d$marker - .4*d$age + rlogis(n), c(-Inf,-1,0,.85,Inf)))
run <- function(family, bw, clustered, aics = 0, method = "boot", B = 12L, stratified = FALSE) {
    fit <- orm(y ~ marker + age + noise, data = d, x = TRUE, y = TRUE, family = family,
               eps = 1e-11, gradtol = 1e-8)
    units <- if (clustered) rep(1:40, rep(c(3, 5), 20)) else seq_len(n)
    args <- list(fit = fit, method = method, B = B, bw = bw, aics = aics, prmodsel = FALSE,
                 conf.int = .9, eps = 1e-10, gradtol = 1e-7)
    if (clustered) args$cluster <- units
    if (stratified) args$group <- c(1L, rep(2:4, length.out = n - 1L))
    set.seed(1792)
    order <- draws <- NULL
    if (stratified) {
        draws <- t(replicate(B, {
            rows <- seq_len(n)
            for (g in split(seq_len(n), args$group))
                if (length(g) > 1L) rows[g] <- sample(g, replace = TRUE)
            rows
        })) - 1L
    } else if (method == "crossvalidation") order <- sample(n) - 1L else
        draws <- t(replicate(B, sample(max(units), replace = method != "randomization"))) - 1L
    set.seed(1792)
    result <- do.call(validate, args)
    list(method = method, group = args$group, B = B, order = order, family = family, bw = bw, aics = aics, indices = draws, cluster = if (clustered) units else NULL,
         names = rownames(result), scores = unname(unclass(result)), kept = unname(attr(result, "kept")))
}
cases <- list(run("logistic", FALSE, FALSE), run("probit", TRUE, FALSE), run("logistic", TRUE, TRUE),
              run("loglog", FALSE, TRUE), run("cloglog", FALSE, FALSE), run("cauchit", TRUE, FALSE),
              run("logistic", TRUE, FALSE, method = "crossvalidation", B = 5L),
              run("probit", TRUE, FALSE, method = ".632", B = 24L),
              run("logistic", FALSE, FALSE, method = "randomization", B = 12L),
              run("logistic", TRUE, FALSE, stratified = TRUE))
cat(jsonlite::toJSON(list(x = unname(as.matrix(d[,1:3])), y = d$y, cases = cases),
                     digits = 17, pretty = TRUE, auto_unbox = TRUE, null = "null", na = "null"))
