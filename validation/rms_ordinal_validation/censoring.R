suppressPackageStartupMessages(library(rms))
set.seed(1906)
n <- 160L
x <- rnorm(n)
z <- rnorm(n)
y <- as.numeric(cut(.65*x - .3*z + rlogis(n), c(-Inf, -1, 0, 1, Inf)))
run <- function(mixed) {
    d <- data.frame(x, z, lo = y, hi = y)
    selected <- seq(2, n, 8)
    d$hi[selected] <- Inf
    d$lo[selected] <- rep(1:2, length.out = length(selected))
    if (mixed) {
        d$lo[c(11, 37, 71)] <- -Inf
        d$hi[c(11, 37, 71)] <- 3
        d$lo[c(8, 29, 67)] <- 1
        d$hi[c(8, 29, 67)] <- 3
    }
    model <- orm(Ocens(lo, hi) ~ x + z, data = d, x = TRUE, y = TRUE, eps = 1e-10, gradtol = 1e-7)
    set.seed(3914)
    indices <- t(replicate(10, sample(n, replace = TRUE))) - 1L
    set.seed(3914)
    result <- validate(model, B = 10, conf.int = .90, eps = 1e-10, gradtol = 1e-7)
    list(lo = d$lo, hi = d$hi, indices = indices, scores = unname(unclass(result)),
         coef = unname(coef(model)), deviance = model$deviance, cut = model$interceptRef)
}
cat(jsonlite::toJSON(list(x = cbind(x,z), cases = list(run(FALSE), run(TRUE))),
                     digits = 17, auto_unbox = TRUE, pretty = TRUE, na = "string"))
