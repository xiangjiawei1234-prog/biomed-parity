set.seed(17921)
evaluate <- function(i) {
    n <- if (i == 6) 360L else 110L
    x <- cbind(rnorm(n), rbinom(n, 1, .5))
    z <- cbind(x[, 2], rnorm(n))
    group <- rep(1:2, each = n/2)
    time <- rexp(n, exp(.25 * x[, 1] + .45 * x[, 2]))
    status <- sample(0:2, n, TRUE)
    if (i == 2) time <- ceiling(time * 4) / 4
    tf <- function(t) cbind(t, log1p(t))
    if (i == 7) {
        group <- rep(1:11, each=10)
        time <- ceiling(time * 8) / 8
    }
    if (i == 6) x <- cbind(x, matrix(rnorm(20*n), n, 20))
    if (i %in% 4:5) {
        if (i == 5) time <- ceiling(time * 15) / 15
        tf <- function(t) cbind(as.numeric(t >= .5), ifelse(t < .25 | t >= 1, -1, 1))
    }
    if (i == 3) {
        model <- cmprsk::crr(time, status, cov2 = z, tf = tf, cengroup = group)
        prediction <- predict(model, cov1 = matrix(numeric(), 3, 0), cov2 = z[1:3, ])
    } else {
        model <- cmprsk::crr(time, status, x, z, tf, cengroup = group)
        prediction <- predict(model, x[1:3, ], z[1:3, ])
    }
    list(time = time, status = status, group = group, x = if (i == 3) NULL else x, z = z,
         coefficients = unname(model$coef), covariance = unname(model$var), information = unname(model$inf),
         residuals = unname(model$res), jumps = model$bfitj, loglik = model$loglik,
         prediction = unname(t(prediction[, -1])))
}
cat(jsonlite::toJSON(lapply(1:7, evaluate), digits = 17, null = "null", pretty = TRUE), "\n", sep = "")
