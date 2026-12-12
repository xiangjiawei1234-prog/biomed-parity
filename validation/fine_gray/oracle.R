set.seed(57183)
evaluate <- function(index) {
    n <- 90L
    x <- cbind(rnorm(n), rbinom(n, 1, .5), runif(n, -1, 1))
    group <- if (index == 1) rep(1L, n) else rep(1:3, length.out = n)
    target <- rexp(n, exp(.3 * x[,1] - .6 * x[,2]))
    other <- rexp(n, .5 * exp(.2 * x[,3]))
    censor <- if (index == 4) rep(Inf, n) else rexp(n, .15 * group)
    time <- pmin(target, other, censor)
    status <- ifelse(time == target, 3L, ifelse(time == other, 2L, 9L))
    if (index >= 3) time <- ceiling(time * 5) / 5
    if (index == 5) time[group == 3] <- time[group == 3] / 3
    fit <- cmprsk::crr(time, status, x, cengroup = group, failcode = 3, cencode = 9)
    new_x <- x[1:4, ]
    list(time = time, status = status, x = x, group = group, coefficients = unname(fit$coef),
         covariance = unname(fit$var), information = unname(fit$inf), event_times = fit$uftime,
         residuals = unname(fit$res), jumps = fit$bfitj, score = fit$score, loglik = fit$loglik,
         null_loglik = fit$loglik.null, prediction = unname(t(predict(fit, new_x)[, -1])))
}
cat(jsonlite::toJSON(list(cmprsk = as.character(packageVersion("cmprsk")), cases = lapply(1:5, evaluate)),
                     digits = 17, pretty = TRUE), "\n", sep = "")
