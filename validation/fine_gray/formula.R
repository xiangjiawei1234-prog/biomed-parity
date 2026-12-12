library(prodlim)
set.seed(3169)
n <- 140L
age <- rnorm(n, 55, 10)
arm <- factor(rep(c("standard", "low", "high"), length.out = n), levels = c("standard", "low", "high"))
marker <- rexp(n)
site <- rep(c("north", "south"), each = n / 2)
time <- ceiling(5 * rexp(n, exp(.01 * age + .4 * (arm == "low")))) / 5
status <- sample(0:2, n, replace = TRUE)
dat <- data.frame(time, status, age, arm, marker, site)
selected <- seq_len(n) %% 4 != 0
dat$age[c(2, 7)] <- NA
dat$marker[5] <- NA
keep <- selected & complete.cases(dat)
d <- dat[keep, ]
x <- model.matrix(~ age * arm + log1p(marker), d)[, -1]
fit <- cmprsk::crr(d$time, d$status, x, cengroup = d$site, failcode = 2)
direct <- riskRegression::FGR(Hist(time, status) ~ age + arm + marker, data = d, cause = 2)
varying <- riskRegression::FGR(Hist(time, status) ~ age + arm + cov2(marker), data = d, cause = 2)
new <- d[c(1, 6, 9), ]
new_x <- model.matrix(~ age * arm + log1p(marker), new)[, -1]
cat(jsonlite::toJSON(list(data = as.list(dat), selected = selected, included = which(keep) - 1L,
                         new = as.list(new[c("age", "arm", "marker")]), levels = levels(arm),
                         coefficients = unname(fit$coef), covariance = unname(fit$var),
                         prediction = unname(t(predict(fit, new_x)[, -1])),
                         varying = unname(varying$crrFit$coef),
                         varying_prediction = unname(predict(varying, newdata = new, times = c(.2, .5, 1))),
                         direct = unname(direct$crrFit$coef), version = as.character(packageVersion("riskRegression"))),
                     digits = 17, na = "null", pretty = TRUE), "\n", sep = "")
