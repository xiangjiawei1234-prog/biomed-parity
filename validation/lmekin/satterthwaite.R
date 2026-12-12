suppressPackageStartupMessages(library(lmerTest))
set.seed(7329)
site <- rep(seq_len(14), times = sample(5:11, 14, replace = TRUE))
n <- length(site)
lab <- sample(seq_len(9), n, replace = TRUE)
x <- rnorm(n) + rnorm(14)[site]
z <- rnorm(14)[site]
y <- .4 + .3*x - .5*z + rnorm(14)[site] + .65*rnorm(9)[lab] + .5*rnorm(n)
d <- data.frame(x, z, site, lab, y)
contrasts <- rbind(diag(3), c(0, 1, -1), c(1, .2, .8))
null <- c(0, .2, -.1, .4, 0)
evaluate <- function(crossed, reml) {
    formula <- if (crossed) y ~ x + z + (1 | site) + (1 | lab) else y ~ x + z + (1 | site)
    fit <- lmerTest::lmer(formula, d, REML = reml,
                          control = lme4::lmerControl(optimizer = "bobyqa", optCtrl = list(rhoend = 1e-10)))
    tests <- do.call(rbind, lapply(seq_len(nrow(contrasts)), function(i)
        lmerTest::contest1D(fit, contrasts[i, ], rhs = null[i], confint = TRUE, level = .9)))
    joint <- function(rows, rhs) {
        result <- lmerTest::contestMD(fit, contrasts[rows, , drop = FALSE], rhs = rhs)
        list(rows = rows - 1L, rhs = rhs, expected = unname(unlist(result[1, 3:6])))
    }
    list(formula = paste(deparse(formula), collapse = " "), method = if (reml) "REML" else "ML",
         tests = unname(as.matrix(tests)), joint = list(joint(2:3, null[2:3]), joint(2:4, 0), joint(1:3, 0)))
}
cases <- list(evaluate(FALSE, TRUE), evaluate(TRUE, TRUE), evaluate(TRUE, FALSE))
cat(jsonlite::toJSON(list(version = as.character(packageVersion("lmerTest")), data = as.list(d),
                         contrasts = contrasts, null = null, cases = cases),
                     digits = 16, auto_unbox = TRUE, pretty = TRUE), "\n", sep = "")
