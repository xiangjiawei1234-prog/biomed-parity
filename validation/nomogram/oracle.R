args <- commandArgs(trailingOnly = TRUE)
if (length(args) != 1L) stop("Usage: Rscript oracle.R cases.json")
suppressPackageStartupMessages(library(rms))
cases <- jsonlite::read_json(args[[1L]], simplifyVector = FALSE)

j <- 0:179
age <- (((j * 13) %% 41) - 20) / 4
z <- (((j * 7) %% 19) - 9) / 7
treated <- j %% 2
arm <- factor(ifelse(treated == 1L, "therapy", "control"), levels = c("control", "therapy"))
continuous <- .75 + .21 * age + .1 * age^2 + .48 * z - .8 * treated + .2 * sin(j)
binary <- as.integer(((j * 8917) %% 487) / 487 <
                    plogis(-.35 + .16 * age + .08 * age^2 + .3 * z + treated * (.3 - .2 * age)))
data <- data.frame(age, z, arm, continuous, binary)
dd <- datadist(data[c("age", "arm", "z")])
options(datadist = dd)
knots <- c(-4, -1, 1.5, 4)

page_layout <- function(axes, count, separate) {
    draw <- getS3method("plot", "nomogram")
    scope <- new.env(parent = environment(draw))
    environment(draw) <- scope
    pages <- list()
    scope$plot <- function(...) {
        pages[[length(pages) + 1L]] <<- numeric()
        graphics::plot(...)
    }
    scope$text <- function(x, y, ...) {
        if (length(x) == 1 && x < 0) pages[[length(pages)]] <<- c(pages[[length(pages)]], y)
        graphics::text(x, y, ...)
    }
    grDevices::pdf(NULL)
    on.exit(grDevices::dev.off())
    draw(axes, naxes = count, total.sep.page = separate)
    lapply(pages, I)
}

evaluate <- function(case) {
    additive <- case$model == "ols"
    fit <- if (additive) {
        ols(continuous ~ rcs(age, knots) + arm + z, data = data, x = TRUE, y = TRUE)
    } else {
        lrm(binary ~ rcs(age, knots) * arm + z, data = data, x = TRUE, y = TRUE, maxit = 100L,
            eps = 1e-10)
    }
    scale <- if (additive) exp else plogis
    axes <- if (isTRUE(case$automatic)) {
        nomogram(fit, fun = list(outcome = scale), nint = case$n_ticks, maxscale = case$max_points,
                 conf.int = unlist(case$confidence), conf.lp = case$confidence_linear)
    } else {
        nomogram(fit, age = unlist(case$age), z = unlist(case$z), lp.at = unlist(case$lp),
                 fun = list(outcome = scale), fun.lp.at = unlist(case$outcome_at), maxscale = case$max_points)
    }
    info <- attr(axes, "info")
    summarize_confidence <- function(points, se) {
        if (!length(se)) return(NULL)
        points <- as.numeric(points)
        se <- as.numeric(se)
        margin <- outer(se, qnorm((1 + unlist(case$confidence)) / 2))
        list(points = I(points), se = I(se), lower = points - margin, upper = points + margin)
    }
    settings <- names(axes)[!names(axes) %in% c("total.points", "lp", "outcome")]
    details <- lapply(axes[settings], function(axis) {
        predictor <- attr(axis, "info")$predictor
        by <- if (predictor == "age" && !additive) unique(as.character(axis$arm)) else NULL
        list(predictor = predictor, by = by, ticks = I(axis[[predictor]]),
             effects = I(axis$Xbeta), points = I(axis$points),
             confidence = summarize_confidence(axis$points, axis$se.fit * info$sc))
    })
    bootstrap <- NULL
    if (isTRUE(case$automatic)) {
        set.seed(947)
        boot <- bootcov(fit, B = 59, coef.reps = TRUE, pr = FALSE)
        draws <- boot$boot.Coef[, seq_along(coef(fit)), drop = FALSE]
        levels <- unlist(case$confidence)
        summarize <- function(points, matrix) {
            projection <- sweep(draws, 2, coef(fit)) %*% t(matrix) * info$sc
            values <- sweep(projection, 2, points, "+")
            bounds <- function(probs) t(apply(values, 2, quantile, probs = probs, names = FALSE))
            list(points = I(points), se = I(apply(values, 2, sd)),
                 lower = bounds((1 - levels) / 2), upper = bounds((1 + levels) / 2))
        }
        designs <- lapply(axes[settings], function(axis) {
            frame <- data.frame(age = rep(0, length(axis$points)), arm = "control", z = 0)
            for (key in intersect(names(frame), names(axis))) frame[[key]] <- axis[[key]]
            cbind(1, predict(fit, newdata = frame, type = "x"))
        })
        intervals <- Map(function(axis, design) summarize(axis$points, design), axes[settings], designs)
        full <- do.call(rbind, designs)
        lp <- drop(full %*% coef(fit))
        bootstrap <- list(draws = unname(draws), axes = unname(intervals),
                          linear = summarize((sort(lp) - info$Intercept) * info$sc, full[order(lp), ]))
    }
    list(bootstrap = bootstrap, pages = page_layout(axes, 3, FALSE), separate = page_layout(axes, 5, TRUE),
         axes = unname(details), scale = info$sc, zero = info$Intercept,
         score_ticks = I(pretty(c(0, case$max_points), n = info$nint)),
         lp_points = I(axes$lp$x), lp_ticks = I(axes$lp$x.real), total_ticks = I(axes$total.points$x),
         outcome_label = I(axes$outcome$x.real),
         outcome_lp = I(axes$outcome$x / info$sc + info$Intercept), outcome_points = I(axes$outcome$x),
         linear_confidence = summarize_confidence(axes$lp$conf$x, axes$lp$conf$se))
}
results <- lapply(cases, evaluate)
names(results) <- vapply(cases, function(case) case$id, character(1))
pretty_cases <- list(
    list(values = c(-.07, .19), n = 7L), list(values = c(-.02, 1.25), n = 4L),
    list(values = c(-30, -5), n = 12L), list(values = c(9, 72), n = 4L),
    list(values = pi, n = 10L), list(values = 0, n = 10L), list(values = c(100, 100 + 1e-13), n = 7L),
    list(values = c(.001, .001 + 2e-19), n = 3L), list(values = c(-1e100, 1e100), n = 9L),
    list(values = c(0, .0000153), n = 10L)
)
pretty_cases <- lapply(pretty_cases, function(case) c(case, list(ticks = I(pretty(case$values, n = case$n)))))
cat(jsonlite::toJSON(list(r_version = as.character(getRversion()),
    package_version = as.character(packageVersion("rms")), results = results, pretty_cases = pretty_cases),
    auto_unbox = TRUE, digits = NA, pretty = TRUE, na = "null", null = "null"), "\n", sep = "")
