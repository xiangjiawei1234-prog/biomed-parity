suppressPackageStartupMessages(library(rms))

set.seed(91302)
n <- 230L
age <- runif(n, -2.3, 2.1)
arm <- factor(sample(c("control", "active", "other"), n, TRUE), levels = c("control", "active", "other"))
marker <- rnorm(n)
grade <- ordered(sample(c("2", "4", "9"), n, TRUE), levels = c("2", "4", "9"))
latent <- .25 * age - .18 * age^2 + .35 * (arm == "active") + .27 * marker + rlogis(n)
outcomes <- c("severe", "moderate", "well")
y <- ordered(outcomes[1L + (latent > -.8) + (latent > .65)], levels = outcomes)
d <- data.frame(y = y, age = age, arm = arm, marker = marker, grade = grade, exposure = rnorm(n, sd = .32),
                precision = runif(n, .5, 2))
d[["serum level"]] <- exp(d$marker / 2)
d$age[c(6, 92)] <- NA
d$marker[c(3, 31)] <- NA
d$y[15] <- NA
d$exposure[9] <- NA
d$precision[19] <- NA
new <- d[c(6, 31, 214, 61, 12), setdiff(names(d), "y")]

age_basis <- function(x) {
    result <- cbind(age_line = x, age_hinge = pmax(x - .3, 0))
    attr(result, "nonlinear") <- 2L
    result
}
marker_basis <- function(x) {
    result <- cbind(marker_line = x, marker_curve = x^2)
    attr(result, "nonlinear") <- 2L
    result
}
active_basis <- function(x) x == "active"

cases <- list(
    list(id = "spline_treatment_interaction", formula = "y ~ rcs(age,4) * arm + marker", size = 186L, family = "logistic"),
    list(id = "scored_linear_spline", formula = "y ~ scored(grade) + lsp(age,c(-.7,.8)) + arm", size = 203L, family = "probit"),
    list(id = "explicit_knots_and_polynomial", formula = "y ~ rcs(age,c(-1.8,-.5,.6,1.7)) + pol(marker,2)",
         size = 200L, family = "logistic"),
    list(id = "escaped_column", formula = "y ~ 0 + log(`serum level`) + age + marker + marker:age",
         size = 213L, family = "logistic"),
    list(id = "offset_weights", formula = "y ~ arm + marker + offset(exposure)", size = 221L, family = "probit"),
    list(id = "restricted_reverse",
         formula = "y ~ rcs(age,4) + rcs(marker,4) + rcs(marker,4) %ia% rcs(age,4) + arm",
         size = 211L, family = "logistic"),
    list(id = "restricted_treatment", formula = "y ~ rcs(age,4) + arm + rcs(age,4) %ia% arm",
         size = 214L, family = "logistic"),
    list(id = "restricted_linear", formula = "y ~ rcs(age,4) + rcs(marker,4) + age %ia% marker",
         size = 208L, family = "logistic"),
    list(id = "general_basis_fixed", formula = "y ~ gTrans(age, age_basis) + gTrans(arm, parms=active_basis) + marker",
         size = 212L, family = "probit"),
    list(id = "general_basis_restricted",
         formula = "y ~ gTrans(age, age_basis) + gTrans(marker, marker_basis) + gTrans(marker, marker_basis) %ia% gTrans(age, age_basis)",
         size = 212L, family = "logistic")
)
# Give the escaped numeric expression a distinct signal from marker.
d[["serum level"]] <- d[["serum level"]] * exp(rnorm(n, sd = .16))
new[["serum level"]] <- d[c(6, 31, 214, 61, 12), "serum level"]

evaluate <- function(case) {
    design_formula <- as.formula(case$formula)
    selected <- seq_len(case$size)
    offset_case <- case$id == "offset_weights"
    subset <- if (offset_case) selected[complete.cases(d[selected, c("precision", "exposure")])] else selected
    raw <- orm(design_formula, data = d[subset, ], x = TRUE, y = TRUE, family = case$family, eps = 5e-13, gradtol = 1e-8, tol = 1e-11, maxit = 100)
    used <- as.integer(rownames(raw$x))
    nx <- predict(raw, newdata = new, type = "x")
    fit <- raw
    if (offset_case) {
        with_offset <- orm.fit(raw$x, d$y[used], offset = d$exposure[used], family = case$family, eps = 5e-13, gradtol = 1e-8, tol = 1e-11, maxit = 100)
        stopifnot(max(abs(coef(with_offset) - coef(raw))) < 1e-10)
        fit <- orm.fit(raw$x, d$y[used], offset = d$exposure[used], weights = d$precision[used], normwt = TRUE,
                       family = case$family, eps = 5e-13, gradtol = 1e-8, tol = 1e-11, maxit = 100)
        for (model in list(raw, fit)) {
            lp <- model$linear.predictors
            fixed <- drop(raw$x %*% tail(coef(model), ncol(raw$x))) + coef(model)[attr(lp, "intercepts")]
            stopifnot(max(abs(lp - fixed)) < 1e-12)
        }
        fit$x <- raw$x
        fit$y <- raw$y
        k <- length(outcomes) - 1
        probabilities <- function(coefficient, offset) {
            eta <- drop(nx %*% tail(coefficient, ncol(nx))) + offset
            ep <- pnorm(outer(eta, head(coefficient, k), "+"))
            cbind(1 - ep[, 1], ep[, 1] - ep[, 2], ep[, 2])
        }
        direct <- unname(predict(raw, newdata = new, type = "fitted.ind"))
        case$offset_prediction_difference <- max(abs(direct - probabilities(coef(raw), new$exposure)), na.rm = TRUE)
        stopifnot(max(abs(direct - probabilities(coef(raw), 0)), na.rm = TRUE) < 1e-10)
        fitted <- probabilities(fit$coefficients, new$exposure)
    } else {
        fitted <- predict(raw, newdata = new, type = "fitted.ind")
    }
    spline <- unname(raw$Design$parms$age)
    if (!is.numeric(spline)) spline <- numeric()
    case$result <- list(gof = unname(residuals(fit, type = "gof")), columns = I(colnames(raw$x)), used = I(used - 1L), x = unname(raw$x),
                        prediction_x = unname(nx), coefficients = I(unname(fit$coefficients)),
                        covariance = unname(vcov(fit, intercepts = "all")), probabilities = unname(fitted),
                        knots = I(as.numeric(spline)))
    case
}

output <- list(data = as.list(d), new_data = as.list(new), outcome_levels = outcomes,
               arm_levels = levels(arm), grade_levels = levels(grade), cases = lapply(cases, evaluate))
cat(jsonlite::toJSON(output, digits = 16, auto_unbox = TRUE, pretty = TRUE, na = "null"), "\n", sep = "")
