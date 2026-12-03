args <- commandArgs(trailingOnly = TRUE)
if (length(args) != 1L) stop("Usage: Rscript oracle.R cases.json")
cases <- jsonlite::read_json(args[[1]], simplifyVector = FALSE)

custom_distance <- function(x) {
    as.matrix(dist(sweep(x, 2L, c(1, 2, .4), "*"), method = "minkowski", p = 3))
}

evaluate <- function(case) {
    groups <- rep(seq_len(10L), each = 6L)
    position <- rep(c(1L, 2L, 3L, 1L, 4L, 5L), 10L)
    coordinates <- rbind(c(0, .1, .3), c(.45, -.2, .4), c(1.1, .55, .9),
        c(1.75, .25, .1), c(2.9, -.25, .55))[position, , drop = FALSE]
    colnames(coordinates) <- c("x", "z", "w")
    site <- c("delta", "sierra", "beta", "zeta", "echo")[position]
    distance <- case$distance
    terms <- ~ x + z + w | groups
    input_matrix <- NULL
    scale <- 1.1
    if (distance == "matrix") {
        locations <- c(echo = 3.2, unused = 0.6, delta = 0, zeta = 1.7, beta = 1.1, sierra = .45)
        input_matrix <- abs(outer(locations, locations, "-"))
        D <- input_matrix[site, site]
        distance <- list(input_matrix)
        terms <- ~ site | groups
        scale <- 1.4
    } else if (distance == "gcd") {
        coordinates <- rbind(c(179.4, 47), c(-179.95, 47.1), c(-179.3, 47.2),
            c(179.1, 46.6), c(-177.7, 47.6))[position, , drop = FALSE]
        colnames(coordinates) <- c("x", "z")
        D <- sp::spDists(coordinates, longlat = TRUE)
        terms <- ~ x + z | groups
        scale <- 95
    } else if (distance == "callback") {
        D <- custom_distance(coordinates)
        distance <- list(custom_distance)
    } else {
        D <- as.matrix(dist(coordinates, method = distance))
    }
    x <- coordinates[, "x"]
    z <- coordinates[, "z"]
    w <- if (ncol(coordinates) == 3L) coordinates[, "w"] else NULL
    index <- seq_along(groups)
    within <- outer(groups, groups, "==")
    v <- .07 + ((index * 7L) %% 19L) / 400
    V <- .12 * outer(sqrt(v), sqrt(v)) * within
    diag(V) <- v
    rr <- D / scale
    K <- switch(case$structure, SPEXP = exp(-rr), SPGAU = exp(-rr^2), SPRAT = 1 / (1 + rr^2))
    moderator <- cbind((groups %% 4L) / 3, position / 5)
    region <- (groups + position - 1L) %% 5L
    marginal <- V + .7 * K * within
    if (isTRUE(case$extra)) {
        marginal <- marginal + .85 * outer(region, region, "==")
        terms <- list(terms, ~ 1 | region)
    }
    set.seed(case$seed)
    y <- .2 + .35 * moderator[, 1] - .46 * moderator[, 2] +
        as.vector(t(chol(marginal)) %*% rnorm(length(groups)))
    fit <- metafor::rma.mv(y, V, mods = moderator, random = terms, struct = case$structure,
        dist = distance, method = case$method, test = "t", dfs = "contain", level = 90,
        tau2 = if (is.null(case$tau2)) NA_real_ else case$tau2,
        rho = if (is.null(case$rho)) NA_real_ else case$rho,
        control = list(optimizer = "BFGS", reltol = 1e-13, tau2.init = .7, rho.init = scale))
    intervals <- NULL
    if (isTRUE(case$profile)) {
        profile_ci <- function(parameter) {
            if (!is.null(case[[parameter]])) return(NULL)
            options <- list(object = fit, level = 90, control = list(
                tol = 1e-9, vc.max = if (parameter == "rho") scale * 10000 else 100))
            ci <- do.call(confint, c(options, setNames(list(1L), parameter)))
            list(bounds = I(unname(ci$random[1L, 2:3])), lower_sign = ci$lb.sign, upper_sign = ci$ub.sign)
        }
        intervals <- list(tau2 = profile_ci("tau2"), rho = profile_ci("rho"),
            sigma2 = if (isTRUE(case$extra)) profile_ci("sigma2") else NULL)
    }
    influence <- NULL
    if (isTRUE(case$influence)) {
        control <- list(optimizer = "BFGS", reltol = 1e-13, rho.init = fit$rho, tau2.init = fit$tau2)
        if (isTRUE(case$extra)) control$sigma2.init <- fit$sigma2
        deleted <- lapply(unique(groups), function(group) {
            refit <- metafor::rma.mv(y, V, mods = moderator, random = terms, struct = case$structure,
                dist = distance, method = case$method, subset = groups != group,
                tau2 = if (is.null(case$tau2)) NA_real_ else case$tau2, control = control)
            c(unname(coef(refit)), refit$tau2, refit$rho, if (isTRUE(case$extra)) refit$sigma2)
        })
        residuals <- rstudent(fit, cluster = groups)
        influence <- list(
            deleted = do.call(rbind, deleted),
            cook = I(unname(cooks.distance(fit, cluster = groups))),
            dfbetas = unname(as.matrix(dfbetas(fit, cluster = groups))),
            studentized = I(residuals$obs$z),
            standard_errors = I(residuals$obs$se),
            cluster_chi_squared = I(residuals$cluster$X2))
    }
    block <- seq_len(7L)
    list(effects = I(y), tau2 = fit$tau2, rho = fit$rho, coefficients = I(unname(coef(fit))),
         covariance = unname(vcov(fit)), confint = cbind(fit$ci.lb, fit$ci.ub), dfs = I(unname(fit$ddf)),
         within_distances = unname(D[block, block]), random_covariance = unname(fit$G[block, block]),
         likelihood = as.numeric(logLik(fit)), intervals = intervals, influence = influence,
         sigma2 = if (isTRUE(case$extra)) fit$sigma2 else NULL,
         distance_matrix = if (!is.null(input_matrix)) unname(input_matrix) else NULL,
         distance_levels = if (!is.null(input_matrix)) I(colnames(input_matrix)) else NULL)
}

results <- lapply(cases, function(case) tryCatch(evaluate(case), error = function(err) {
    stop(case$id, ": ", conditionMessage(err))
}))
names(results) <- vapply(cases, function(case) case$id, character(1))
cat(jsonlite::toJSON(list(r_version = as.character(getRversion()),
    package_version = as.character(packageVersion("metafor")), sp_version = as.character(packageVersion("sp")),
    results = results), auto_unbox = TRUE, digits = NA, pretty = TRUE, na = "null"), "\n", sep = "")
