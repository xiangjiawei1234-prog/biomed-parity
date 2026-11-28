args <- commandArgs(trailingOnly = TRUE)
stopifnot(length(args) == 1L)
if (packageVersion("flexsurv") < "2.4.0") quit(status = 77L)
specs <- jsonlite::read_json(args[[1]], simplifyVector = FALSE)

ns_basis <- function(x, knots, derivative = 0L) {
    inner <- knots[-c(1, length(knots))]
    edges <- range(knots)
    cbind(as.numeric(derivative == 0L), unclass(splines2::naturalSpline(x, knots = inner,
        Boundary.knots = edges, intercept = FALSE, derivs = derivative)))
}

# Evaluate the RP truncated-power definition independently of flexsurv's
# native source. The change of basis is solved at the boundary/interior knots.
rp_nodes <- function(knots) {
    lo <- min(knots)
    hi <- max(knots)
    out <- cbind(1, knots)
    for (mid in knots[-c(1, length(knots))]) {
        term <- pmax(knots - mid, 0)^3 - (hi - mid) / (hi - lo) * pmax(knots - lo, 0)^3 -
            (mid - lo) / (hi - lo) * pmax(knots - hi, 0)^3
        out <- cbind(out, term)
    }
    out
}

convert <- function(knots, rp_gamma) {
    transform <- solve(rp_nodes(knots), ns_basis(knots, knots))
    list(gamma = as.numeric(solve(transform, rp_gamma)), transform = transform)
}

distributions <- function(time, gamma, knots, scale, timescale) {
    opt <- list(gamma = gamma, knots = knots, scale = scale, timescale = timescale, spline = "splines2ns")
    hazard <- do.call(flexsurv::hsurvspline, c(list(x = time), opt))
    accumulated <- do.call(flexsurv::Hsurvspline, c(list(x = time), opt))
    list(survival = do.call(flexsurv::psurvspline, c(list(q = time, lower.tail = FALSE), opt)),
         cumulative_hazard = accumulated, hazard = hazard,
         density = do.call(flexsurv::dsurvspline, c(list(x = time), opt)),
         cdf = do.call(flexsurv::psurvspline, c(list(q = time), opt)),
         log_survival = -accumulated, log_hazard = log(hazard),
         log_density = do.call(flexsurv::dsurvspline, c(list(x = time, log = TRUE), opt)))
}

case <- function(spec) {
    knots <- unlist(spec$knots)
    rp_gamma <- unlist(spec$rp_gamma)
    par <- convert(knots, rp_gamma)
    scale <- spec$scale
    timescale <- spec$timescale
    span <- diff(range(knots))
    points <- sort(c(min(knots) - .5 * span, min(knots) - .17 * span, knots,
                     head(knots, -1) + diff(knots) / 2, max(knots) + c(.13, .35) * span))
    values <- ns_basis(points, knots)
    derivatives <- ns_basis(points, knots, 1L)
    private <- getFromNamespace("basis_splines2ns_vector", "flexsurv")(knots, points)
    private_derivative <- getFromNamespace("dbasis_splines2ns_vector", "flexsurv")(knots, points)
    time <- sort(c(-1, 0, if (timescale == "log") exp(points) else points[points > 0]))
    probability <- unlist(spec$probability)
    lower_tail <- !identical(spec$lower_tail, FALSE)
    log_p <- isTRUE(spec$log_p)
    opt <- list(p = probability, knots = knots, scale = scale, timescale = timescale,
                lower.tail = lower_tail, log.p = log_p)
    list(id = spec$id, knots = knots, gamma = par$gamma, rp_gamma = rp_gamma, scale = scale,
         timescale = timescale, points = points, basis = values, derivative_basis = derivatives,
         nodes = knots, transform_to_rp = par$transform, time = time,
         expected = distributions(time, par$gamma, knots, scale, timescale),
         probability = probability, lower_tail = lower_tail, log_p = log_p,
         quantile = do.call(flexsurv::qsurvspline, c(opt, list(gamma = par$gamma, spline = "splines2ns"))),
         rp_quantile = do.call(flexsurv::qsurvspline, c(opt, list(gamma = rp_gamma, spline = "rp"))),
         private_basis_gap = max(abs(values - private), abs(derivatives - private_derivative)))
}

rows <- specs$rowwise
knots <- do.call(rbind, lapply(rows, function(e) unlist(e$knots)))
rp_gamma <- do.call(rbind, lapply(rows, function(e) unlist(e$rp_gamma)))
gamma <- t(vapply(seq_along(rows), function(i) convert(knots[i, ], rp_gamma[i, ])$gamma, numeric(ncol(knots))))
time <- vapply(rows, function(e) e$time, numeric(1))
probability <- vapply(rows, function(e) e$probability, numeric(1))
rowwise <- list(time = time, gamma = gamma, rp_gamma = rp_gamma, knots = knots, scale = "hazard",
                timescale = "log", probability = probability,
                expected = distributions(time, gamma, knots, "hazard", "log"),
                quantile = flexsurv::qsurvspline(probability, gamma, knots = knots, spline = "splines2ns"))
cat(jsonlite::toJSON(list(flexsurv_version = as.character(packageVersion("flexsurv")),
                         splines2_version = as.character(packageVersion("splines2")),
                         cases = lapply(specs$cases, case), rowwise = rowwise),
                     digits = NA, auto_unbox = TRUE, pretty = TRUE, na = "string"), "\n", sep = "")
