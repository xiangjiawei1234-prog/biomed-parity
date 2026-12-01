args <- commandArgs(trailingOnly = TRUE)
if (length(args) != 1L) stop("Usage: Rscript oracle.R cases.json")
cases <- jsonlite::read_json(args[[1L]], simplifyVector = FALSE)

to_number <- function(x) vapply(x, function(y) if (is.null(y)) Inf else y, numeric(1))

# Enumerate all possible allocations of each support mass to one of three
# regions: through entry, after entry through the query, and past both.
evaluate <- function(case) {
    intervals <- t(vapply(case$intervals, to_number, numeric(2)))
    closed <- t(vapply(case$closed, unlist, logical(2)))
    mass <- to_number(case$mass)
    all_bounds <- function(entry, time) {
        regions <- lapply(seq_len(nrow(intervals)), function(i) {
            lo <- intervals[i, 1L]
            hi <- intervals[i, 2L]
            edges <- sort(unique(c(lo, hi, entry, time)))
            finite <- edges[is.finite(edges)]
            mid <- (head(finite, -1L) + tail(finite, -1L)) / 2
            grid <- c(finite, mid, max(finite) + 1)
            allowed <- (grid > lo | (grid == lo & closed[i, 1L])) &
                       (grid < hi | (grid == hi & closed[i, 2L]))
            points <- grid[allowed]
            unique(ifelse(points <= entry, 1L, ifelse(points <= time, 2L, 3L)))
        })
        placements <- as.matrix(expand.grid(regions))
        risk <- drop((placements > 1L) %*% mass)
        survivors <- drop((placements == 3L) %*% mass)
        if (!any(risk > 0)) return(c(NA_real_, NA_real_))
        range(survivors[risk > 0] / risk[risk > 0])
    }
    unname(t(mapply(all_bounds, to_number(case$entry), to_number(case$times))))
}

results <- lapply(cases, evaluate)
names(results) <- vapply(cases, function(case) case$id, character(1))
cat(jsonlite::toJSON(list(r_version = as.character(getRversion()), results = results),
    auto_unbox = TRUE, digits = NA, pretty = TRUE, na = "null"), "\n", sep = "")
