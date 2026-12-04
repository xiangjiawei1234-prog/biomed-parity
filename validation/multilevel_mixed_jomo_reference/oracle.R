set.seed(8027L)
groups <- 25L
size <- rep(11:15, length.out = groups)
cluster <- rep(seq_len(groups), size)
visit <- sequence(size)
n <- length(cluster)
x <- sin(seq_len(n) * .27)
fixed <- cbind(.6 + .5 * x, -.4 - .3 * x, .15 + .45 * x, .24 + .35 * x, -.12 - .37 * x)
effects <- matrix(rnorm(groups * 5L), groups) %*% rbind(
    c(.63, .35, .31, .29, -.19), c(0, .55, -.19, .21, .23), c(0, 0, .5, .18, -.15),
    c(0, 0, 0, .55, .23), c(0, 0, 0, 0, .46))
residual <- matrix(c(1.05, .36, .31, .34, -.2,
                     .36, .82, -.19, .24, .15,
                     .31, -.19, 1, .15, -.23,
                     .34, .24, .15, 1, .5,
                     -.2, .15, -.23, .5, 1), 5L, 5L)
latent <- fixed + effects[cluster, ] + matrix(rnorm(n * 5L), n) %*% chol(residual)
outcomes <- data.frame(
    marker_a = latent[, 1L], marker_b = latent[, 2L],
    binary = factor(ifelse(latent[, 3L] > 0, "event", "reference"), levels = c("event", "reference")),
    nominal = factor(max.col(cbind(latent[, 4:5], 0), ties.method = "first"), levels = 1:3,
                     labels = c("early", "late", "reference"))
)
systematic <- cluster %in% c(4L, 22L, 25L)
outcomes[visit %% 5L == 2L, 1L] <- NA
outcomes[visit %% 5L == 3L, 2L] <- NA
outcomes[visit %% 5L == 4L | visit == 2L, 3L] <- NA
outcomes[visit %% 5L == 0L | visit == 3L, 4L] <- NA
outcomes[systematic | visit == 6L, ] <- NA

draws <- 480L
set.seed(2691L)
invisible(capture.output(completed <- jomo::jomo(
    Y = outcomes, X = data.frame(intercept = 1, x = x), Z = data.frame(intercept = rep(1, n)),
    clus = data.frame(cluster), nburn = 3500L, nbetween = 65L, nimp = draws, output = 0L
)))
parts <- split(completed[completed$Imputation > 0L, names(outcomes)], completed$Imputation[completed$Imputation > 0L])
missing <- is.na(outcomes)
stopifnot(length(parts) == draws, all(vapply(parts, function(part) all(!is.na(part)), logical(1))))
for (column in names(outcomes)) {
    observed <- !is.na(outcomes[[column]])
    stopifnot(all(vapply(parts, function(part) {
        all(part[[column]][observed] == outcomes[[column]][observed])
    }, logical(1))))
}
both <- which(missing[, 1L] & missing[, 3L] & !systematic)
known_nominal <- which(missing[, 2L] & !missing[, 4L])
partners <- matrix(which(systematic & visit %in% c(3L, 4L)), nrow = 2L)
statistics <- function(part) {
    residual <- as.matrix(part[, 1:2]) - fixed[, 1:2]
    event <- part$binary == "event"
    early <- part$nominal == "early"
    late <- part$nominal == "late"
    signal <- cbind(residual, event, early, late)
    targets <- cbind(missing, missing[, 4L])
    c(colMeans(signal[systematic, ]),
      colMeans(replace(signal[!systematic, ], !targets[!systematic, ], NA), na.rm = TRUE),
      colMeans(residual[systematic, ]^2),
      mean(residual[both, 1L] * event[both]),
      mean(residual[known_nominal, 2L] * early[known_nominal]),
      mean(event[partners[1L, ]] * late[partners[2L, ]]),
      mean(residual[partners[1L, ], 1L] * residual[partners[2L, ], 2L]))
}
moments <- vapply(parts, statistics, numeric(16L))
batches <- vapply(split(seq_len(draws), rep(1:12, each = draws / 12L)),
                  function(indices) rowMeans(moments[, indices]), numeric(nrow(moments)))
cat(jsonlite::toJSON(list(R = as.character(getRversion()), jomo = as.character(packageVersion("jomo")),
                         draws = draws, cluster = cluster, predictor = x, fixed = fixed[, 1:2],
                         outcomes = as.list(outcomes), categories = lapply(outcomes[, 3:4], levels),
                         systematic = systematic, both = both - 1L, known_nominal = known_nominal - 1L,
                         partners = t(partners - 1L), expected = rowMeans(moments),
                         mcse = apply(batches, 1L, sd) / sqrt(ncol(batches))),
                    auto_unbox = TRUE, digits = 17, na = "null", null = "null", pretty = TRUE), "\n", sep = "")
