set.seed(2442L)
groups <- 25L
cluster <- rep(seq_len(groups), each = 18L)
n <- length(cluster)
index <- seq_len(n)
x <- sin(index * .41)
random <- matrix(rnorm(groups * 2L), groups) %*% chol(matrix(c(.68, .2, .2, .55), 2L))
noise <- matrix(rnorm(n * 2L), n) %*% chol(matrix(c(1, .5, .5, 1), 2L))
latent <- cbind(.22 + .72 * x, -.14 - .35 * x) + random[cluster, ] + noise
category_names <- c("class_A", "class_B", "reference")
category <- factor(max.col(cbind(latent, 0)), levels = 1:3, labels = category_names)
systematic <- cluster >= groups - 1L
sporadic <- index %% 13L == 3L & !systematic
missing <- systematic | sporadic
category[missing] <- NA

draws <- 120L
set.seed(6163L)
invisible(capture.output(completed <- jomo::jomo(
    Y = data.frame(category), X = data.frame(intercept = 1, x), Z = data.frame(intercept = rep(1, n)),
    clus = data.frame(cluster), nburn = 2000L, nbetween = 40L, nimp = draws, output = 0L
)))
imputations <- split(completed$category[completed$Imputation > 0], completed$Imputation[completed$Imputation > 0])
valid <- vapply(imputations, function(y) all(!is.na(y)) && all(y[!missing] == category[!missing]), logical(1))
stopifnot(length(imputations) == draws, all(valid))
projected <- function(mask) {
    frequencies <- vapply(imputations, function(y) tabulate(y[mask], nbins = length(category_names)) / sum(mask), numeric(3L))
    I(rowMeans(frequencies))
}
out <- list(R = as.character(getRversion()), jomo = as.character(packageVersion("jomo")),
    draws = draws, categories = I(category_names), cluster = I(cluster), predictor = I(x), outcome = I(as.character(category)),
    sporadic = list(rows = I(which(sporadic) - 1L), probabilities = projected(sporadic)),
    systematic = list(rows = I(which(systematic) - 1L), probabilities = projected(systematic)))
cat(jsonlite::toJSON(out, auto_unbox = TRUE, digits = 17, na = "null", pretty = TRUE), "\n", sep = "")
