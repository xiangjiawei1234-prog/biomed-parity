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
run_case <- function(category, cluster, x, sporadic, systematic, seed, draws, slope, prior = NULL) {
    missing <- sporadic | systematic
    category[missing] <- NA
    category_names <- levels(category)
    fixed <- data.frame(intercept = 1, x = x)
    random <- if (slope) fixed else fixed["intercept"]
    set.seed(seed)
    invisible(capture.output(completed <- jomo::jomo(
        Y = data.frame(category), X = fixed, Z = random, clus = data.frame(cluster), l2cov.prior = prior,
        nburn = 2000L, nbetween = 40L, nimp = draws, output = 0L
    )))
    imputations <- split(completed$category[completed$Imputation > 0], completed$Imputation[completed$Imputation > 0])
    valid <- vapply(imputations, function(y) all(!is.na(y)) && all(y[!missing] == category[!missing]), logical(1))
    stopifnot(length(imputations) == draws, all(valid))
    batch <- rep(seq_len(10L), each = draws / 10L)
    summarize <- function(samples) {
        means <- matrix(vapply(split(seq_len(draws), batch), function(j) rowMeans(samples[, j, drop = FALSE]),
                              numeric(nrow(samples))), nrow = nrow(samples))
        I(sqrt(rowSums((means - rowMeans(means))^2) / 90))
    }
    projected <- function(mask) {
        frequencies <- vapply(imputations, function(y) tabulate(y[mask], nbins = length(category_names)) / sum(mask),
                              numeric(length(category_names)))
        list(rows = I(which(mask) - 1L), probabilities = I(rowMeans(frequencies)), mcse = summarize(frequencies))
    }
    pairs <- do.call(cbind, lapply(split(which(systematic), cluster[systematic]), combn, m = 2L))
    agreement <- matrix(vapply(imputations, function(y) mean(y[pairs[1L, ]] == y[pairs[2L, ]]), numeric(1)), nrow = 1L)
    list(draws = draws, seed = seed, categories = I(category_names), cluster = I(cluster), predictor = I(x),
         outcome = I(as.character(category)), slope = slope, prior = prior,
         sporadic = projected(sporadic), systematic = projected(systematic),
         cluster_agreement = mean(agreement), agreement_mcse = as.numeric(summarize(agreement)[1L]))
}

out <- c(list(R = as.character(getRversion()), jomo = as.character(packageVersion("jomo"))),
         run_case(category, cluster, x, sporadic, systematic, 6163L, 120L, FALSE))

set.seed(5128L)
groups <- 26L
cluster <- rep(seq_len(groups), each = 15L)
n <- length(cluster)
index <- seq_len(n)
x <- cos(index * .33)
effects <- matrix(rnorm(groups * 6L), groups) %*% diag(c(.65, .42, .55, .38, .6, .45))
noise <- matrix(rnorm(n * 3L), n) %*% chol((diag(3L) + 1) / 2)
latent <- cbind(.2 + .55 * x, -.2 + .17 * x, .08 - .44 * x) + effects[cluster, c(1L, 3L, 5L)] +
    x * effects[cluster, c(2L, 4L, 6L)] + noise
category <- factor(max.col(cbind(latent, 0)), levels = 1:4, labels = c("A", "B", "C", "control"))
systematic <- cluster >= groups - 2L
sporadic <- index %% 11L == 0L & !systematic
prior <- diag(c(1, .6, 1, .6, 1, .6))
prior[1L, 4L] <- prior[4L, 1L] <- .25
out$random_slope <- run_case(category, cluster, x, sporadic, systematic, 2451L, 200L, TRUE, prior)
cat(jsonlite::toJSON(out, auto_unbox = TRUE, digits = 17, na = "null", null = "null", pretty = TRUE), "\n", sep = "")
