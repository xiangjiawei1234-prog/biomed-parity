suppressPackageStartupMessages(library(pan))
suppressPackageStartupMessages(library(jsonlite))

set.seed(13191)
size <- rep(8:11, 4)
cluster <- rep(seq_along(size), size)
visit <- sequence(size)
x <- rep(seq(-1.4, 1.4, length.out = 11), length.out = length(cluster))
z <- cos(visit * 0.8)
group_location <- matrix(rnorm(length(size) * 3), ncol = 3) %*%
  rbind(c(.8, .58, -.33), c(0, .55, .38), c(0, 0, .45))
group_slope <- .35 * group_location + matrix(rnorm(length(size) * 3, sd = .38), ncol = 3)
fixed <- cbind(1, x) %*% rbind(c(.65, -.45, 1.1), c(.7, -.36, .52))
residual <- matrix(rnorm(length(cluster) * 3), ncol = 3) %*%
  rbind(c(.67, .43, -.25), c(0, .54, .28), c(0, 0, .43))
y <- fixed + group_location[cluster, ] + z * group_slope[cluster, ] + residual
y[visit %% 4 == 2, 1] <- NA
y[visit %% 4 == 3, 2] <- NA
y[visit %% 4 == 0, 3] <- NA
y[visit == 1, 1:2] <- NA
y[visit == 5 | cluster %in% c(3, 14), ] <- NA

prior <- list(a = 5, Binv = matrix(c(2, .3, -.2, .3, 1.1, .4, -.2, .4, 1.5), 3),
              c = 8, Dinv = diag(c(2, 1, 1.6, 1.2, 1.3, 1)))
prior$Dinv[1, 3] <- prior$Dinv[3, 1] <- .4
prior$Dinv[2, 4] <- prior$Dinv[4, 2] <- -.25

partial <- rowSums(is.na(y)) < 3
within <- which(is.na(y[, 1]) & is.na(y[, 2]) & partial)
absent <- which(cluster %in% c(3, 14) & visit %in% c(3, 4))
systematic <- cluster %in% c(3, 14)
sporadic <- !systematic
observed_sibling <- which(is.na(y[, 1]) & !is.na(y[, 2]))

statistics <- function(completed) {
  error <- completed - fixed
  missing <- is.na(y)
  c(colMeans(replace(error[systematic, ], !missing[systematic, ], NA), na.rm = TRUE),
    colMeans(replace(error[sporadic, ], !missing[sporadic, ], NA), na.rm = TRUE),
    colMeans(error[systematic, ]^2),
    colMeans(replace(error[sporadic, ]^2, !missing[sporadic, ], NA), na.rm = TRUE),
    mean(error[within, 1] * error[within, 2]),
    mean(error[observed_sibling, 1] * error[observed_sibling, 2]),
    mean(error[absent[c(1, 3)], 1] * error[absent[c(2, 4)], 2]))
}

pred <- cbind(1, x, z)
reference <- function(sampler, prior) {
  result <- sampler(y, cluster, pred, 1:2, c(1, 3), prior, seed = 3599, iter = 2500)
  moments <- replicate(720, {
    result <<- sampler(y, cluster, pred, 1:2, c(1, 3), prior, seed = sample.int(10^8, 1),
                       iter = 60, start = result$last)
    c(statistics(result$y), c(result$last$beta), c(result$last$sigma), c(result$last$psi))
  })
  batches <- vapply(split(seq_len(ncol(moments)), rep(1:12, each = 60)),
                    function(columns) rowMeans(moments[, columns]), numeric(nrow(moments)))
  list(expected = rowMeans(moments), mcse = apply(batches, 1, sd) / sqrt(ncol(batches)))
}
blocked_prior <- list(a = prior$a, Binv = prior$Binv, c = c(3, 5, 4),
                      Dinv = array(c(2, .3, .3, 1, 1.6, -.2, -.2, 1.2, 1.3, .2, .2, 1), c(2, 2, 3)))
blocks <- reference(pan.bd, blocked_prior)
cat(toJSON(c(list(package_version = as.character(packageVersion('pan')),
                  y = y, cluster = cluster, x = x, z = z, fixed = fixed, prior = prior,
                  systematic = systematic, within = within - 1, sibling = observed_sibling - 1,
                  absent = absent - 1,
                  blocked = c(blocks, list(c = blocked_prior$c, Dinv = lapply(1:3, function(i) blocked_prior$Dinv[, , i])))),
             reference(pan, prior)),
           auto_unbox = TRUE, null = 'null', na = 'null', digits = 15, pretty = TRUE), '\n', sep = '')
