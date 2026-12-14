# One continuous time multiplier for 24 covariates, then four or 24 per covariate.
set.seed(29105)
n <- 360
time <- rexp(n)
status <- sample(0:2,n,replace=TRUE)
group <- sample(1:6,n,replace=TRUE)
x <- matrix(rnorm(26*n),nrow=n)
model <- function(repeats) {
    distinct <- repeats==0
    if (distinct) repeats <- 1
    t <- if (repeats == 1) time else ceiling(time*100)/100
    z <- x[,2+rep(seq_len(24/repeats),each=repeats)]
    basis <- function(t) cos(outer(t,rep(seq_len(repeats),24/repeats)))
    if (distinct) basis <- function(t) cos(outer(t,1:24))
    fixed <- if(repeats == 1) x[,1:2] else NULL
    if (is.null(fixed)) {
        fit <- cmprsk::crr(t,status,cov2=z,tf=basis,cengroup=group)
        predicted <- predict(fit,cov1=matrix(numeric(),3,0),cov2=z[1:3,])
    } else {
        fit <- cmprsk::crr(t,status,fixed,z,basis,cengroup=group)
        predicted <- predict(fit,fixed[1:3,],z[1:3,])
    }
    stopifnot(fit$converged)
    list(repeats=repeats,distinct=distinct,time=t,coefficients=unname(fit$coef),information=unname(fit$inf),
         covariance=unname(fit$var),residuals=unname(fit$res),jumps=fit$bfitj,loglik=fit$loglik,
         predicted=unname(t(predicted[,-1])))
}
cat(jsonlite::toJSON(list(x=x,status=status,group=group,cases=lapply(c(1,4,24,0),model)),
                     auto_unbox=TRUE,digits=17))
