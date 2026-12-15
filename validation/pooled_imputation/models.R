suppressPackageStartupMessages(library(survival))
suppressPackageStartupMessages(library(mice))
set.seed(12015)
n <- 100
z <- rnorm(n)
x <- .4*z + rnorm(n)
y <- 1 + x - z + rnorm(n)
status <- rbinom(n,1,plogis(.1+.6*x-.3*z))
time <- rexp(n,exp(.4*x-.2*z))
completed <- replicate(6, {
    xi <- x
    xi[seq(1,n,4)] <- .4*z[seq(1,n,4)] + rnorm(n/4)
    data.frame(y,status,time,x=xi,z)
},simplify=FALSE)
summarize <- function(fit) {
    models <- lapply(completed,fit)
    result <- mice::pool(models)
    list(pooled=result$pooled,summary=summary(result,conf.int=TRUE),
         estimates=lapply(models,function(m) unname(coef(m))),
         covariances=lapply(models,function(m) unname(vcov(m))))
}
result <- list(version=as.character(packageVersion("mice")),y=y,status=status,time=time,z=z,
               x=lapply(completed,function(d)d$x),
               linear=summarize(function(d)lm(y~x+z,d)),
               logistic=summarize(function(d) {
                   # One final IRLS step aligns the weights used by vcov with the fitted probabilities.
                   fit <- glm(status~x+z,data=d,family=binomial(),control=glm.control(epsilon=1e-13))
                   glm(status~x+z,data=d,family=binomial(),start=coef(fit))
               }),
               cox=summarize(function(d)coxph(Surv(time,status)~x+z,d)))
cat(jsonlite::toJSON(result,auto_unbox=TRUE,digits=17,pretty=TRUE))
