# Validate the selected mode independently of the choice of outer search.
suppressPackageStartupMessages(library(survival))
theta <- as.numeric(commandArgs(trailingOnly=TRUE)[1])
set.seed(19)
n <- 120
g <- rep(1:15,8)
x <- rnorm(n)
t <- rexp(n,exp(.6*x+rnorm(15)[g]))
e <- rbinom(n,1,.75)
m <- coxph(Surv(t,e)~x+frailty(g,distribution="t",theta=theta,sparse=TRUE,tdf=5),
           control=coxph.control(eps=1e-14,toler.chol=1e-16,iter.max=300))
cat(jsonlite::toJSON(list(beta=unname(coef(m)),random=m$frail,df=unname(m$df),
                          loglik=m$loglik[2]),auto_unbox=TRUE,digits=17))
