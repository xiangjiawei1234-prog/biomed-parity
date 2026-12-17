suppressPackageStartupMessages(library(survival))
run <- function(seed,family,sparse,signal=TRUE) {
    set.seed(seed)
    n <- 120
    g <- rep(1:15,8)
    x <- rnorm(n)
    t <- rexp(n,exp(.6*x+if(signal)rnorm(15)[g] else 0))
    e <- rbinom(n,1,.75)
    m <- coxph(Surv(t,e)~x+frailty(g,distribution=family,sparse=sparse,eps=1e-5),
               x=TRUE,control=coxph.control(eps=if(signal)1e-15 else 1e-9,toler.chol=1e-17,iter.max=100,outer.max=20))
    list(x=x,time=t,event=e,group=g,family=family,sparse=sparse,
         beta=unname(coef(m)[1]),random=if(sparse)m$frail else unname(coef(m)[-1]),
         df=unname(m$df),history=unname(m$history[[1]]$history))
}
cases <- list(run(19,"gamma",TRUE),run(19,"gaussian",TRUE),run(48,"gamma",FALSE),
              run(48,"gaussian",FALSE),run(40,"gamma",TRUE),run(40,"gaussian",TRUE),
              run(2,"gamma",TRUE,FALSE))
cat(jsonlite::toJSON(cases,digits=17,auto_unbox=TRUE,pretty=TRUE))
