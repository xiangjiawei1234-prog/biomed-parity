suppressPackageStartupMessages(library(survival))
run <- function(seed,corrected,signal=.8) {
    set.seed(seed)
    n <- 220
    z <- runif(n,-2,2)
    x <- rnorm(n)
    time <- rexp(n,exp(.3*x+signal*cos(2*z)))
    event <- rbinom(n,1,.7)
    fit <- coxph(Surv(time,event) ~ x+pspline(z,df=0,caic=corrected),x=TRUE,
                 control=coxph.control(eps=1e-11,outer.max=20))
    list(x=x,z=z,time=time,event=event,corrected=corrected,beta=unname(coef(fit)),
         df=unname(fit$df),history=unname(fit$history[[1]]$history),loglik=unname(fit$loglik[2]))
}
cat(jsonlite::toJSON(list(run(18,FALSE),run(18,TRUE),run(42,FALSE),run(42,TRUE),
                         run(11,FALSE,.05),run(30,TRUE,.05)),
                     auto_unbox=TRUE,digits=17,pretty=TRUE))
