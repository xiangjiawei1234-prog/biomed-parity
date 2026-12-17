suppressPackageStartupMessages(library(survival))
run <- function(family,sparse,target=NULL,corrected=FALSE) {
    set.seed(19)
    n <- 120
    g <- rep(1:15,8)
    x <- rnorm(n)
    t <- rexp(n,exp(.6*x+rnorm(15)[g]))
    e <- rbinom(n,1,.75)
    form <- if(is.null(target)) Surv(t,e)~x+frailty(g,distribution=family,sparse=sparse,method="aic",caic=corrected,eps=1e-5)
            else Surv(t,e)~x+frailty(g,distribution=family,sparse=sparse,df=target,eps=.1)
    if(family=="t") form <- if(is.null(target)) Surv(t,e)~x+frailty(g,distribution="t",sparse=sparse,method="aic",tdf=12,caic=corrected,eps=1e-5)
            else Surv(t,e)~x+frailty(g,distribution="t",sparse=sparse,df=target,tdf=12,eps=.1)
    fit <- coxph(form,x=TRUE,control=coxph.control(eps=1e-15,toler.chol=1e-17,iter.max=150,outer.max=20))
    list(tdf=if(family=="t")12 else 5,x=x,time=t,event=e,group=g,family=family,sparse=sparse,target=target,corrected=corrected,
         beta=unname(coef(fit)[1]),random=if(sparse)fit$frail else unname(coef(fit)[-1]),
         df=unname(fit$df),history=unname(fit$history[[1]]$history))
}
cases <- list(run("gamma",TRUE,6),run("gaussian",TRUE,9),run("gamma",FALSE,5),
              run("gaussian",FALSE,8),run("gamma",TRUE),run("gaussian",TRUE,NULL,TRUE),
              run("gaussian",FALSE),run("gamma",FALSE,NULL,TRUE),
              run("t",TRUE,8),run("t",FALSE),run("t",TRUE,NULL,TRUE))
cat(jsonlite::toJSON(cases,digits=17,auto_unbox=TRUE,null="null",pretty=TRUE))
