suppressPackageStartupMessages(library(survival))
set.seed(11)
n <- 100
d <- data.frame(x=rnorm(n),z=rnorm(n),w=rnorm(n),time=rexp(n),event=rbinom(n,1,.7))
run <- function(form,single=FALSE,transform="km") {
    fit <- coxph(update(form,Surv(time,event)~.),d,x=TRUE,control=coxph.control(eps=1e-11))
    z <- cox.zph(fit,transform=transform,singledf=single)
    list(time=d$time,event=d$event,design=unname(fit$x),terms=fit$assign,beta=unname(coef(fit)),
         penalty=unname(fit$coxlist2$second),df=unname(fit$df),single=single,transform=transform,
         table=unname(z$table),names=rownames(z$table),y=unname(z$y),variance=unname(z$var))
}
cases <- list(run(~x+ridge(z,w,theta=2)),run(~ridge(x,z,w,scale=FALSE,theta=1)),
              run(~x+ridge(w,theta=.7)+z,transform="rank"),
              run(~x+ridge(z,w,theta=2),single=TRUE),
              run(~x+pspline(z,df=3),transform="identity"))
cat(jsonlite::toJSON(cases,auto_unbox=TRUE,na="null",digits=17,pretty=TRUE))
