suppressPackageStartupMessages(library(survival))
set.seed(11)
n <- 100
d <- data.frame(x=rnorm(n),h=factor(sample(1:3,n,TRUE)),time=rexp(n),event=rbinom(n,1,.7))
d$u <- d$x*2
d$v <- 1
d$w <- as.numeric(d$h==2)
run <- function(form) {
    fit <- coxph(update(form,Surv(time,event)~.),d,x=TRUE)
    z <- cox.zph(fit)
    list(time=d$time,event=d$event,design=unname(fit$x),terms=fit$assign,beta=unname(coef(fit)),
         table=unname(z$table),names=rownames(z$table),y=unname(z$y),variance=unname(z$var))
}
cat(jsonlite::toJSON(lapply(list(~x+u+v+h,~w+h+x,~x+u,~v+x,~x+I(x+2)+h),run),
                     auto_unbox=TRUE,na="null",digits=17,pretty=TRUE))
