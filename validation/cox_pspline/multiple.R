suppressPackageStartupMessages(library(survival))
run <- function(seed,fixed=FALSE,delayed=FALSE) {
    set.seed(seed)
    n <- 180
    d <- data.frame(x=rnorm(n),z=rnorm(n),w=rnorm(n),t=rexp(n),e=rbinom(n,1,.7),
                    start=runif(n),site=sample(1:3,n,TRUE),weight=runif(n,.5,2),off=rnorm(n,0,.1))
    if (!delayed) {d$start <- 0;d$weight <- 1;d$off <- 0;d$site <- 1}
    d$t <- d$t+d$start
    resp <- if(delayed) Surv(d$start,d$t,d$e) else Surv(d$t,d$e)
    form <- if (fixed) resp ~ w+pspline(x,theta=.6,nterm=8)+pspline(z,df=4)
            else resp ~ w+pspline(x,df=3)+pspline(z,df=4)
    if (delayed) form <- update(form,.~.+strata(site)+offset(off))
    fit <- coxph(form,d,weights=weight,robust=FALSE,x=TRUE,control=coxph.control(eps=1e-11,outer.max=20))
    grid <- data.frame(x=c(-4,-1,1,2),z=c(2,-2,1,4),w=c(1,2,0,-1),site=1,off=if(delayed) c(.5,-.1,.2,0) else 0)
    pred <- predict(fit,newdata=grid,type="lp",se.fit=TRUE,reference="zero")
    list(newoff=grid$off,x=d$x,z=d$z,w=d$w,time=d$t,event=d$e,entry=if(delayed)d$start else NULL,
         weights=d$weight,offset=d$off,strata=d$site,fixed=fixed,beta=unname(coef(fit)),
         df=unname(fit$df),loglik=unname(fit$loglik[2]),pred=unname(pred$fit),se=unname(pred$se.fit),
         first=if(!fixed)unname(fit$history[[1]]$history) else NULL,second=unname(fit$history[[2]]$history))
}
cat(jsonlite::toJSON(list(run(17),run(22,TRUE),run(42,FALSE,TRUE),run(9,TRUE,TRUE)),
                     digits=17,null="null",auto_unbox=TRUE,pretty=TRUE))
