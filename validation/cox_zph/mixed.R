suppressPackageStartupMessages(library(coxme))
run <- function(seed,ties,theta) {
    set.seed(seed)
    n <- 120
    d <- data.frame(x=rnorm(n),z=rnorm(n),g=rep(1:15,each=8),e=rbinom(n,1,.6),t=sample(1:27,n,TRUE))
    m <- coxme(Surv(t,e)~x+z+(1|g),d,x=FALSE,y=TRUE,vfixed=theta,ties=ties)
    original <- cox.zph(m)
    # coxme stores the fit setting in ties. Preserve both paths explicitly.
    checked <- m
    checked$method <- m$ties
    z <- cox.zph(checked)
    list(original=list(table=unname(original$table),residuals=unname(original$y),
                       variance=unname(original$var)),design=unname(as.matrix(d[c("x","z")])),group=d$g,time=d$t,event=d$e,theta=theta,
         beta=unname(fixef(m)),lp=unname(m$linear.predictor),ties=ties,table=unname(z$table),
         residuals=unname(z$y),variance=unname(z$var))
}
cat(jsonlite::toJSON(list(run(10,"efron",.3),run(42,"breslow",.7)),auto_unbox=TRUE,digits=17,pretty=TRUE))
