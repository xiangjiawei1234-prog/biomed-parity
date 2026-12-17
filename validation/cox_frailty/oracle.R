suppressPackageStartupMessages(library(survival))
run <- function(distribution,sparse,theta,delayed=FALSE,ties="efron") {
    set.seed(if(delayed) 218 else 110)
    n <- 120
    d <- data.frame(x=rnorm(n),z=rnorm(n),g=rep(1:10,12),start=runif(n),site=sample(1:2,n,TRUE),
                    t=sample(1:22,n,TRUE),e=rbinom(n,1,.65))
    if (!delayed) {d$start <- 0;d$site <- 1}
    else d$start <- floor(d$start*4)
    d$t <- d$t+d$start
    resp <- if(delayed) Surv(d$start,d$t,d$e) else Surv(d$t,d$e)
    form <- resp ~ x+z+frailty(g,distribution=distribution,theta=theta,sparse=sparse)
    if(delayed) form <- update(form,.~.+strata(site))
    fit <- coxph(form,d,x=TRUE,y=TRUE,ties=ties,control=coxph.control(eps=1e-13,toler.chol=1e-15,iter.max=100))
    beta <- unname(coef(fit))
    check <- if(sparse) cox.zph(fit) else NULL
    list(time=d$t,event=d$e,entry=if(delayed)d$start else NULL,site=d$site,group=d$g,
         x=unname(as.matrix(d[c("x","z")])),family=distribution,sparse=sparse,theta=theta,ties=ties,
         beta=beta[1:2],random=if(sparse)fit$frail else beta[-(1:2)],
         covariance=unname(fit$var[1:2,1:2]),sampling=unname(fit$var2[1:2,1:2]),
         fvar=if(sparse)fit$fvar else diag(fit$var)[-(1:2)],df=unname(fit$df),loglik=fit$loglik,
         penalty=fit$penalty[2],corrected=fit$history[[1]]$c.loglik,
         table=if(sparse)unname(check$table) else NULL)
}
cases <- list(run("gamma",FALSE,.3),run("gamma",TRUE,.3),run("gaussian",FALSE,.6),
              run("gaussian",TRUE,.6),run("gamma",TRUE,.45,TRUE,"breslow"),
              run("gaussian",FALSE,.25,TRUE),run("gamma",FALSE,.45,TRUE,"breslow"),
              run("gamma",TRUE,0),run("gaussian",FALSE,0))
cat(jsonlite::toJSON(cases,digits=17,auto_unbox=TRUE,na="null",null="null",pretty=TRUE))
