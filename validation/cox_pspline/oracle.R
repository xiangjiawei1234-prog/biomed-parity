suppressPackageStartupMessages(library(survival))
run <- function(seed, df, nterm, degree, theta=NULL, boundary=NULL, alone=FALSE, ties="efron") {
    set.seed(seed)
    n <- 155
    d <- data.frame(x=rnorm(n),z=rnorm(n),time=sample(1:48,n,TRUE),event=rbinom(n,1,.7))
    if (is.null(boundary)) boundary <- range(d$z)
    spline <- if (is.null(theta))
        pspline(d$z,df=df,nterm=nterm,degree=degree,Boundary.knots=boundary)
    else pspline(d$z,theta=theta,nterm=nterm,degree=degree,Boundary.knots=boundary)
    form <- if(is.null(theta))
        Surv(time,event) ~ pspline(z,df=df,nterm=nterm,degree=degree,Boundary.knots=boundary)
    else Surv(time,event) ~ pspline(z,theta=theta,nterm=nterm,degree=degree,Boundary.knots=boundary)
    if (!alone) form <- update(form, . ~ x + .)
    fit <- coxph(form,data=d,x=TRUE,ties=ties,control=coxph.control(eps=1e-11))
    test <- cox.zph(fit)
    grid <- data.frame(z=seq(-3,3,length.out=11),x=seq(0,1,length.out=11))
    pred <- predict(fit,newdata=grid,type="lp",se.fit=TRUE,reference="zero")
    list(grid=grid$z,newx=if(!alone) grid$x else NULL,pred=unname(pred$fit),se=unname(pred$se.fit),
         x=if(!alone) d$x else NULL,z=d$z,time=d$time,event=d$event,target=df,nterm=nterm,
         degree=degree,theta=theta,boundary=boundary,ties=ties,basis=matrix(as.numeric(spline),nrow=n),
         penalty=unname(fit$coxlist2$second),beta=unname(coef(fit)),df=unname(fit$df),
         history=if(is.null(theta)) unname(fit$history[[1]]$history) else NULL,table=unname(test$table))
}
cases <- list(run(11,3,8,3),run(25,4,10,3,alone=TRUE),run(18,3,7,2,boundary=c(-1,1)),
              run(36,4,10,3,.6),run(44,5,12,3,ties="breslow"))
cat(jsonlite::toJSON(cases,auto_unbox=TRUE,digits=17,null="null",na="null",pretty=TRUE))
