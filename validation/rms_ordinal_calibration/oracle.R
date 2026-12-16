suppressPackageStartupMessages(library(rms))
set.seed(362)
n <- 160L
d <- data.frame(a=rnorm(n), b=rnorm(n))
d$t <- round(exp(.6*d$a-.25*d$b+rnorm(n)),2)+.1
censor <- round(runif(n,.6,4),2)
d$lo <- pmin(d$t, censor)
d$hi <- ifelse(d$t <= censor, d$t, Inf)
grid <- seq(.25,.75,.05)
set.seed(21)
draws <- t(replicate(10, sample(n, replace=TRUE))) - 1L
set.seed(21)
order <- sample(n)-1L
run <- function(right, smoother, family="logistic", cv=FALSE, bw=FALSE, automatic=FALSE, what="observed-predicted", window=NULL) {
    formula <- if (right) Ocens(lo, hi) ~ a+b else t ~ a+b
    fit <- orm(formula, data=d, family=family, x=TRUE, y=TRUE, eps=1e-10, gradtol=1e-7)
    options <- list(method="smoothkm", eps=if(cv) 8 else 30)
    if (smoother=="raw") options$msmooth <- "raw" else options$tsmooth <- smoother
    if (smoother=="hare") options <- list(method="hare")
    if (!is.null(window)) options <- modifyList(options,window)
    set.seed(21)
    args <- list(fit=fit,u=1,B=if(cv) 4 else 10,method=if(cv) "crossvalidation" else "boot",bw=bw,aics=12,what=what,prmodsel=FALSE,val.surv.args=options)
    if (!automatic) args$pred <- grid
    result <- do.call(calibrate, args)
    list(window=window,cv=cv,bw=bw,automatic=automatic,what=what,kept=unname(attr(result,"kept")),right=right, smoother=smoother, family=family, columns=colnames(result),
         fitted=as.numeric(attr(result, "predicted")), curve=unname(unclass(result)))
}
cases <- list(run(FALSE,"raw"),run(FALSE,"lowess"),run(FALSE,"supsmu"),run(TRUE,"supsmu"),run(TRUE,"raw","probit"),
              run(FALSE,"supsmu",bw=TRUE,automatic=TRUE,what="observed"),run(TRUE,"raw",cv=TRUE),
              run(TRUE,"raw",window=list(space="x",eps=.45,xinc=.125,xlim=c(-1.5,1.5))),
              run(FALSE,"lowess",window=list(space="x",eps=.4,nignore=6,span=.45)),
              run(TRUE,"supsmu",window=list(nignore=5,xinc=3,bass=3)),
              run(FALSE,"raw",cv=TRUE,window=list(eps=30,varyeps=TRUE,nignore=6,xinc=2)),
              run(FALSE,"hare"),run(TRUE,"hare"),run(TRUE,"hare",cv=TRUE,window=list(maxdim=4)))
cat(jsonlite::toJSON(list(x=unname(as.matrix(d[,1:2])),time=d$t,lower=d$lo,event=is.finite(d$hi),
                          grid=grid,order=order,indices=draws,cases=cases),digits=17,auto_unbox=TRUE,pretty=TRUE,na="null",null="null"))
