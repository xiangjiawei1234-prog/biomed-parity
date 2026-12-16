suppressPackageStartupMessages(library(survival))
compare <- function(x, z, time, event=NULL) {
    y <- if (is.null(event)) time else Surv(time,event)
    case <- function(outx) {
        list(single=unname(Hmisc::rcorr.cens(x,y,outx)),
             paired=lapply(1:2,function(m) unname(Hmisc::rcorrp.cens(x,z,y,outx,m))))
    }
    list(x=x,z=z,time=time,event=event,all=case(FALSE),distinct=case(TRUE))
}
set.seed(42)
n <- 87
cases <- list(
    compare(c(1,2,4,3),1:4,1:4),
    compare(c(0,1,1,1,2,2,0,0), c(1,1,2,2,2,2,3,1), c(1,2,1,3,1,2,3,4), c(1,0,0,1,1,1,0,1)),
    compare(c(NA,1:6,2), c(2,1,2,3,NA,5,6,7), c(1,3,4,5,5,NA,7,8), c(1,0,1,NA,1,1,0,1)),
    compare(rep(1,5),rep(1,5),1:5),
    compare(1:5,5:1,1:5,rep(0,5)),
    compare(1:5,5:1,rep(1,5),rep(1,5)),
    compare(rnorm(n),rnorm(n),rexp(n),rbinom(n,1,.6)),
    compare(sample(1:5,n,TRUE),sample(1:6,n,TRUE),sample(1:9,n,TRUE),rbinom(n,1,.5)),
    compare(sample(1:9,300,TRUE),sample(1:6,300,TRUE),sample(1:17,300,TRUE),rbinom(300,1,.5)),
    compare(rnorm(270),rnorm(270),rexp(270),rbinom(270,1,.7)),
    compare(sample(0:7,350,TRUE)/10,sample(0:7,350,TRUE)/10,sample(1:12,350,TRUE),rbinom(350,1,.6)))
cat(jsonlite::toJSON(cases, auto_unbox=TRUE, digits=17, na="null", null="null", pretty=TRUE))
