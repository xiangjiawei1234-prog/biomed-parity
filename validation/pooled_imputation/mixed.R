suppressPackageStartupMessages(library(nlme))
d <- jsonlite::read_json(commandArgs(trailingOnly=TRUE)[1],simplifyVector=TRUE)
g <- rep(1:20,each=5)
center <- function(v) v-ave(v,g)
y <- d$y+2*sin(g)
z <- center(d$z)
fits <- lapply(seq_len(nrow(d$x)),function(i) {
    frame <- data.frame(y,z,g,x=center(d$x[i,]))
    lme(y~x+z,random=~1|g,data=frame,method="REML")
})
q <- t(vapply(fits,fixef,numeric(3)))
u <- lapply(fits,function(m) unname(vcov(m)))
# Use a specified common complete-data df to compare pooling conventions.
pooled <- lapply(1:3,function(j) {
    p <- mice::pool.scalar(q[,j],vapply(u,function(a)a[j,j],0.),n=100,k=3)
    list(estimate=p$qbar,se=sqrt(p$t),df=p$df)
})
cat(jsonlite::toJSON(list(y=y,estimates=unname(q),covariances=u,pooled=pooled),digits=17,auto_unbox=TRUE))
