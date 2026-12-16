suppressPackageStartupMessages(library(polspline))
scenario <- function(seed, censored, shape, dimension, penalty) {
    set.seed(seed)
    x <- rnorm(160)
    y <- exp(.6*x + shape*pmax(x,0) + rnorm(length(x)))
    t <- if(censored) pmin(y, runif(length(x),.2,4)) else y
    event <- as.integer(t==y)
    fit <- hare(t,event,x,maxdim=dimension,penalty=penalty)
    grid <- seq(-2,2,.5)
    horizon <- c(.1,.5,1,2,5)
    list(time=t,event=event,score=x,maxdim=dimension,penalty=penalty,
         basis=unname(fit$fcts),knots=unname(fit$knots),loglik=unname(fit$logl[,1]),
         grid=grid,horizon=horizon,
         survival=sapply(horizon,function(u) 1-phare(u,grid,fit)))
}
cases <- list(scenario(21,FALSE,0,5,log(160)),scenario(16,TRUE,0,5,log(160)),
              scenario(35,TRUE,-1.5,5,2),scenario(51,FALSE,-.8,6,2))
cat(jsonlite::toJSON(cases,digits=17,auto_unbox=TRUE,na="null"))
