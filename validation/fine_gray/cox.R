suppressPackageStartupMessages(library(wtcrsk))
set.seed(141205)
n <- 96L
x <- matrix(rnorm(2*n),ncol=2)
z <- cbind(x[,1],rnorm(n))
g <- rep(1:2,each=n/2)
a <- rexp(n,exp(.35*x[,1]-.2*x[,2]))
b <- rexp(n,exp(-.15*x[,1]))
loss <- rexp(n,exp(.4*z[,2]+.3*z[,1]+.15*g))
time <- pmin(a,b,loss)
status <- ifelse(time==loss,0L,ifelse(time==a,1L,2L))
evaluate <- function(stratified, ties) {
    t <- if(ties) ceiling(time*20)/20 else time
    fit <- function(conservative) {
        m <- if(stratified) crr.wt.COX.str(t,status,x,z,g,TRUE,conservative) else
            crr.wt.COX(t,status,x,z,TRUE,conservative)
        list(beta=m$beta,se=m$beta_se,time=m$time,baseline=m$a10,baseline_se=m$a10se)
    }
    result <- list(stratified=stratified,time=t,full=fit(FALSE),conservative=fit(TRUE))
    if(ties) {
        # Same observations, but the first tied row is no longer a competitor.
        first <- which(t==min(t) & status!=2)[1]
        order <- c(first,setdiff(seq_len(n),first))
        t <- t[order]
        status <- status[order]
        x <- x[order,]
        z <- z[order,]
        g <- g[order]
        result$permuted <- fit(FALSE)
        result$permuted_conservative <- fit(TRUE)
    }
    result
}
cases <- list(evaluate(FALSE,FALSE),evaluate(TRUE,FALSE),evaluate(FALSE,TRUE),evaluate(TRUE,TRUE))
cat(jsonlite::toJSON(list(version=as.character(packageVersion("wtcrsk")),x=x,z=z,group=g,
                          status=status,cases=cases),digits=17,auto_unbox=TRUE))
