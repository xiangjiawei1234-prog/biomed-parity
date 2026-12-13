suppressPackageStartupMessages(library(flexsurv))
d <- transform(survival::lung, years=time/365.25, death=as.integer(status==2),
               decade=(age-60)/10, female=as.integer(sex==2))
knots <- unname(quantile(d$years[d$death == 1],seq(0,1,.2)))
profiles <- data.frame(decade=c(0,.8), female=c(1,0))
times <- c(30,90,180,365,540,730)/365.25
starts <- rbind(c(-.25,1,rep(0,6)), c(.15,1.5,rep(0,4),.1,-.2))
estimate <- function(initial, locations=knots) {
    fit <- flexsurvspline(Surv(years, death) ~ decade + female, data=d, knots=log(locations[2:5]),
                          bknots=log(locations[c(1,6)]), scale="hazard", inits=initial,
                          control=list(reltol=1e-14,maxit=3000))
    stopifnot(fit$opt$convergence == 0, all(is.finite(vcov(fit))))
    results <- summary(fit,newdata=profiles,t=times,type="survival",ci=FALSE)
    list(initial=initial, coefficients=unname(coef(fit)), covariance=unname(vcov(fit)),
         loglik=as.numeric(logLik(fit)), survival=unname(sapply(results, function(v) v$est)))
}
automatic <- unname(quantile(d$years[d$death == 1],seq(.05,.95,length.out=6)))
out <- list(automatic=estimate(starts[1,],automatic), automatic_knots=automatic, n=nrow(d), events=sum(d$death), knots=knots, times=times, profiles=unname(as.matrix(profiles)),
            cases=lapply(seq_len(nrow(starts)),function(i) estimate(starts[i,])))
if ("--rows" %in% commandArgs(TRUE))
    out$rows <- unname(as.matrix(d[c("years","death","decade","female")]))
cat(jsonlite::toJSON(out,auto_unbox=TRUE,digits=17,pretty=TRUE))
