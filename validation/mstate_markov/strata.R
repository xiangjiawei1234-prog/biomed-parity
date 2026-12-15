# Independent stratified score calculation with explicit risk sets at each event.
suppressPackageStartupMessages(library(survival))
case <- jsonlite::fromJSON(commandArgs(trailingOnly=TRUE)[1],simplifyVector=FALSE)[[1]]
rows <- function(x) do.call(rbind,lapply(x,unlist))
id <- unlist(case$subject_ids)
trans <- matrix(NA_integer_,3,3)
trans[rows(case$transitions)+1L] <- 1:3
keep <- as.data.frame(lapply(case$covariate_data,unlist))
keep$site <- id %% 2
rec <- mstate::msprep(time=rows(case$time),status=rows(case$status),trans=trans,id=id,
    start=list(state=unlist(case$start_state)+1,time=unlist(case$start_time)),keep=keep)
history <- mstate::msdata2etm(rec,"id",names(keep))
risk <- subset(history,from==2)
event <- which(risk$to==3)
grid <- c(1,2.5,4,5,6.5,7,9)
set.seed(67)
draws <- matrix(rnorm(11*length(event)),nrow=11)
evaluate <- function(method) {
    fit <- coxph(Surv(entry,exit,to==3)~x+offset(off)+strata(site),data=risk,ties=method)
    w <- exp(risk$x*fit$coefficients[1]+risk$off)
    trace <- function(s) {
        occupied <- subset(history,entry<s & s<=exit)
        state <- occupied$from[match(risk$id,occupied$id)]
        indicator <- cbind(state==1,state==2)*1
        indicator[is.na(indicator)] <- 0
        base <- matrix(0,2,2)
        cross <- adjust <- c(0,0)
        variance <- 0
        score <- matrix(0,length(event),2)
        residual <- numeric(length(event))
        for(k in seq_along(event)) {
            i <- event[k]
            t <- risk$exit[i]
            ix <- which(risk$site==risk$site[i] & risk$entry<t & t<=risk$exit)
            p <- w[ix]/sum(w[ix])
            dx <- risk$x[ix]-sum(p*risk$x[ix])
            dz <- sweep(indicator[ix,,drop=FALSE],2,colSums(p*indicator[ix,,drop=FALSE]))
            residual[k] <- dx[match(i,ix)]
            variance <- variance+sum(p*dx^2)
            adjust <- adjust+colSums(dz*(p*dx*(risk$exit[ix]>s)))
            if(t>s) {
                score[k,] <- dz[match(i,ix),]
                base <- base+crossprod(dz,p*dz)
                cross <- cross+colSums(dz*(p*dx))
            }
        }
        slope <- adjust*fit$var[1,1]
        covariance <- base+variance*outer(slope,slope)-outer(cross,slope)-outer(slope,cross)
        se <- sqrt(ifelse(diag(covariance)>0,diag(covariance),1))
        list(score=colSums(score),covariance=covariance,bootstrap=sweep(draws%*%(score-outer(residual,slope)),2,se,"/"))
    }
    list(ties=method,beta=unname(fit$coefficients),var=fit$var[1,1],traces=lapply(grid,trace))
}
cat(jsonlite::toJSON(list(grid=grid,draws=draws,cases=lapply(c("efron","breslow","exact"),evaluate)),
    auto_unbox=TRUE,digits=17))
