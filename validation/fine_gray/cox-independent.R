# Double-precision reference. Refit both models under case-weight perturbations.
options(warn=2)
suppressPackageStartupMessages(library(survival))
args <- commandArgs(trailingOnly=TRUE)
km <- "--km" %in% args
d <- jsonlite::fromJSON(args[1],simplifyVector=FALSE)
matrix_of <- function(x) do.call(rbind,lapply(x,unlist))
x <- matrix_of(d$x)
z <- matrix_of(d$z)
status <- unlist(d$status)
n <- length(status)
case_fit <- function(case, varying=FALSE) {
    t <- unlist(case$time)
    g <- if(case$stratified) unlist(d$group) else rep(1,n)
    grid <- sort(unique(t[status==1]))
    at_risk <- outer(grid,t,"<=")
    deaths <- outer(grid,t,"==") & matrix(status==1,length(grid),n,byrow=TRUE)
    features <- lapply(grid,function(v) if(varying) cbind(x,z[,2]*log1p(v)) else x)
    censor_weights <- function(w) {
        if(km) {
            ratios <- at_risk*1.
            for(level in unique(g)) {
                ix <- which(g==level)
                fit <- survfit(Surv(t[ix],status[ix]==0) ~ 1, weights=w[ix], se.fit=FALSE)
                left <- function(v) c(1, fit$surv)[1+findInterval(v,fit$time,left.open=TRUE)]
                prior <- ix[status[ix]==2]
                for (j in prior) {
                    after <- grid>t[j]
                    ratios[after,j] <- ifelse(grid[after]>max(t[ix]),0,left(grid[after])/left(t[j]))
                }
            }
            return(ratios)
        }
        cfit <- coxph(Surv(t,status==0) ~ z+strata(g),weights=w,robust=FALSE,ties="breslow",
                      control=coxph.control(eps=1e-12,toler.chol=1e-14))
        risk <- exp(drop(z %*% coef(cfit)))
        ratios <- at_risk*1.
        for (level in unique(g)) {
            ix <- which(g==level)
            cens <- ix[status[ix]==0]
            times <- sort(unique(t[cens]))
            jumps <- vapply(times,function(u) sum(w[cens[t[cens]==u]]) /
                            sum((w*risk)[ix[t[ix]>=u]]),0.)
            hazard <- function(u) c(0,cumsum(jumps))[1+findInterval(u,times)]
            prior <- ix[status[ix]==2]
            ratios[,prior] <- exp(-sweep(pmax(outer(hazard(grid),hazard(t[prior]),"-"),0),2,risk[prior],"*"))
        }
        ratios
    }
    base <- censor_weights(rep(1,n))
    estimate <- function(w,adjust=TRUE) {
        weights <- if(adjust) censor_weights(w) else base
        beta <- numeric(ncol(features[[1]]))
        for(iter in 1:30) {
            score <- numeric(length(beta))
            info <- matrix(0,length(beta),length(beta))
            jumps <- numeric(length(grid))
            for(k in seq_along(grid)) {
                design <- features[[k]]
                mass <- w*weights[k,]*exp(drop(design %*% beta))
                prob <- mass/sum(mass)
                count <- sum(w*deaths[k,])
                jumps[k] <- count/sum(mass)
                centered <- sweep(design,2,colSums(prob*design))
                score <- score+colSums(centered*(w*deaths[k,]))
                info <- info+count*crossprod(centered,prob*centered)
            }
            if(max(abs(score)) < 1e-12) break
            beta <- beta+solve(info,score)
        }
        stopifnot(max(abs(score))<1e-10)
        list(beta=beta,jumps=jumps,information=info)
    }
    fit <- estimate(rep(1,n))
    if(!km) fit$censor_beta <- unname(coef(coxph(Surv(t,status==0) ~ z+strata(g),ties="breslow",
                                         control=coxph.control(eps=1e-12,toler.chol=1e-14))))
    derivative <- function(i,adjust) {
        v <- numeric(n)
        v[i] <- .0001
        output <- function(f) {
            eta <- vapply(features,function(m) sum(m[1,]*f$beta),0.)
            c(f$beta,cumsum(f$jumps),1-exp(-cumsum(f$jumps*exp(eta))))
        }
        (output(estimate(1+v,adjust))-output(estimate(1-v,adjust)))/.0002
    }
    for(mode in c("full","conservative")) {
        p <- length(fit$beta)
        derivatives <- vapply(seq_len(n),derivative,numeric(p+2*length(grid)),adjust=mode=="full")
        fit[[mode]] <- tcrossprod(derivatives[seq_len(p),])
        fit[[paste0(mode,"_se")]] <- sqrt(rowSums(derivatives[-seq_len(p),]^2))
        fit[[paste0(mode,"_row")]] <- derivatives[,1]
    }
    fit
}
cat(jsonlite::toJSON(list(fixed=lapply(d$cases,case_fit),varying=case_fit(d$cases[[4]],TRUE)),digits=17))
