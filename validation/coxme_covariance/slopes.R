suppressPackageStartupMessages(library(coxme))
run <- function(seed,ties,two=FALSE) {
    set.seed(seed)
    n <- 320L
    g <- factor(rep(seq_len(16),20))
    x <- rnorm(n)
    z <- rnorm(n)
    b <- rnorm(16)
    u <- .3*b+.55*rnorm(16)
    extra <- if(two) (.2*b-.3*u+.65*rnorm(16))[g]*z else 0
    t <- rexp(n,exp(.4*x-.2*z+b[g]+u[g]*x+extra))
    if(ties=="efron") t <- ceiling(10*t)/10
    e <- rbinom(n,1,.8)
    control <- coxme.control(eps=1e-12,toler.chol=1e-14,optpar=list(method="BFGS",control=list(reltol=1e-11)))
    if(two) {
        # coxmeFull can propose indefinite three-dimensional correlations.
        # Use fixed coxmeMlist evaluations with a positive-definite R outer fit.
        indicators <- model.matrix(~g-1)
        basis <- cbind(indicators,indicators*x,indicators*z)
        labels <- colnames(basis) <- paste0("b",seq_len(ncol(basis)))
        data <- cbind(data.frame(t,e,x,z),basis)
        random <- paste0("(",paste(labels,collapse=" + ")," | 1)")
        form <- reformulate(c("x","z",random),"Surv(t,e)")
        block <- function(par) {
            L <- matrix(0,3,3)
            diag(L) <- exp(par[1:3])
            L[lower.tri(L)] <- par[4:6]
            tcrossprod(L)
        }
        evaluate <- function(par) {
            K <- kronecker(block(par),diag(nlevels(g)))
            dimnames(K) <- list(labels,labels)
            coxme(form,data,varlist=coxmeMlist(list(K)),vfixed=1,ties=ties,control=control,y=TRUE)
        }
        solution <- optim(rep(0,6),function(par) -evaluate(par)$loglik[2],method="L-BFGS-B",
                          lower=c(rep(-5,3),rep(-2,3)),upper=c(rep(1,3),rep(2,3)),
                          control=list(factr=1e4,ndeps=rep(1e-5,6)))
        stopifnot(solution$convergence==0)
        v <- block(solution$par)
        m <- evaluate(solution$par)
        effects <- matrix(ranef(m)[[1]],nrow=nlevels(g))
    } else {
        m <- coxme(Surv(t,e)~x+z+(1+x|g),ties=ties,control=control,y=TRUE)
        v <- VarCorr(m)[[1]]
        se <- sqrt(diag(v))
        diag(v) <- 1
        v <- v*outer(se,se)
        effects <- as.matrix(ranef(m)[[1]])
    }
    m$method <- ties
    test <- cox.zph(m)
    list(time=t,event=e,group=as.integer(g),design=unname(cbind(x,z)),ties=ties,
         covariance=unname(v),random=unname(effects),beta=unname(fixef(m)),
         integrated=unname(m$loglik[2]),table=unname(test$table),residuals=unname(test$y))
}
cat(jsonlite::toJSON(list(run(12,"breslow"),run(38,"efron"),run(74,"efron",TRUE)),digits=17,auto_unbox=TRUE,pretty=TRUE))
