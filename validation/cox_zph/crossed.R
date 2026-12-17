suppressPackageStartupMessages(library(coxme))
run <- function(nested, ties, slopes=FALSE) {
    set.seed(if (nested) 381 else 204)
    n <- 180
    d <- data.frame(site=factor(rep(1:6,each=30)),unit=rep(1:3,60),
                    age=rnorm(n),marker=rnorm(n),entry=sample(0:3,n,TRUE),
                    event=rbinom(n,1,.65),known=rnorm(n,0,.15))
    d$unit <- if (nested) interaction(d$site,d$unit,drop=TRUE) else factor(d$unit)
    d$time <- d$entry+sample(1:25,n,TRUE)
    if (slopes) {
        site <- model.matrix(~site-1, d)
        unit <- model.matrix(~unit-1, d)
        basis <- cbind(site,site*d$age,site*d$marker,unit)
        labels <- colnames(basis) <- paste0("b",seq_len(ncol(basis)))
        covariance <- matrix(c(.3,.05,.02,.05,.2,.03,.02,.03,.15),3)
        kernel <- as.matrix(Matrix::bdiag(kronecker(covariance,diag(ncol(site))),.2*diag(ncol(unit))))
        dimnames(kernel) <- list(labels,labels)
        random <- paste0("(",paste(labels,collapse=" + ")," | 1)")
        form <- reformulate(c("age","marker","offset(known)",random),"Surv(entry,time,event)")
        m <- coxme(form,cbind(d,basis),varlist=coxmeMlist(list(kernel)),vfixed=1,ties=ties)
    } else {
        m <- coxme(Surv(entry,time,event)~age+marker+offset(known)+(1|site)+(1|unit),
                   d,ties=ties,x=FALSE,y=TRUE,vfixed=list(.3,.2))
    }
    m$method <- m$ties
    test <- cox.zph(m, transform="rank")
    with_offset <- m
    with_offset$linear.predictor <- m$linear.predictor+d$known
    alternative <- cox.zph(with_offset,transform="rank")
    list(slopes=slopes,included=list(table=unname(alternative$table),residuals=unname(alternative$y),
                       variance=unname(alternative$var)),nested=nested,ties=ties,design=unname(as.matrix(d[c("age","marker")])),
         time=d$time,event=d$event,entry=d$entry,offset=d$known,site=as.integer(d$site),
         unit=as.integer(d$unit),beta=unname(fixef(m)),lp=unname(m$linear.predictor),
         table=unname(test$table),residuals=unname(test$y),variance=unname(test$var))
}
cat(jsonlite::toJSON(list(run(FALSE,"efron"),run(TRUE,"breslow"),
                         run(FALSE,"breslow",TRUE),run(TRUE,"efron",TRUE)),auto_unbox=TRUE,digits=17,pretty=TRUE))
