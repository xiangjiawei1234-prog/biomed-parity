suppressPackageStartupMessages(library(gsDesign2))
# Independent single-stratum calculation, splitting both changes of slope.
precise <- function(time, approx, weighted, ratio, hr) {
    p <- ratio/(1+ratio)
    n <- 15*min(time,12)
    cuts <- sort(unique(c(0,4,max(0,time-12),time)))
    integral <- function(f) sum(vapply(seq_len(length(cuts)-1),function(i)
        integrate(f,cuts[i],cuts[i+1],abs.tol=1e-12,rel.tol=1e-11)$value,0.0))
    kernel <- function(x, q=p, null=FALSE, kind="mean") {
        j <- 1+(x>4)
        h <- c(.07,.09)
        a <- b <- h
        if (null) a <- b <- h*(1-q+q*hr) else b <- h*hr
        surv <- function(rate) exp(-rate[1]*pmin(4,x)-rate[2]*pmax(0,x-4))
        u <- (1-q)*surv(a)
        v <- q*surv(b)
        w <- if (weighted) 1-u-v else 1
        d <- 15*pmin(12,time-x)*exp(-.001*x)*(u*a[j]+v*b[j])
        s <- u*v/(u+v)^2
        if (approx=="event_driven" && kind!="denom") s <- q*(1-q)
        w*s*d*switch(kind,mean=log(hr[j]),var=w,denom=1)
    }
    scale <- if (approx=="event_driven") 180 else n
    delta <- integral(kernel)/180
    sigma2 <- integral(function(x) kernel(x,kind="var"))/scale
    data.frame(unsplit_delta=integrate(function(x) kernel(x)/180,0,time)$value,delta=delta,sigma2=sigma2,theta=-delta/sigma2,info=n*sigma2,
        info0=n*integral(function(x) kernel(x,null=TRUE,kind="var"))/scale,
        ahr=exp(integral(function(x) kernel(x,.5))/integral(function(x) kernel(x,.5,kind="denom"))))
}
scenario <- function(approx, weighted=FALSE, ratio=1) {
    hr <- if (approx=="event_driven") c(.5,.5) else c(1.15,.56)
    inputs <- list(enroll_rate=define_enroll_rate(duration=12,rate=15),
                   fail_rate=define_fail_rate(duration=c(4,100),fail_rate=c(.07,.09),hr=hr,dropout_rate=.001),
                   ratio=ratio,analysis_time=c(6,15,26),approx=approx)
    if (weighted) inputs$weight <- list(method="fh",param=list(rho=0,gamma=1))
    result <- do.call(gs_info_wlr, inputs)
    list(approx=approx,weighted=weighted,ratio=ratio,hr=hr,info=result,
         precise=do.call(rbind,lapply(inputs$analysis_time,precise,approx,weighted,ratio,hr)))
}
cases <- list(scenario("event_driven"),scenario("event_driven",ratio=2),
              scenario("generalized_schoenfeld"),scenario("generalized_schoenfeld",TRUE,2))
cat(jsonlite::toJSON(cases,digits=17,auto_unbox=TRUE,pretty=TRUE))
