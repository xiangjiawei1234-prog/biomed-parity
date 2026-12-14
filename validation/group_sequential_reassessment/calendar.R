suppressPackageStartupMessages(library(gsDesign))
# Independent two-period cumulative incidence, conditional on attained age.
cutoff <- 7.5
age <- c(0,1,2,3,4,5,6,7,7.5)
group <- c(0,1,0,0,1,1,0,1,0)
strata <- c(1,1,2,2,1,2,1,2,1)
incidence <- function(a, duration, arm, s) {
    failure <- if(s==1) c(.08,.12) else c(.04,.09)
    if(arm==1) failure <- failure * if(s==1) c(1.1,.55) else c(.85,.7)
    loss <- if(arm==1) c(.015,.005) else c(.01,.02)
    rate <- failure+loss
    first <- pmin(duration,pmax(0,4-a))
    failure[1]/rate[1]*(1-exp(-rate[1]*first)) +
        exp(-rate[1]*first)*failure[2]/rate[2]*(1-exp(-rate[2]*(duration-first)))
}
events <- function(time) {
    elapsed <- time-cutoff
    n <- 30+sum(mapply(incidence,age,elapsed,group,strata))
    for (s in 1:2) for (arm in 0:1) {
        rate <- function(u) ifelse(u<9,c(9,5)[s],c(15,8)[s])
        upper <- min(time,16)
        if (upper<=cutoff) next
        knots <- c(9,time-4)
        cuts <- sort(unique(c(cutoff,knots[knots>cutoff & knots<upper],upper)))
        for (j in seq_len(length(cuts)-1))
            n <- n+integrate(function(u) rate(u)*(1+arm)/3*incidence(0,time-u,arm,s),
                             cuts[j],cuts[j+1],rel.tol=1e-12)$value
    }
    n
}
x <- gsDesign(k=2,timing=.5,test.type=4)
x$n.I <- c(30,60)
decision <- ssrCP(1.65,x=x,maxinc=1.8,cpadj=c(.4,.9))$dat
targets <- c(30,35,60,ceiling(decision$n2))
times <- c(cutoff,9,11.5,13,16,23,48)
dates <- vapply(targets,function(goal)
    uniroot(function(t) events(t)-goal,c(cutoff,48),tol=1e-11)$root,0.)
cat(jsonlite::toJSON(list(ages=age,arm=group,strata=strata,times=times,events=vapply(times,events,0.),
    targets=targets,dates=dates,upper=x$upper$bound,lower=x$lower$bound[1],revised=decision$n2),
    digits=17,pretty=TRUE,auto_unbox=TRUE))
