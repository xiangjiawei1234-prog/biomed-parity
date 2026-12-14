suppressPackageStartupMessages(library(gsDesign))
x <- gsDesign(k=2, timing=.45, n.fix=250, test.type=4)
z <- c(-1, x$lower$bound[1], .5, 1, 1.25, 1.4, 1.5, 1.6, 1.75, 1.9, 2, 2.5, x$upper$bound[1], 3)
effects <- c(0,.12,.20,.26)
scenario <- function(rule, assumed=NULL) {
    zfun <- get(rule)
    update <- function(z) ssrCP(z1=z, x=x, z2=zfun, theta=assumed, maxinc=1.8,
                                cpadj=c(.4,.9), overrun=6)
    result <- update(z)
    original <- x$n.I[2]-x$n.I[1]
    # Evaluate each revised second-stage test using the actual increment.
    project <- function(z) {
        d <- update(z)$dat
        extra <- d$n2-x$n.I[1]
        d$critical <- zfun(z1=z, x=x, n2=extra)
        d$revised <- pnorm(d$theta*sqrt(extra)-d$critical)
        d
    }
    bounds <- x$upper$bound[1]
    lower <- x$lower$bound[1]
    cp <- function(v) condPower(v, original, z2=zfun, theta=assumed, x=x)
    points <- c(lower, bounds)
    for (target in c(.4,.9)) {
        if (cp(lower)<target && cp(bounds)>target)
            points <- c(points, uniroot(function(v) cp(v)-target,c(lower,bounds),tol=1e-13)$root)
    }
    capped <- function(v) condPower(v,1.8*x$n.I[2]-x$n.I[1],z2=zfun,theta=assumed,x=x)-.9
    if (capped(lower)<0 && capped(bounds)>0)
        points <- c(points,uniroot(capped,c(lower,bounds),tol=1e-13)$root)
    points <- sort(unique(points))
    integral <- function(f) sum(vapply(seq_len(length(points)-1),function(i)
        integrate(f,points[i],points[i+1],rel.tol=1e-10,abs.tol=1e-11)$value,0.0))
    operating <- function(theta) {
        mu <- sqrt(x$n.I[1])*theta
        early <- pnorm(mu-bounds)
        stopped <- early + pnorm(lower-mu)
        power <- early + integral(function(v) {
            d <- project(v)
            dnorm(v-mu)*pnorm(theta*sqrt(d$n2-x$n.I[1])-d$critical)
        })
        en <- stopped*(x$n.I[1]+6)+integral(function(v) dnorm(v-mu)*update(v)$dat$n2)
        data.frame(theta=theta,power=power,expected=en)
    }
    list(rule=rule, assumed=assumed, rows=project(z),
         integrated=do.call(rbind,lapply(effects,operating)),
         package=Power.ssrCP(result,theta=effects))
}
cases <- list(scenario("z2NC"),scenario("z2NC",.17),scenario("z2Z"),scenario("z2Fisher"))
cat(jsonlite::toJSON(list(version=as.character(packageVersion("gsDesign")), sizes=x$n.I,
    upper=x$upper$bound, lower=x$lower$bound[1], cases=cases),digits=17,auto_unbox=TRUE,pretty=TRUE,na="string",null="null"))
