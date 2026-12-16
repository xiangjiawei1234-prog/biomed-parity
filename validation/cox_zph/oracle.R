suppressPackageStartupMessages(library(survival))
set.seed(641)
n <- 105
d <- data.frame(x=rnorm(n), group=factor(sample(1:3,n,TRUE)), site=sample(1:3,n,TRUE),
                weight=runif(n,.4,2), off=rnorm(n,0,.25), entry=sample(0:3,n,TRUE))
d$time <- d$entry + sample(1:18,n,TRUE)
d$event <- rbinom(n,1,.63)
run <- function(transform="km", strata=FALSE, weighted=FALSE, delayed=FALSE, ties="efron",
                grouped=TRUE, single=FALSE, global=TRUE, custom=FALSE, structural=FALSE, eps=1e-11) {
    a <- d
    if (structural) a$x[a$site==2] <- 0
    if (!weighted) {a$weight <- 1; a$off <- 0}
    resp <- if(delayed) Surv(a$entry,a$time,a$event) else Surv(a$time,a$event)
    form <- if (strata) resp ~ x + group + strata(site) + offset(off) else resp ~ x + group + offset(off)
    fit <- coxph(form, a, weights=weight, x=TRUE, y=TRUE, ties=ties, control=coxph.control(eps=eps))
    z <- cox.zph(fit,transform=if(custom) sqrt else transform,terms=grouped,singledf=single,global=global)
    df <- if (custom) 2 else if (single) 5 else 4
    lines <- lapply(seq_len(ncol(z$y)),function(j) {
        curve <- plot(z,var=j,plot=FALSE,df=df,nsmo=31)
        unname(cbind(curve$x,curve$y))
    })
    list(curves=lines,df=df,eps=eps,design=unname(fit$x),time=a$time,event=a$event,weight=a$weight,offset=a$off,
         entry=if(delayed) a$entry else NULL,strata=if(strata) a$site else NULL,ties=ties,
         transform=if(custom) "sqrt" else transform,grouped=grouped,single=single,global=global,
         beta=unname(coef(fit)),table=unname(z$table),rows=rownames(z$table), x=z$x,
         times=z$time,y=unname(z$y),var=unname(z$var),site=if(strata) as.integer(z$strata) else NULL)
}
cases <- list(run(),run("rank",TRUE,TRUE,grouped=FALSE),run("log",TRUE,TRUE,TRUE,"breslow",single=TRUE),
              run("identity",ties="breslow",global=FALSE),run(strata=TRUE,delayed=TRUE,weighted=TRUE),
              run(custom=TRUE,weighted=TRUE),run(strata=TRUE,structural=TRUE),
              run(eps=1e-9,weighted=TRUE,strata=TRUE),run("identity",eps=1e-9,delayed=TRUE))
cat(jsonlite::toJSON(cases,digits=17,auto_unbox=TRUE,na="null",null="null",pretty=TRUE))
