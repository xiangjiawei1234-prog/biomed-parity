suppressPackageStartupMessages(library(gsDesign2))
x <- gs_power_wlr(enroll_rate=define_enroll_rate(duration=12,rate=15),
                  fail_rate=define_fail_rate(duration=c(4,100),fail_rate=c(.07,.09),hr=c(1.15,.56), dropout_rate=.001),
                  ratio=2,analysis_time=c(8,15,26), event=NULL,info_scale="h0_info",
                  upar=list(sf=gsDesign::sfHSD,total_spend=.025,param=-4),
                  lower=gs_b, lpar=c(-1.3,-.25,-Inf))
obs <- data.frame(analysis=rep(1:3,each=2),event=c(20,6,32,40,46,82))
update <- function(events, timing, binding=FALSE) {
    x$input$binding <- binding
    fit <- gs_update_ahr(x,alpha=.02,ustime=timing,event_tbl=events)
    precise <- function(theta) {
        gs_power_npe(theta=theta,theta1=fit$analysis$theta,info=fit$analysis$info0,info_scale="h0_info",
            upper=gs_spending_bound,
            upar=list(sf=gsDesign::sfHSD,total_spend=.02,param=-4,timing=timing),
            lower=gs_b,lpar=c(-1.3,-.25,-Inf),binding=binding,r=128,tol=1e-11)
    }
    h1 <- precise(fit$analysis$theta)
    h0 <- precise(0)
    list(analysis=fit$analysis,bounds=fit$bound,
         refined=data.frame(bound=h1$bound,z=h1$z,probability=h1$probability,probability0=h0$probability))
}
result <- list(original=x$analysis,full=update(obs,c(.2,.6,1)), partial=update(obs[1:4,], c(.22,.62,1)),
               binding=update(obs,c(.2,.6,1),TRUE))
cat(jsonlite::toJSON(result,auto_unbox=TRUE,digits=17,na="string",pretty=TRUE))
