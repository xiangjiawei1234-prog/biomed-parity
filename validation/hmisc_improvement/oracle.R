compare <- function(old,new,y,level=.95) {
    fit <- Hmisc::improveProb(old,new,y)
    values <- unlist(fit)
    keys <- c("nri","nri.ev","nri.ne","idi")
    estimate <- values[keys]
    se <- values[paste0("se.",keys)]
    width <- qnorm((1+level)/2)*se
    summary <- cbind(estimate,se,estimate/se,2*pnorm(-abs(estimate/se)),estimate-width,estimate+width)
    list(old=old,new=new,y=y,level=level,values=unname(values),summary=unname(summary))
}
set.seed(41)
cases <- list(compare(c(.1,.2,.6,.7,.3,.4),c(.1,.1,.7,.6,.1,.4),c(1,0,1,0,1,0)),
              compare(c(.5,.2,.1,.6,.7,.8),c(.6,.1,.1,.7,.9,.1),c(0,0,0,1,1,1),.90),
              compare(c(.3,NA,.4,.9,.2,.2,.5),c(.1,.2,NA,.9,.1,.5,.3),c(0,1,0,1,0,1,NA)),
              compare(rep(.5,4),c(0,1,0,1),c(0,1,0,1)),
              compare(rep(.5,4),rep(.5,4),c(0,1,0,1)),
              compare(c(.5,.5,.5),c(.8,.1,.6),c(1,0,0)),
              compare(runif(100),runif(100),rbinom(100,1,.4),.99))
cat(jsonlite::toJSON(cases,digits=17,auto_unbox=TRUE,na="string",pretty=TRUE))
