# Stream the installed public life table to the Python test without storing it in the repository.
suppressPackageStartupMessages(library(survival))
d <- data.frame(age=365.25 * c(20.25, 40, 69, 72.75, 89.5, 105),
                sex=rep(c("male","female"),3),
                year=as.Date(c("1938-06-20","1965-04-04","1984-02-29","1998-01-01","2017-08-01","2023-12-31")))
times <- c(0, 90, 365, 365.25, 730, 1826, 3652)
at <- function(t) unname(survexp(followup ~ 1, data=transform(d, followup=t),
                                 ratetable=survexp.us, method="individual.h"))
cuts <- attr(survexp.us, "cutpoints")
hazards <- aperm(array(as.numeric(survexp.us), dim=dim(survexp.us)), c(1,3,2))
out <- list(age_axis=cuts[[1]], calendar_axis=as.numeric(cuts[[3]]), hazards=hazards,
            age=d$age, year=as.numeric(d$year), strata=match(d$sex,dimnames(survexp.us)[[2]]) - 1L,
            times=times, cases=list(list(intervals=1L, cumulative=t(vapply(times, at, numeric(nrow(d)))))))
cat(jsonlite::toJSON(out, auto_unbox=TRUE, digits=17))
