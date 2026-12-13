# Synthetic calendar hazards distinguish interpolation from birthday alignment.
suppressPackageStartupMessages(library(survival))
birth <- as.Date(c("1954-06-16","1959-12-31","1960-02-29","1965-11-03","1968-01-01"))
subjects <- data.frame(year=as.Date(c("1994-03-15","1995-12-31","1996-02-29","1999-05-16","2002-01-01")))
subjects$age <- as.numeric(subjects$year - birth) + c(0,.25,0,.75,0)
age <- (30:48) * 365.25
year <- as.Date(paste0(1995:2001,"-01-01"))
rates <- outer(seq_along(age), seq_along(year), function(i,j) (1 + i^2 / 100 + .25 * j) * 1e-4)
dimnames(rates) <- list(age=as.character(30:48), year=as.character(1995:2001))
attr(rates, "cutpoints") <- list(age, year)
attr(rates, "dimid") <- c("age", "year")
class(rates) <- "ratetable"
times <- c(0, 1, 90, 181, 365, 366, 731, 913, 1200, 2200, 3400)
evaluate <- function(intervals) {
    table <- rates
    if (intervals == 1L) attr(table,"type") <- c(2L,4L) else attr(table,"factor") <- c(0L,intervals)
    stopifnot(is.ratetable(table))
    at <- function(t) unname(survexp(followup ~ 1, data=transform(subjects, followup=t),
                                     ratetable=table, method="individual.h"))
    hazard <- t(vapply(times, at, numeric(nrow(subjects))))
    list(intervals=intervals, cumulative=hazard)
}
out <- list(age_axis=age, calendar_axis=as.numeric(year), hazards=unname(unclass(rates)),
            age=subjects$age, year=as.numeric(subjects$year), times=times, cases=lapply(c(1L,2L,4L),evaluate))
cat(jsonlite::toJSON(out, auto_unbox=TRUE, pretty=TRUE, digits=17))
