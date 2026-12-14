# Independently invert calendar time for each component, then take the latest.
base <- file.path(commandArgs(trailingOnly=TRUE)[1], "..")
source(file.path(base, "group_sequential_weighted_logrank", "oracle.R"))
source(file.path(base, "group_sequential_maxcombo", "oracle.R"))
spec <- list(control_hazards=c(.07,.09), hazard_durations=4, accrual_rates=15,
             accrual_durations=12, control_dropout=c(0,0), allocation_ratio=1,
             weights=list(c(0,0),c(0,1)), hazard_ratios=c(1.15,.56))
measure <- function(time, index, field) {
    spec$analysis_times <- time
    spec$weight <- weights_for(spec, c(index,index))
    independent_moments(spec)[[field]][1]
}
schedule <- function(field, indices) {
    solve_time <- function(i) {
        final <- measure(26,i,field)
        uniroot(function(t) measure(t,i,field)/final-.45, c(1,26), tol=1e-10)$root
    }
    max(vapply(indices,solve_time,0.0))
}
cat(jsonlite::toJSON(list(events=schedule("event",1), both=schedule("info0",1:2),
                          ordinary=schedule("info0",1)),digits=17,auto_unbox=TRUE,pretty=TRUE))
