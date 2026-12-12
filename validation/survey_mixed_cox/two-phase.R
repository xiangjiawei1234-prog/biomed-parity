script <- sub("^--file=", "", grep("^--file=", commandArgs(), value = TRUE)[1])
source(file.path(dirname(script), "curve-gradient.R"))
base <- commandArgs(trailingOnly = TRUE)
if (!length(base)) base <- "validation/coxme_covariance/expected-random-design.json"
reference <- jsonlite::fromJSON(base)
data <- as.data.frame(reference$data)
data$site <- factor(data$site)
data$lab <- factor(data$lab)
site_index <- as.integer(data$site)
site_design <- model.matrix(~ site - 1, data)
random_design <- cbind(site_design, site_design * data$x, model.matrix(~ lab - 1, data))
labels <- reference$labels
colnames(random_design) <- labels
data <- cbind(data, random_design)
data$patient <- seq_len(nrow(data))
data$phase1_stratum <- factor(ifelse(site_index <= 7L, "north", "south"))
population <- c(north = 225L, south = 240L)
data$population <- unname(population[data$phase1_stratum])
data$in_domain <- data$patient %% 7L != 1L
strata <- survival::strata
control <- coxme::coxme.control(eps = 1e-11, toler.chol = 1e-12)

fit_case <- function(clustered, with_na=FALSE) {
    frame <- data
    if (clustered) {
        frame$phase2 <- site_index %% 3L != 1L
        frame$phase2_stratum <- frame$phase1_stratum
    } else {
        frame$phase2 <- (frame$patient %% 5L != 0L) & (frame$x == 1L | frame$patient %% 3L != 0L)
        frame$phase2_stratum <- interaction(frame$phase1_stratum, frame$x)
    }
    design <- survey::twophase(id = list(~patient, if (clustered) ~site else ~patient),
                               strata = list(~phase1_stratum, ~phase2_stratum), fpc = list(~population, NULL),
                               data = frame, subset = ~phase2, method = "full")
    frame$design_weight <- NA_real_
    frame$design_weight[frame$phase2] <- weights(design)
    frame$start <- frame$entry
    frame$stop <- frame$time
    if (clustered) {
        midpoint <- (frame$start + frame$stop) / 2
        early <- transform(frame, stop = midpoint, event = 0L)
        late <- transform(frame, start = midpoint)
        records <- rbind(early, late)
    } else {
        records <- frame
    }
    if (with_na) {
        records$known_offset[records$patient %% 13 == 0] <- NA_real_
        records$z[records$patient %% 7 == 0 & records$start == records$entry] <- NA_real_
    }
    used <- records$phase2 & records$in_domain & complete.cases(records[c("known_offset", "z")])
    analysis <- records[used, ]
    analysis$case_weight <- analysis$design_weight / mean(analysis$design_weight)
    random_term <- if (clustered) paste0("(", paste(labels, collapse = " + "), " | 1)") else "(1 | site)"
    model <- reformulate(c("x", "z", "offset(known_offset)", "strata(phase1_stratum)", random_term),
                         "survival::Surv(start, stop, event)")
    scale <- if (clustered) c(1.15, .7) else .65
    kernels <- lapply(1:2, function(k) structure(reference$kernels[k, , ], dimnames = list(labels, labels)))
    refit <- function(analysis) {
        if (clustered) {
            coxme::coxme(model, analysis, weights = case_weight, varlist = coxme::coxmeMlist(kernels),
                         vfixed = scale, control = control, ties = "efron")
        } else {
            coxme::coxme(model, analysis, weights = case_weight, vfixed = scale, control = control, ties = "efron")
        }
    }
    mixed <- refit(analysis)
    gradients <- matrix(0, nrow(frame), 4)
    gradients[unique(analysis$patient), ] <- curve_gradient(analysis, analysis$patient, refit, analysis$start,
                                                            analysis$stop, analysis$phase1_stratum == "north")
    curve_se <- sqrt(diag(survey::twophase2var(gradients[frame$phase2, ], design)))
    analysis$conditional_offset <- analysis$known_offset + predict(mixed, type = "lp") - drop(as.matrix(analysis[c("x", "z")]) %*% coef(mixed))
    fixed_at_mode <- survival::coxph(survival::Surv(start, stop, event) ~ x + z + strata(phase1_stratum) + offset(conditional_offset),
                                    analysis, weights = case_weight, init = coef(mixed), robust = FALSE, ties = "efron",
                                    control = survival::coxph.control(iter.max = 0))
    record_influence <- residuals(fixed_at_mode, type = "score", weighted = TRUE) %*% vcov(mixed)
    aggregate <- rowsum(record_influence, analysis$patient)
    influence <- matrix(0, nrow(frame), ncol(record_influence))
    influence[as.integer(rownames(aggregate)), ] <- aggregate
    covariance <- survey::twophase2var(influence[frame$phase2, ], design)
    phases <- attr(covariance, "phases")
    list(included=frame$patient %in% analysis$patient, record_included=used[records$phase2],
         curve_se = unname(curve_se), phase2 = frame$phase2, phase2_stratum = frame$phase2_stratum, start = records$start, stop = records$stop,
         event = records$event, unit_index = if (clustered) records$patient - 1L else NULL, kernel_scales = scale,
         beta = unname(coef(mixed)), covariance = unname(covariance), phase1_covariance = unname(phases$phase1),
         phase2_covariance = unname(phases$phase2), naive_covariance = unname(vcov(mixed)), influence = influence,
         random = unname(coxme::ranef(mixed)[[1L]]))
}

cases <- list(grouped = fit_case(FALSE), crossed_records = fit_case(TRUE),
              grouped_na = fit_case(FALSE, TRUE), crossed_na = fit_case(TRUE, TRUE))
cat(jsonlite::toJSON(list(R = as.character(getRversion()), survey = as.character(packageVersion("survey")),
    phase1_stratum = data$phase1_stratum, population = as.list(population), in_domain = data$in_domain, cases = cases),
    auto_unbox = TRUE, null = "null", digits = 17, pretty = TRUE), "\n", sep = "")
