# Matched TCGA patients for pooled HRs (2E) and fold-level discrimination (S5).
minimum_fold_support <- 5L

checked_prediction_file <- function(survival_root, receipt) {
  if (nrow(receipt) != 1L) stop("Expected one sealed prediction file.", call. = FALSE)
  path <- file.path(dirname(survival_root), receipt$path)
  if (!file.exists(path) || file.size(path) != receipt$bytes ||
      digest::digest(path, file = TRUE, algo = "sha256") != receipt$sha256) {
    stop("Prediction artifact differs from its receipt at ", path, call. = FALSE)
  }
  path
}

validate_tcga_predictions <- function(predictions, selected_models) {
  model_indices <- match(predictions$model, selected_models$id)
  keys <- c("cohort", "fold", "sample_id", "patient_id", "time", "event")
  if (anyNA(predictions[c(keys, "risk")]) || !setequal(predictions$model, selected_models$id) ||
      any(!is.finite(predictions$risk) | !is.finite(predictions$time) | predictions$time < 0 |
            !predictions$event %in% 0:1 | predictions$time_unit != "days") ||
      any(predictions$branch != "tcga" | predictions$correction != "none" | predictions$endpoint != "PFS" |
            predictions$family != selected_models$family[model_indices] |
            predictions$route != selected_models$route[model_indices]) ||
      anyDuplicated(predictions[c("cohort", "model", "patient_id")]) ||
      anyDuplicated(predictions[c("cohort", "model", "sample_id")])) {
    stop("Expected one held-out prediction per patient and model from the TCGA PFS runs.", call. = FALSE)
  }
  coverage <- table(predictions$cohort, predictions$fold, predictions$model)
  if (dim(coverage)[1L] != 25L || !setequal(predictions$fold, 1:5) || any(coverage == 0)) {
    stop("Expected predictions for every selected model in each of five folds across 25 TCGA cancers.", call. = FALSE)
  }
  outcomes <- lapply(split(predictions[keys], predictions$model), function(x) {
    x <- x[order(x$cohort, x$sample_id, method = "radix"), ]
    rownames(x) <- NULL
    x
  })
  if (!all(vapply(outcomes, identical, logical(1), outcomes[[1L]]))) {
    stop("Patients, folds or PFS outcomes differ across TCGA models.", call. = FALSE)
  }
}

evaluate_tcga_folds <- function(predictions, evaluate_set, selected_models, metric = "auc") {
  validate_tcga_predictions(predictions, selected_models)
  keys <- data.frame(model = selected_models$label, saved_model = selected_models$id,
                     correction = "none", setting = 1L)
  groups <- split(predictions, list(predictions$cohort, predictions$fold), drop = TRUE)
  do.call(rbind, lapply(groups, function(fold) {
    cancer <- sub("^TCGA_", "", fold$cohort[1L])
    number <- fold$fold[1L]
    audit <- evaluate_set(fold, keys, cancer, paste("Fold", number),
                          minimum_support = minimum_fold_support, metric = metric)
    audit$fold <- number
    audit
  }))
}

fit_hr <- function(rows, context) {
  fit <- withCallingHandlers(
    coxph(Surv(time, event) ~ high, data = rows, ties = "efron", na.action = na.fail,
          control = coxph.control(eps = 1e-11, iter.max = 50L, timefix = FALSE)),
    warning = function(w) stop(context, ": ", conditionMessage(w), call. = FALSE)
  )
  beta <- unname(coef(fit)["high"])
  se <- sqrt(vcov(fit)["high", "high"])
  interval <- exp(beta + c(-1, 1) * qnorm(.975) * se)
  if (fit$n != nrow(rows) || fit$nevent != sum(rows$event) || !is.finite(se) || se <= 0 ||
      any(!is.finite(interval) | interval <= 0)) stop("Invalid Cox fit for ", context)
  data.frame(hr = exp(beta), se_log_hr = se, lower_95 = interval[1L], upper_95 = interval[2L])
}

hr_counts <- function(x) {
  high <- x$high == 1L
  data.frame(n_patients = nrow(x), n_events = sum(x$event),
             n_at_median = sum(x$risk == x$median_risk),
             n_low = sum(!high), n_high = sum(high),
             events_low = sum(x$event[!high]), events_high = sum(x$event[high]))
}

# Define groups within each held-out fold, then pool the labels for one Cox fit.
pooled_tcga_hr <- function(x) {
  cancer <- sub("^TCGA_", "", x$cohort[1L])
  model <- x$model[1L]
  context <- paste(cancer, model)
  x <- x[order(x$fold, x$sample_id, method = "radix"), ]
  x$median_risk <- ave(x$risk, x$fold, FUN = median)
  x$high <- as.integer(x$risk > x$median_risk)
  high <- x$high == 1L
  if (all(high) || !any(high)) stop("Empty pooled risk group in ", context, call. = FALSE)

  # Both groups must have an event while someone in the other group is at risk.
  # Check the pooled risk sets, including tied times and day zero.
  low_info <- sum(!high & x$event == 1L & x$time <= max(x$time[high]))
  high_info <- sum(high & x$event == 1L & x$time <= max(x$time[!high]))
  if (!low_info || !high_info) stop("Nonestimable pooled HR in ", context, call. = FALSE)
  estimate <- data.frame(cancer = cancer, source_model = model, hr_counts(x),
                         informative_low = low_info, informative_high = high_info,
                         fit_hr(x, context), method = "fold_median_pooled_cox")
  # The continuous-score analysis uses these moments. The HR split uses only the median.
  folds <- do.call(rbind, lapply(split(x, x$fold), function(f) {
    data.frame(cancer = cancer, source_model = model, fold = f$fold[1L],
               risk_mean = mean(f$risk), sample_sd = sd(f$risk),
               median_risk = f$median_risk[1L], hr_counts(f))
  }))
  list(folds = folds, estimate = estimate)
}

tcga_hazard_ratios <- function(predictions, selected_models, standardization) {
  validate_tcga_predictions(predictions, selected_models)
  groups <- split(predictions, list(predictions$cohort, predictions$model), drop = TRUE)
  results <- lapply(groups, pooled_tcga_hr)
  estimates <- do.call(rbind, lapply(results, "[[", "estimate"))
  folds <- do.call(rbind, lapply(results, "[[", "folds"))
  saved <- standardization[standardization$model %in% selected_models$id, ]
  keys <- with(folds, paste(cancer, source_model, fold, sep = "/"))
  expected <- with(saved, paste(sub("^TCGA_", "", cohort), model, fold, sep = "/"))
  if (anyDuplicated(expected) || anyDuplicated(keys) || !setequal(keys, expected)) {
    stop("Missing or duplicate TCGA fold standardization records.")
  }
  saved <- saved[match(keys, expected), ]
  if (any(saved$constant | saved$n != folds$n_patients) ||
      !isTRUE(all.equal(folds$risk_mean, saved$mean, tolerance = 1e-12)) ||
      !isTRUE(all.equal(folds$sample_sd, saved$sample_sd, tolerance = 1e-12))) {
    stop("Fold standardization differs from the saved TCGA benchmark.")
  }
  fdx <- estimates[estimates$source_model == selected_models$id[1L], ]
  estimates$hr_difference <- fdx$hr[match(estimates$cancer, fdx$cancer)] - estimates$hr
  if (nrow(fdx) != 25L || nrow(estimates) != 125L || nrow(folds) != 625L ||
      sum(fdx$n_patients) != 9661L || sum(fdx$n_events) != 3968L) stop("Unexpected TCGA PFS roster.")
  list(folds = folds, estimates = estimates)
}

# Separate from the high/low HRs. Compare the fitted partial log likelihoods of
# five single-score Cox models on the same patients, with one baseline per cancer.
tcga_continuous_scores <- function(predictions, selected_models) {
  validate_tcga_predictions(predictions, selected_models)
  p <- predictions[order(predictions$cohort, predictions$fold, predictions$patient_id), ]
  models <- split(p, factor(p$model, levels = selected_models$id))
  ref <- models[[1L]]
  n <- nrow(ref)
  stopifnot(!anyDuplicated(ref$patient_id), length(models) == 5L)
  raw <- vapply(models, function(m) {
    stopifnot(identical(m$patient_id, ref$patient_id))
    m$risk
  }, numeric(n))
  cancer <- as.integer(factor(ref$cohort))
  cell <- as.integer(interaction(cancer, ref$fold, lex.order = TRUE, drop = TRUE))
  sizes <- tabulate(cell)
  stopifnot(length(unique(cancer)) == 25L, length(sizes) == 125L, !is.unsorted(cell))
  standardize <- function(x) {
    center <- rowsum(x, cell, reorder = FALSE) / sizes
    x <- x - center[cell, , drop = FALSE]
    s <- sqrt(rowsum(x*x, cell, reorder = FALSE) / (sizes - 1L))
    if (any(!is.finite(s) | s <= 0)) stop("Undefined fold-specific score standard deviation.")
    x / s[cell, , drop = FALSE]
  }
  control <- coxph.control(eps = 1e-11, iter.max = 50L, timefix = FALSE)
  fit <- function(score) {
    d <- data.frame(time = ref$time, event = ref$event, score, cancer)
    m <- coxph(Surv(time, event) ~ score + strata(cancer), data = d,
               ties = "efron", control = control, na.action = na.fail)
    stopifnot(m$n == n, is.finite(coef(m)), m$iter < control$iter.max)
    c(beta = unname(coef(m)), ll = m$loglik[2L])
  }
  observed <- apply(standardize(raw), 2L, fit)
  delta <- observed["ll", 1L] - observed["ll", -1L]

  # Resample patients within cancer and fold, keeping all five scores together.
  # Recompute the z scores and refit the common slope for each model in every draw.
  seed <- 20261221L
  B <- 10000L
  set.seed(seed)
  y <- Surv(ref$time, ref$event)
  starts <- rep(cumsum(sizes) - sizes, sizes)
  widths <- rep(sizes, sizes)
  draws <- matrix(NA_real_, B, length(delta))
  # Optional recovery for long runs. Only aggregate differences and RNG state
  # are saved. A changed input, solver, script or seed starts a fresh stream.
  cache <- Sys.getenv("M1000_TCGA_BOOTSTRAP_DIR")
  completed <- 0L
  if (nzchar(cache)) {
    key <- digest::digest(list(raw, y, cell, cancer, B, seed, RNGkind(), R.version.string,
                               packageVersion("survival"), deparse(body(tcga_continuous_scores))))
    path <- file.path(cache, paste0("2e-bootstrap-", key, ".rds"))
    if (file.exists(path)) {
      state <- readRDS(path)
      completed <- nrow(state$draws)
      stopifnot(completed <= B, ncol(state$draws) == length(delta), all(is.finite(state$draws)))
      draws[seq_len(completed), ] <- state$draws
      assign(".Random.seed", state$rng, envir = .GlobalEnv)
      message("Resuming after ", completed, " paired draws")
    }
  }
  for (b in seq_len(B)[seq_len(B) > completed]) {
    idx <- starts + floor(runif(n) * widths) + 1L
    stopifnot(all(cell[idx] == cell))
    x <- standardize(raw[idx, , drop = FALSE])
    outcome <- y[idx, , drop = FALSE]
    ll <- vapply(seq_along(models), function(j) {
      # Use the same Cox solver without rebuilding a formula for each bootstrap fit.
      f <- coxph.fit(x[, j, drop = FALSE], outcome, strata = cancer, offset = NULL,
                     init = observed["beta", j], control = control, method = "efron",
                     rownames = NULL, resid = FALSE)
      stopifnot(f$iter < control$iter.max, is.finite(f$coefficients), is.finite(f$loglik[2L]))
      f$loglik[2L]
    }, numeric(1L))
    draws[b, ] <- ll[1L] - ll[-1L]
    if (nzchar(cache) && b %% 200L == 0L) {
      pending <- tempfile(tmpdir = cache)
      saveRDS(list(draws = draws[seq_len(b), , drop = FALSE], rng = .Random.seed),
              pending, compress = FALSE)
      stopifnot(file.rename(pending, path))
    }
    if (b %% 1000L == 0L) message("Completed ", b, " of ", B, " paired draws")
  }
  stopifnot(all(is.finite(draws)))
  # Two-sided, centered paired bootstrap. Adjust the four FDX contrasts together.
  error <- abs(sweep(draws, 2L, delta, "-"))
  radius <- apply(error, 2L, quantile, probs = .95, type = 1, names = FALSE)
  exceedances <- colSums(sweep(error, 2L, abs(delta), ">="))
  p_boot <- (exceedances + 1L) / (B + 1L)
  data.frame(reference = selected_models$id[1L], comparator = selected_models$id[-1L],
             score = "standardized_by_cancer_fold", strata = "cancer",
             patients = n, events = sum(ref$event), fdx_loglik = observed["ll", 1L],
             comparator_loglik = observed["ll", -1L], delta_loglik = delta,
             ci95_lo = delta - radius, ci95_hi = delta + radius, p_boot = p_boot,
             p_holm4 = p.adjust(p_boot, "holm"), exceedances = exceedances,
             replicates = B, seed = seed, row.names = NULL)
}
