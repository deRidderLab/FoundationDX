# Fold-level TD-AUC on matched TCGA patients.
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

evaluate_tcga_folds <- function(predictions, evaluate_set, selected_models) {
  model_indices <- match(predictions$model, selected_models$id)
  if (!setequal(predictions$model, selected_models$id) ||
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

  keys <- data.frame(model = selected_models$label, saved_model = selected_models$id,
                     correction = "none", setting = 1L)
  groups <- split(predictions, list(predictions$cohort, predictions$fold), drop = TRUE)
  do.call(rbind, lapply(groups, function(fold) {
    cancer <- sub("^TCGA_", "", fold$cohort[1L])
    number <- fold$fold[1L]
    audit <- evaluate_set(fold, keys, cancer, paste("Fold", number), minimum_support = minimum_fold_support)
    audit$fold <- number
    audit
  }))
}
