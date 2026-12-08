#!/usr/bin/env Rscript

script_arg <- grep("^--file=", commandArgs(), value = TRUE)
script_file <- normalizePath(sub("^--file=", "", script_arg), mustWork = TRUE)
source(file.path(dirname(script_file), "4b.R"), local = TRUE)

read_lodo_jobs <- function(path, reference_arm) {
  jobs <- jsonlite::fromJSON(path, simplifyVector = FALSE)
  jobs <- Filter(function(job) {
    identical(job$branch, "lodo") && identical(job$family, reference_arm$family) &&
      identical(job$route, reference_arm$route) && identical(job$correction, reference_arm$correction) &&
      identical(paste(job$family, job$state, "bilinear", sep = "_"), reference_arm$saved_model) &&
      "bilinear" %in% job$heads
  }, jobs)
  heldout_cohorts <- unlist(lapply(jobs, `[[`, "heldout_datasets"), use.names = FALSE)
  test_ids <- unlist(lapply(jobs, `[[`, "test_ids"), use.names = FALSE)
  holdout_groups <- vapply(jobs, `[[`, character(1), "heldout_group")
  if (!length(jobs) || anyDuplicated(holdout_groups) || anyDuplicated(heldout_cohorts) ||
      anyDuplicated(test_ids)) {
    stop("Invalid LODO holdout groups in ", path, call. = FALSE)
  }
  for (job in jobs) {
    partition <- unlist(c(job$train_ids, job$test_ids), use.names = FALSE)
    if (anyDuplicated(partition) || !setequal(partition, test_ids)) {
      stop("Training is not the complement of the held-out group for ", job$job_id, call. = FALSE)
    }
  }
  jobs
}

read_lodo_arm <- function(path, arm, jobs, task, read_predictions) {
  rows <- read_predictions(path, arm$family, arm$saved_model)
  rows <- rows[which(rows$route == arm$route & rows$correction == arm$correction), ]
  expected_cohorts <- unlist(lapply(jobs, `[[`, "heldout_datasets"), use.names = FALSE)
  fields <- c("task", "branch", "cohort", "fold", "source_job_id", "combat_expression_transductive")
  if (anyNA(rows[fields]) || !setequal(rows$cohort, expected_cohorts) ||
      any(rows$task != task | rows$branch != "lodo" | rows$fold != 0L) ||
      any(as.logical(rows$combat_expression_transductive) != (arm$correction == "combat_transductive")) ||
      anyDuplicated(rows$sample_id) || any(!nzchar(rows$source_job_id)) ||
      length(unique(rows$source_job_id)) != length(jobs)) {
    stop("Unexpected LODO cohort coverage for ", task, " / ", arm$label, call. = FALSE)
  }
  for (job in jobs) {
    heldout <- rows[rows$cohort %in% job$heldout_datasets, ]
    source <- unique(heldout$source_job_id)
    if (!setequal(heldout$sample_id, unlist(job$test_ids)) || length(source) != 1L ||
        (arm$model == "m1000" && !identical(source, job$job_id))) {
      stop("Wrong held-out fit for ", task, " / ", job$heldout_group, " / ", arm$label, call. = FALSE)
    }
  }
  rows[score_columns]
}

evaluate_lodo_cohorts <- function(survival_root, arms, read_predictions, evaluate_set, minimum_support, metric) {
  lodo_cancers <- cancers[cancers$task %in% c("soft_tissue_sarcoma", "melanoma"), ]
  results <- lapply(seq_len(nrow(lodo_cancers)), function(i) {
    cancer <- lodo_cancers[i, ]
    directory <- paste0(cancer$task, "_lodo")
    jobs <- read_lodo_jobs(file.path(survival_root, directory, "config", "jobs.json"), arms[1L, ])
    predictions <- do.call(rbind, lapply(seq_len(nrow(arms)), function(j) {
      path <- file.path(survival_root, arms$prediction_root[j], directory, "results", "predictions.csv.gz")
      read_lodo_arm(path, arms[j, ], jobs, cancer$task, read_predictions)
    }))
    do.call(rbind, lapply(jobs, function(job) {
      # Cohorts belonging to the same study share a fit and retain their own evaluation horizons.
      do.call(rbind, lapply(job$heldout_datasets, function(cohort) {
        target <- data.frame(cancer = cancer$label, heldout_group = job$heldout_group,
                             n_training = length(job$train_ids), cohort = cohort)
        evaluate_cohort(predictions, arms, target, evaluate_set, minimum_support, metric)
      }))
    }))
  })
  cohorts <- do.call(rbind, results)
  cohorts$cancer <- factor(cohorts$cancer, levels = lodo_cancers$label)
  cohorts
}

run_lodo_panel <- function(panel, arms = figure_4b_arms, comparison_names = c("none", "combat"), metrics = "auc") {
  run_cohort_panel(panel, arms, comparison_names, evaluate = evaluate_lodo_cohorts,
                   cohort_label = "Held-out", title = "Leave-one-dataset-out survival prediction",
                   height = 7, metrics = metrics)
}

if (sys.nframe() == 0L) run_lodo_panel("4e")
