#!/usr/bin/env Rscript

minimum_fold_support <- 5L
tcga_delta_limits <- c(-0.2, 0.2)
models <- data.frame(
  id = c("bulkrnabert_mlp_cox", "m1000_step558000_mean", "raw_coxnet_fixed"),
  label = c("BulkRNABERT", "M1000 mean pooling", "Coxnet"),
  family = c("bulkrnabert", "m1000", "penalized_cox"),
  route = c("native_source_coordinate", "direct", "native_source_coordinate")
)

checked_prediction_file <- function(survival_root, receipt) {
  if (nrow(receipt) != 1L) stop("Expected one sealed prediction file.", call. = FALSE)
  path <- file.path(dirname(survival_root), receipt$path)
  if (!file.exists(path) || file.size(path) != receipt$bytes ||
      digest::digest(path, file = TRUE, algo = "sha256") != receipt$sha256) {
    stop("Prediction artifact differs from its receipt at ", path, call. = FALSE)
  }
  path
}

read_tcga_benchmark <- function(survival_root, selected_models, bilinear_epoch, read_predictions) {
  release <- jsonlite::fromJSON(file.path(survival_root, "provenance/current_results.json"))
  if (!identical(release$status, "complete") || !identical(release$schema, "m1000_current_survival_results_v2")) {
    stop("Expected the current TCGA benchmark release.", call. = FALSE)
  }
  files <- release$files
  prediction_path <- checked_prediction_file(
    survival_root, files[files$path == "survival_complete/tcga/results/predictions.csv.gz", ]
  )
  coverage_path <- checked_prediction_file(
    survival_root, files[files$path == "survival_complete/tcga/results/fit_coverage.csv", ]
  )
  predictions <- read_predictions(prediction_path, selected_models$family, selected_models$id)
  bilinear_id <- selected_models$id[1L]
  coverage <- read.csv(coverage_path, stringsAsFactors = FALSE)
  fits <- coverage[coverage$model == bilinear_id, ]
  fit_keys <- vapply(seq_len(nrow(fits)), function(i) {
    path <- file.path(dirname(survival_root), fits$fit_directory[i], "fit_meta.json")
    meta <- jsonlite::fromJSON(path)
    if (!isTRUE(meta$final_epochs == bilinear_epoch && meta$selected$epochs == bilinear_epoch &&
                meta$selected$rank %in% c(16L, 32L) && meta$fold == fits$fold[i]) ||
        !identical(meta$head_sha256, fits$head_sha256[i])) {
      stop("Unexpected rank, epoch, or head identity in ", path, call. = FALSE)
    }
    paste(paste0("TCGA_", meta$job$cancer), meta$fold, meta$head_sha256, sep = "/")
  }, character(1))
  bilinear <- predictions[predictions$model == bilinear_id, ]
  prediction_keys <- with(bilinear, paste(cohort, fold, head_sha256, sep = "/"))
  if (length(fit_keys) != 125L || anyDuplicated(fit_keys) || !setequal(fit_keys, prediction_keys)) {
    stop("Expected benchmark predictions tied to 125 epoch-10 bilinear fits.", call. = FALSE)
  }
  predictions
}

check_expanded_figure_pairs <- function(bilinear, baseline) {
  fields <- c("cohort", "fold", "sample_id", "patient_id", "time", "event", "endpoint", "time_unit")
  match_fields <- function(rows) {
    rows <- rows[order(rows$cohort, rows$fold, rows$patient_id), fields, drop = FALSE]
    rownames(rows) <- NULL
    rows
  }
  if (!isTRUE(all.equal(match_fields(bilinear), match_fields(baseline), tolerance = 0,
                        check.attributes = FALSE))) {
    stop("TCGA figure inputs differ in patient IDs, folds, or PFS outcomes.", call. = FALSE)
  }
  skcm <- bilinear[bilinear$cohort == "TCGA_SKCM", ]
  if (nrow(skcm) != 454L || sum(skcm$event) != 322L || anyDuplicated(skcm$patient_id)) {
    stop("Expected 454 expanded SKCM patients and 322 PFS events.", call. = FALSE)
  }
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

compare_cancers <- function(folds, comparator, bilinear_model) {
  eligible <- folds[folds$status == "ok", ]
  scores <- tapply(eligible$auc, list(eligible$cancer, eligible$source_model), mean)
  counts <- table(eligible$cancer, eligible$source_model)
  missing <- setdiff(unique(folds$cancer), rownames(scores))
  if (length(missing)) stop("No eligible held-out fold for ", paste(missing, collapse = ", "), call. = FALSE)
  if (any(!is.finite(scores)) || any(counts != counts[, bilinear_model])) {
    stop("The models must have AUCs for the same eligible folds.", call. = FALSE)
  }
  pairs <- data.frame(
    cancer = rownames(scores), comparator_auc = scores[, comparator], bilinear_auc = scores[, bilinear_model],
    eligible_folds = as.integer(counts[, bilinear_model]), row.names = NULL
  )
  pairs$label <- ifelse(pairs$eligible_folds == 5L, pairs$cancer,
                        sprintf("%s (%d/5)", pairs$cancer, pairs$eligible_folds))
  list(pairs = pairs, limits = tcga_delta_limits)
}

read_tcga_comparison <- function(panel, read_table) {
  axes <- read_table(panel, "axes")
  list(pairs = read_table(panel, "pairs"), limits = c(axes$minimum, axes$maximum))
}

draw_tcga_delta <- function(comparisons, panels, comparator_labels, widths, heights) {
  pairs <- lapply(comparisons, function(comparison) {
    rows <- comparison$pairs
    rows[order(-rows$bilinear_auc, rows$cancer, method = "radix"), ]
  })
  reference <- pairs[[1L]]
  limits <- comparisons[[1L]]$limits
  reference_fields <- c("cancer", "bilinear_auc", "eligible_folds", "label")
  aligned <- vapply(seq_along(panels), function(i) {
    identical(as.list(pairs[[i]][reference_fields]), as.list(reference[reference_fields])) &&
      identical(comparisons[[i]]$limits, limits)
  }, logical(1))
  if (!all(aligned)) stop("Figure 2 panels differ in their bilinear scores, fold support, or axis limits.", call. = FALSE)

  deltas <- lapply(pairs, function(rows) rows$bilinear_auc - rows$comparator_auc)
  values <- unlist(deltas, use.names = FALSE)
  if (any(!is.finite(values) | values < limits[1L] | values > limits[2L])) {
    stop("A TD-AUC difference falls outside the shared Figure 2 limits.", call. = FALSE)
  }
  n <- nrow(reference)
  y <- rev(seq_len(n)) + 1L
  row_limits <- c(0.5, n + 1.5)
  bar_columns <- seq.int(3L, by = 2L, length.out = length(panels))
  last_bar_column <- tail(bar_columns, 1L)
  ink <- "#24323C"
  aubergine <- "#593B5E"
  gray <- "#A3A3AA"
  row_text <- gpar(col = ink, fontsize = 8.3)
  mean_text <- gpar(col = aubergine, fontsize = 8.5, fontface = "bold")
  column_text <- gpar(col = ink, fontsize = 8.4, fontface = "bold")

  grid.newpage()
  pushViewport(viewport(layout = grid.layout(3, length(widths), widths = unit(widths, "in"),
                                             heights = unit(heights, "in"))))
  pushViewport(viewport(layout.pos.row = 2, layout.pos.col = 2:last_bar_column, yscale = row_limits))
  grid.rect(y = unit(y[seq.int(2L, n, by = 2L)], "native"), height = unit(1, "native"),
            gp = gpar(fill = "#F7F6F8", col = NA))
  grid.rect(y = unit(1, "native"), height = unit(1, "native"),
            gp = gpar(fill = "#EAE2F0", col = NA))
  popViewport()

  if (panels[[1L]] == "2c") {
    pushViewport(viewport(layout.pos.row = 1, layout.pos.col = 2))
    grid.text("Cancer", x = 0, y = 0.33, just = "left", gp = column_text)
    grid.text("FoundationDX\ntd_auc", x = 0.90, just = "right", gp = column_text)
    popViewport()
    pushViewport(viewport(layout.pos.row = 2, layout.pos.col = 2, yscale = row_limits))
    grid.text(reference$label, x = 0, y = unit(y, "native"), just = "left", gp = row_text)
    grid.text(sprintf("%.2f", reference$bilinear_auc), x = 0.90, y = unit(y, "native"),
              just = "right", gp = row_text)
    grid.text(sprintf("Mean across %d", n), x = 0, y = unit(1, "native"),
              just = "left", gp = mean_text)
    popViewport()
    pushViewport(viewport(layout.pos.row = 3, layout.pos.col = 2))
    grid.rect(x = 0, y = 0.39, width = unit(0.10, "in"), height = unit(0.065, "in"),
              just = "left", gp = gpar(fill = gray, col = NA))
    grid.text("Both TD-AUCs < 0.50", x = unit(0.14, "in"), y = 0.39,
              just = "left", gp = gpar(col = ink, fontsize = 7))
    grid.text("(x/5) eligible test folds", x = 0, y = 0.17, just = "left", gp = gpar(col = ink, fontsize = 7))
    popViewport()
  }

  ticks <- seq(limits[1L], limits[2L], length.out = 5L)
  tick_labels <- scales::label_number(accuracy = 0.1, style_positive = "plus", style_negative = "minus")(ticks)
  for (i in seq_along(panels)) {
    panel <- panels[i]
    column <- bar_columns[i]
    pushViewport(viewport(layout.pos.row = 1, layout.pos.col = column))
    heading <- if (panel == "2e") "Mean pooling" else comparator_labels[i]
    grid.text(paste(sub("^2", "", panel), heading, sep = "   "),
              gp = gpar(col = ink, fontsize = 10.5, fontface = "bold"))
    popViewport()

    pushViewport(viewport(layout.pos.row = 2, layout.pos.col = column, xscale = limits, yscale = row_limits))
    minor_guides <- unit(ticks[c(2L, 4L)], "native")
    grid.segments(x0 = minor_guides, x1 = minor_guides, y0 = 0, y1 = 1,
                  gp = gpar(col = "#DDD9E0", lwd = 0.5))
    grid.segments(x0 = unit(0, "native"), x1 = unit(0, "native"), y0 = 0, y1 = 1,
                  gp = gpar(col = "#625D67", lwd = 0.7))
    mean_delta <- mean(deltas[[i]])
    bars <- c(deltas[[i]], mean_delta)
    below_chance <- pairs[[i]]$bilinear_auc < 0.5 & pairs[[i]]$comparator_auc < 0.5
    bar_fill <- c(ifelse(below_chance, gray, aubergine), aubergine)
    grid.rect(x = unit(bars / 2, "native"), y = unit(c(y, 1), "native"),
              width = unit(abs(bars), "native"), height = unit(0.62, "native"),
              gp = gpar(fill = bar_fill, col = NA))
    grid.text(sprintf("%+.3f", mean_delta), x = 0.98, y = unit(1, "native"),
              just = "right", gp = mean_text)
    grid.xaxis(at = ticks, label = tick_labels, gp = gpar(col = ink, fontsize = 7.6, lwd = 0.6))
    popViewport()
  }

  pushViewport(viewport(layout.pos.row = 3, layout.pos.col = 3:last_bar_column))
  grid.text("Δ TD-AUC", y = 0.39, gp = gpar(col = ink, fontsize = 8.5))
  grid.text("FoundationDX − comparator", y = 0.17, gp = gpar(col = ink, fontsize = 7))
  popViewport(2)
}

write_tcga_delta <- function(pdf, comparisons, panels, comparator_labels) {
  staged <- tempfile(paste0(".", basename(pdf), "-"), tmpdir = dirname(pdf), fileext = ".pdf")
  on.exit(unlink(staged))
  suppressPackageStartupMessages(library(grid))
  bar_and_gutter <- rep(c(1.56, 0.30), length(panels))[seq_len(2L * length(panels) - 1L)]
  widths <- c(0.15, if (panels[[1L]] == "2c") 1.25 else 0, bar_and_gutter, 0.15)
  heights <- c(0.40, 3.15, 0.55)
  grDevices::cairo_pdf(staged, width = sum(widths), height = sum(heights), family = "sans")
  tryCatch(draw_tcga_delta(comparisons, panels, comparator_labels, widths, heights),
           finally = grDevices::dev.off())
  if (!file.rename(staged, pdf)) stop("Could not publish ", pdf, call. = FALSE)
}

run_tcga_auc_panel <- function(panel, comparator) {
  args <- commandArgs(trailingOnly = TRUE)
  if (identical(args, "--help")) {
    cat(sprintf("Usage: Rscript %s.R [--check]\n", panel))
    cat("Run in r_env. --check reports the fold horizons, AUCs, and cancer means.\n")
    return(invisible(NULL))
  }
  if (length(args) && !identical(args, "--check")) stop("Expected --check or no arguments.", call. = FALSE)

  script_arg <- grep("^--file=", commandArgs(), value = TRUE)
  script_file <- normalizePath(sub("^--file=", "", script_arg), mustWork = TRUE)
  source(file.path(dirname(script_file), "1a.R"), local = TRUE)
  figure_root <- dirname(dirname(script_file))
  source(file.path(dirname(script_file), "plot_tables.R"), local = TRUE)
  comparator_model <- models[models$id == comparator, ]
  if (figure_mode == "redraw") {
    comparison <- read_tcga_comparison(panel, read_table)
  } else {
    suppressPackageStartupMessages({library(survival); library(timeROC)})
    survival_root <- file.path(dirname(figure_root), "survival_complete")
    bilinear_epoch <- 10L
    bilinear_id <- "m1000_step558000_bilinear"
    bilinear_model <- data.frame(
      id = bilinear_id,
      label = sprintf("M1000 bilinear (head epoch %d)", bilinear_epoch),
      family = "m1000", route = "direct"
    )
    selected_models <- rbind(bilinear_model, comparator_model)
    predictions <- read_tcga_benchmark(survival_root, selected_models, bilinear_epoch, read_predictions)
    check_expanded_figure_pairs(predictions[predictions$model == bilinear_id, ],
                                predictions[predictions$model == comparator, ])
    folds <- evaluate_tcga_folds(predictions, evaluate_set, selected_models)
    comparison <- compare_cancers(folds, comparator, bilinear_id)
    if (figure_mode == "prepare") {
      save_table(panel, "folds", folds)
      save_table(panel, "pairs", comparison$pairs)
      save_table(panel, "axes", data.frame(minimum = comparison$limits[1], maximum = comparison$limits[2],
                                           head_epoch = bilinear_epoch))
      return(invisible(NULL))
    }
    if (identical(args, "--check")) {
      cat("Test-fold AUCs\n")
      write.csv(folds, stdout(), row.names = FALSE)
      cat("Cancer means\n")
      write.csv(comparison$pairs, stdout(), row.names = FALSE)
      return(invisible(NULL))
    }
  }
  pdf <- file.path(pdf_dir, paste0(panel, ".pdf"))
  write_tcga_delta(pdf, list(comparison), panel, comparator_model$label)
  cat("Wrote", pdf, "with", nrow(comparison$pairs), "cancers and",
      sum(comparison$pairs$eligible_folds), "eligible folds\n")
}

if (sys.nframe() == 0L) run_tcga_auc_panel("2d", "bulkrnabert_mlp_cox")
