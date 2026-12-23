#!/usr/bin/env Rscript

# Figure 2E and both pages of supp4 (combined S5) use the same TCGA PFS benchmark.
head_epoch <- 10L
tcga_models <- data.frame(
  id = c("m1000_step558000_bilinear", "raw_coxnet_fixed", "bulkrnabert_mlp_cox",
         "m1000_step558000_mean", "bulkformer_mean_cox"),
  label = c("M1000 bilinear (head epoch 10)", "Coxnet", "BulkRNABERT", "M1000 mean pooling", "BulkFormer"),
  family = c("m1000", "penalized_cox", "bulkrnabert", "m1000", "bulkformer"),
  route = c("direct", "native_source_coordinate", "native_source_coordinate", "direct", "native_source_coordinate"),
  column = c("bilinear_auc", "coxnet_auc", "bulkrnabert_auc", "mean_pooling_auc", "bulkformer_auc"),
  stringsAsFactors = FALSE
)

tcga_result_files <- function(survival_root) {
  release <- jsonlite::fromJSON(file.path(survival_root, "provenance/current_results.json"))
  if (!identical(release$status, "complete") || !identical(release$schema, "m1000_current_survival_results_v2")) {
    stop("Expected the current TCGA benchmark release.", call. = FALSE)
  }
  release$files
}

read_tcga_benchmark <- function(survival_root, selected_models, bilinear_epoch, read_predictions, checked_prediction_file) {
  files <- tcga_result_files(survival_root)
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

tcga_model_columns <- function(metric) sub("_auc$", paste0("_", metric), tcga_models$column)

tcga_auc_order <- function(pairs) order(-pairs$bilinear_auc, pairs$cancer, method = "radix")

tcga_cohort_counts <- function(folds, cancers) {
  # Count every test fold once even if it is ineligible for a particular metric.
  roster <- unique(folds[c("cancer", "fold", "n_patients", "n_events")])
  if (anyNA(roster) || !setequal(roster$cancer, cancers) || !setequal(roster$fold, 1:5) ||
      any(table(roster$cancer, roster$fold) != 1L) || !setequal(folds$source_model, tcga_models$id) ||
      any(table(folds$cancer, folds$fold, folds$source_model) != 1L) ||
      any(roster$n_patients <= 0 | roster$n_events < 0 | roster$n_events > roster$n_patients)) {
    stop("Expected matching patient and event counts for every model in all five test folds.", call. = FALSE)
  }
  totals <- rowsum(roster[c("n_patients", "n_events")], roster$cancer)
  totals[cancers, , drop = FALSE]
}

tcga_cancer_means <- function(folds, metric = "auc") {
  stopifnot(metric %in% c("auc", "cindex"))
  eligible <- folds[folds$status == "ok", , drop = FALSE]
  matched <- table(eligible$cancer, eligible$fold, eligible$source_model)
  if (!all(apply(matched, c(1L, 2L), function(n) all(n == 0L) || all(n == 1L)))) {
    stop("Eligible test folds differ between models.", call. = FALSE)
  }
  scores <- tapply(eligible[[metric]], list(eligible$cancer, eligible$source_model), mean)
  counts <- table(eligible$cancer, eligible$source_model)
  reference <- tcga_models$id[1L]
  if (nrow(scores) != 25L || !setequal(colnames(scores), tcga_models$id) ||
      any(!is.finite(scores)) || any(counts != counts[, reference])) {
    stop("Expected paired scores for five models across 25 TCGA cancers.", call. = FALSE)
  }
  pairs <- data.frame(cancer = rownames(scores), eligible_folds = as.integer(counts[, reference]),
                      row.names = NULL)
  pairs$label <- ifelse(pairs$eligible_folds == 5L, pairs$cancer,
                        sprintf("%s (%d/5)", pairs$cancer, pairs$eligible_folds))
  columns <- tcga_model_columns(metric)
  for (i in seq_along(columns)) pairs[[columns[i]]] <- unname(scores[, tcga_models$id[i]])
  pairs
}

verify_saved_tcga_cindex <- function(folds, survival_root, checked_prediction_file) {
  files <- tcga_result_files(survival_root)
  saved_path <- checked_prediction_file(
    survival_root, files[files$path == "survival_complete/tcga/results/tcga_cindex_by_fold.csv", ]
  )
  saved <- read.csv(saved_path, stringsAsFactors = FALSE)
  saved <- saved[saved$model %in% tcga_models$id, ]
  expected_keys <- with(saved, paste(cohort, fold, model, sep = "/"))
  keys <- with(folds, paste(paste0("TCGA_", cancer), fold, source_model, sep = "/"))
  if (length(keys) != 625L || anyDuplicated(keys) || anyDuplicated(expected_keys) ||
      !setequal(keys, expected_keys) || any(folds$status != "ok")) {
    stop("Expected comparable pairs in all 125 test folds for each model.", call. = FALSE)
  }
  expected <- saved[match(keys, expected_keys), ]
  if (anyNA(expected[c("n_patients", "cindex")]) || any(folds$n_patients != expected$n_patients) ||
      any(!is.finite(folds$cindex) | abs(folds$cindex - expected$cindex) > 1e-12)) {
    stop("Recomputed Harrell C-indices differ from the saved TCGA fold scores.", call. = FALSE)
  }
}

prepare_tcga_panels <- function(figure_root, panel) {
  source(file.path(figure_root, "scripts", "survival_transfer.R"), local = TRUE)
  source(file.path(figure_root, "scripts", "tcga_fold_scores.R"), local = TRUE)
  suppressPackageStartupMessages({
    library(survival)
    if (panel == "supp4") library(timeROC)
  })
  survival_root <- file.path(dirname(figure_root), "survival_complete")
  predictions <- read_tcga_benchmark(survival_root, tcga_models, head_epoch, read_predictions, checked_prediction_file)
  skcm <- predictions[predictions$cohort == "TCGA_SKCM" & predictions$model == tcga_models$id[1L], ]
  if (nrow(skcm) != 454L || sum(skcm$event) != 322L) stop("Expected the expanded SKCM cohort.")
  axes <- function(limit, ticks) {
    data.frame(minimum = -limit, maximum = limit, head_epoch = head_epoch, tick_limit = ticks)
  }
  if (panel == "2e") {
    files <- tcga_result_files(survival_root)
    stats_path <- checked_prediction_file(
      survival_root, files[files$path == "survival_complete/tcga/results/tcga_fold_standardization.csv", ]
    )
    hr <- tcga_hazard_ratios(predictions, tcga_models, read.csv(stats_path, stringsAsFactors = FALSE))
    # Each cancer and model has exactly one full-cohort estimate.
    estimates <- hr$estimates
    cancers <- sort(unique(estimates$cancer), method = "radix")
    if (any(table(estimates$cancer, estimates$source_model) != 1L)) stop("Expected one pooled HR per model and cancer.")
    pairs <- data.frame(cancer = cancers, label = cancers)
    for (i in seq_len(nrow(tcga_models))) {
      scores <- estimates[estimates$source_model == tcga_models$id[i], ]
      pairs[[tcga_model_columns("hr")[i]]] <- scores$hr[match(cancers, scores$cancer)]
    }
    hr$pairs <- pairs
    hr$axes <- axes(2, 2)
    return(list(hr = hr, continuous = list(scores = tcga_continuous_scores(predictions, tcga_models))))
  }
  # Retain the released table IDs, labels and ordering for both S5 metrics.
  auc <- evaluate_tcga_folds(predictions, evaluate_set, tcga_models, "auc")
  models <- tcga_models
  models$label[c(1L, 4L)] <- c("FoundationDX", "Mean pooling")
  ci <- evaluate_tcga_folds(predictions, evaluate_set, models, "cindex")
  verify_saved_tcga_cindex(ci, survival_root, checked_prediction_file)
  auc_pairs <- tcga_cancer_means(auc, "auc")
  ci_pairs <- tcga_cancer_means(ci, "cindex")
  ci_pairs <- ci_pairs[match(auc_pairs$cancer[tcga_auc_order(auc_pairs)], ci_pairs$cancer), ]
  list(auc = list(folds = auc, pairs = auc_pairs, axes = axes(.21, .20)),
       cindex = list(folds = ci, pairs = ci_pairs, axes = axes(.11, .10)))
}

# Keep this comparison separate from the median-split HR bars and their mean.
continuous_p_labels <- function(scores) {
  if (!identical(scores$comparator, tcga_models$id[-1L]) ||
      any(scores$reference != tcga_models$id[1L] | scores$strata != "cancer" |
          scores$score != "standardized_by_cancer_fold" | scores$patients != 9661L |
          scores$events != 3968L | scores$replicates != 10000L | !is.finite(scores$delta_loglik) |
          !is.finite(scores$p_boot) | scores$p_boot <= 0 | scores$p_boot > 1) ||
      !isTRUE(all.equal(scores$p_holm4, p.adjust(scores$p_boot, "holm")))) {
    stop("Expected four matching cancer-stratified continuous-score comparisons.")
  }
  lapply(scores$p_holm4, function(p) {
    bquote("Holm-adjusted " * italic(P) * .(sprintf(" = %.4f", p)))
  })
}

write_tcga_panel <- function(pdf, metric, axes, folds, pairs, continuous = NULL) {
  suppressPackageStartupMessages(library(grid))
  is_hr <- metric == "hr"
  with_counts <- metric != "cindex"
  metric_label <- switch(metric, hr = "HR", auc = "TD-AUC", cindex = "C-index")
  if (is_hr && ("eligible_folds" %in% names(pairs) || "hr" %in% names(folds) ||
                !identical(pairs$label, pairs$cancer) ||
                !all(c("median_risk", "n_at_median", "n_low", "n_high") %in% names(folds)) ||
                any(!is.finite(folds$median_risk) | folds$n_high > folds$n_patients %/% 2L |
                    folds$n_low - folds$n_at_median > folds$n_patients %/% 2L))) {
    stop("Expected one median split per held-out fold and one pooled HR per cancer and model.", call. = FALSE)
  }
  rows <- switch(metric, hr = pairs[order(-pairs$bilinear_hr, pairs$cancer, method = "radix"), ],
                 auc = pairs[tcga_auc_order(pairs), ], cindex = pairs)
  if (with_counts) counts <- tcga_cohort_counts(folds, rows$cancer)
  columns <- tcga_model_columns(metric)
  scores <- rows[[columns[1L]]]
  comparator_columns <- columns[-1L]
  limits <- c(axes$minimum, axes$maximum)
  tick_limit <- axes$tick_limit
  others <- as.matrix(rows[comparator_columns])
  differences <- scores - others
  if (nrow(rows) != 25L || anyDuplicated(rows$cancer) || nrow(axes) != 1L || axes$head_epoch != head_epoch ||
      limits[1] >= 0 || limits[1] != -limits[2] ||
      !is.finite(tick_limit) || tick_limit <= 0 || tick_limit > limits[2] ||
      any(!is.finite(differences) | differences < limits[1] | differences > limits[2])) {
    stop("Unexpected TCGA panel inputs or differences outside the common axis.", call. = FALSE)
  }

  staged <- tempfile(".tcga-panel-", tmpdir = dirname(pdf), fileext = ".pdf")
  on.exit(unlink(staged))
  # Millimetres at the final A4 print size. Columns 3, 5, 7 and 9 contain bars.
  # Keep the four comparisons and their three gutters within the same A4 span.
  gap <- if (is_hr) 4 else 5.5
  comparison_width <- if (with_counts) 132.5 else 144.5
  bar_width <- (comparison_width - 3 * gap) / 4
  widths <- c(0.6, if (with_counts) 44 else 32, bar_width, rep(c(gap, bar_width), 3), 4.9)
  heights <- c(7.5, 13, 82.5, 14)
  if (is_hr) p_labels <- continuous_p_labels(continuous)
  if (with_counts) {
    script <- normalizePath(sub("^--file=", "", grep("^--file=", commandArgs(), value = TRUE)))
    source(file.path(dirname(script), "figure_type.R"), local = TRUE)
  }
  if (with_counts) main_device(staged, sum(widths) / 25.4, sum(heights) / 25.4) else
    grDevices::cairo_pdf(staged, width = sum(widths) / 25.4, height = sum(heights) / 25.4,
                       family = "DejaVu Sans")
  tryCatch({
    grid.newpage()
    pushViewport(viewport(layout = grid.layout(length(heights), length(widths),
                                              widths = unit(widths, "mm"), heights = unit(heights, "mm"))))
    ink <- "#24323C"
    positive <- "#238B57"
    negative <- "#C44E52"
    gray <- "#A3A3AA"
    direction_color <- function(delta) ifelse(delta > 0, positive, ifelse(delta < 0, negative, ink))
    row_text <- gpar(col = ink, fontsize = if (with_counts) 7 else 8.3)
    mean_text <- gpar(col = ink, fontsize = if (with_counts) 7 else 8.3, fontface = "bold")
    column_text <- gpar(col = ink, fontsize = if (with_counts) 7 else 7.9, fontface = "bold")
    pushViewport(viewport(layout.pos.row = 1, layout.pos.col = 2:9))
    if (is_hr) {
      grid.text("E", x = 0, y = 0.58, just = "left", gp = gpar(col = ink, fontsize = 12))
    }
    grid.text("Progression-free survival across TCGA cancers", x = unit(if (is_hr) 5.8 else 0, "mm"), y = 0.58,
              just = "left", gp = gpar(col = ink, fontsize = if (with_counts) 9.4 else 10.4, fontface = "bold"))
    popViewport()
    n <- nrow(rows)
    y <- rev(seq_len(n)) + 1L
    row_limits <- c(0.5, n + 1.5)
    pushViewport(viewport(layout.pos.row = 3, layout.pos.col = 2:9, yscale = row_limits))
    grid.rect(y = unit(y[seq.int(2L, n, by = 2L)], "native"), height = unit(1, "native"),
              gp = gpar(fill = "#F7F6F8", col = NA))
    grid.rect(y = unit(1, "native"), height = unit(1, "native"), gp = gpar(fill = "#EAE2F0", col = NA))
    popViewport()
    # Keep the direction key with the comparison columns in the A4 crop as well.
    pushViewport(viewport(layout.pos.row = 2, layout.pos.col = 3:9))
    for (side in c(-1, 1)) {
      colour <- direction_color(side)
      text <- paste(if (is_hr) "Higher HR for" else "Favors", if (side < 0) "comparator" else "FoundationDX (FDX)")
      style <- gpar(col = colour, fontsize = if (with_counts) 7 else 7.6, fontface = "bold")
      anchor <- unit(.5, "npc") + unit(side * 2.5, "mm")
      key <- textGrob(text, x = anchor, y = .83, just = if (side < 0) "right" else "left", gp = style)
      grid.draw(key)
      start <- anchor + side * (grobWidth(key) + unit(1.7, "mm"))
      grid.segments(start, .83, start + unit(side * 7, "mm"), .83,
                    arrow = arrow(type = "closed", length = unit(1.1, "mm")),
                    gp = gpar(col = colour, fill = colour, lwd = 1.1))
    }
    popViewport()
    pushViewport(viewport(layout.pos.row = 2, layout.pos.col = 2))
    score_x <- if (with_counts) unit(38.1, "mm") else .82
    count_x <- unit(23.5, "mm")
    model_y <- .46
    label_y <- .18
    grid.text("FDX", x = score_x, y = model_y, gp = column_text)
    grid.text("Cancer", x = 0, y = label_y, just = "left", gp = column_text)
    if (with_counts) grid.text("N/events", x = count_x, y = label_y, gp = column_text)
    grid.text(metric_label, x = score_x, y = label_y, gp = column_text)
    popViewport()
    pushViewport(viewport(layout.pos.row = 3, layout.pos.col = 2, yscale = row_limits))
    grid.text(rows$label, x = 0, y = unit(y, "native"), just = "left", gp = row_text)
    if (with_counts) {
      count_labels <- sprintf("%s/%d", format(counts$n_patients, big.mark = ",", trim = TRUE), counts$n_events)
      grid.text(count_labels, x = count_x, y = unit(y, "native"), gp = row_text)
    }
    grid.text(sprintf(if (is_hr) "%.3f" else "%.2f", scores), x = score_x, y = unit(y, "native"), just = "centre", gp = row_text)
    grid.text(sprintf("Mean across %d", n), x = 0, y = unit(1, "native"), just = "left", gp = mean_text)
    popViewport()

    ticks <- c(-tick_limit, 0, tick_limit)
    tick_labels <- scales::label_number(accuracy = if (is_hr) .1 else .01, style_positive = "plus", style_negative = "minus")(ticks)
    if (with_counts) tick_labels <- sub("−", "–", tick_labels)
    tick_labels[2L] <- "0"
    # Keep the endpoint labels inside their own axes when ticks reach the limits.
    inset <- if (is_hr) 2.5 else 1.3
    label_x <- unit(ticks, "native") + unit(c(inset, 0, -inset), "mm")
    axis_edits <- gEditList(gEdit("labels", x = label_x))
    headings <- sub("^M1000 mean pooling$", "Mean pooling", tcga_models$label[-1L])
    for (i in seq_along(comparator_columns)) {
      column <- 2L * i + 1L
      pushViewport(viewport(layout.pos.row = 2, layout.pos.col = column))
      prefix <- if (with_counts) "FDX –" else "FDX −"
      grid.text(paste(prefix, headings[i]), y = model_y, gp = column_text)
      edge <- if (is_hr) 0 else .055
      grid.segments(edge, label_y, 1 - edge, label_y, gp = gpar(col = "#B9B7C0", lwd = .65))
      popViewport()
      pushViewport(viewport(layout.pos.row = 3, layout.pos.col = column, xscale = limits, yscale = row_limits))
      guides <- unit(c(-tick_limit, tick_limit) / 2, "native")
      grid.segments(x0 = guides, x1 = guides, y0 = 0, y1 = 1, gp = gpar(col = "#DDD9E0", lwd = .5))
      grid.segments(x0 = unit(0, "native"), x1 = unit(0, "native"), y0 = 0, y1 = 1,
                    gp = gpar(col = "#625D67", lwd = .7))
      delta <- differences[, i]
      mean_delta <- mean(delta)
      bars <- c(delta, mean_delta)
      threshold <- if (is_hr) 1 else .5
      both_below <- scores < threshold & others[, i] < threshold
      fills <- c(ifelse(both_below, gray, direction_color(delta)), direction_color(mean_delta))
      grid.rect(x = unit(bars / 2, "native"), y = unit(c(y, 1), "native"), width = unit(abs(bars), "native"),
                height = unit(.62, "native"), gp = gpar(fill = fills, col = NA))
      grid.text(sprintf("%+.3f", mean_delta), x = .99, y = unit(1, "native"), just = "right",
                gp = gpar(col = direction_color(mean_delta), fontsize = if (with_counts) 7 else 8.3, fontface = "bold"))
      grid.xaxis(at = ticks, label = tick_labels, edits = axis_edits,
                 gp = gpar(col = ink, fontsize = if (with_counts) 7 else 7.3, lwd = .6))
      popViewport()
      if (is_hr) {
        pushViewport(viewport(layout.pos.row = 4, layout.pos.col = column))
        grid.text(p_labels[[i]], x = .5, y = unit(.31, "npc") - unit(.7, "bigpts"), gp = row_text)
        popViewport()
      }
    }
    pushViewport(viewport(layout.pos.row = 4, layout.pos.col = 2))
    key_y <- if (is_hr) .67 else .39
    grid.rect(x = 0, y = key_y, width = unit(2.4, "mm"), height = unit(1.7, "mm"), just = "left",
              gp = gpar(fill = gray, col = NA))
    both_label <- switch(metric, hr = "Both HRs < 1", auc = "Both TD-AUCs < 0.50", cindex = "Both C-indices < 0.50")
    grid.text(both_label, x = unit(3.2, "mm"), y = key_y, just = "left", gp = gpar(col = ink, fontsize = 7))
    if (is_hr) {
      grid.text("Continuous risk scores", x = 0, y = .31, just = "left", gp = column_text)
    } else {
      fold_label <- if (metric == "cindex") "Five test folds per cancer" else "(x/5) eligible test folds"
      grid.text(fold_label, x = 0, y = .16, just = "left", gp = gpar(col = ink, fontsize = 7))
    }
    popViewport()
    if (!is_hr) {
      pushViewport(viewport(layout.pos.row = 4, layout.pos.col = 3:9))
      axis_title <- switch(metric, auc = bquote(Delta ~ .(metric_label)), cindex = paste("Δ", metric_label))
      grid.text(axis_title, y = .39, gp = gpar(col = ink, fontsize = if (with_counts) 8.5 else 8.4))
      explanation <- switch(metric, auc = "FoundationDX – comparator", cindex = "FoundationDX − comparator")
      grid.text(explanation, y = .16, gp = gpar(col = ink, fontsize = 7))
      popViewport()
    }
    popViewport()
  }, finally = grDevices::dev.off())
  if (is_hr) main_letter(staged, "E")
  if (!file.rename(staged, pdf)) stop("Could not publish ", pdf, call. = FALSE)
}

run_tcga_figure <- function(panel, write_supplement = NULL) {
  args <- commandArgs(trailingOnly = TRUE)
  if (identical(args, "--help")) {
    cat(sprintf("Usage: Rscript %s.R [--check]\nUse --check to print the fold audit and cancer scores.\n", panel))
    return(invisible(NULL))
  }
  if (length(args) && !identical(args, "--check")) stop("Expected --check or no arguments.", call. = FALSE)
  script_arg <- grep("^--file=", commandArgs(), value = TRUE)
  script_dir <- dirname(normalizePath(sub("^--file=", "", script_arg), mustWork = TRUE))
  figure_root <- dirname(script_dir)
  source(file.path(script_dir, "plot_tables.R"), local = TRUE)
  # The original 2c_* and supp4_* tables are also used by other consumers.
  ids <- if (panel == "2e") c(hr = "2e_hr", continuous = "2e_continuous") else c(auc = "2c", cindex = "supp4")
  if (figure_mode == "redraw") {
    data <- lapply(ids, function(id) {
      tables <- if (id == "2e_continuous") "scores" else c("axes", "folds", "pairs")
      setNames(lapply(tables, function(name) read_table(id, name)), tables)
    })
  } else {
    data <- prepare_tcga_panels(figure_root, panel)
  }
  if (identical(args, "--check")) {
    for (page in data) for (table in page) print(table, row.names = FALSE)
  } else if (figure_mode == "prepare") {
    for (metric in names(ids)) {
      for (name in names(data[[metric]])) save_table(ids[[metric]], name, data[[metric]][[name]])
    }
  } else {
    output <- file.path(pdf_dir, paste0(panel, ".pdf"))
    if (panel == "2e") {
      write_tcga_panel(output, "hr", data$hr$axes, data$hr$folds, data$hr$pairs, data$continuous$scores)
    } else {
      write_supplement(output, data)
    }
    cat("Wrote", output, "\n")
  }
}

if (sys.nframe() == 0L) run_tcga_figure("2e")
