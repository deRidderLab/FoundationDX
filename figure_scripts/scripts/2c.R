#!/usr/bin/env Rscript

# Direct TCGA PFS benchmark. Each fold supplies one test horizon for all five models.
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

read_tcga_benchmark <- function(survival_root, selected_models, bilinear_epoch, read_predictions, checked_prediction_file) {
  release <- jsonlite::fromJSON(file.path(survival_root, "provenance/current_results.json"))
  schemas <- c("m1000_current_survival_results_v1", "m1000_current_survival_results_v2")
  if (!identical(release$status, "complete") || !isTRUE(release$schema %in% schemas)) {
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

tcga_cancer_means <- function(folds) {
  eligible <- folds[folds$status == "ok", , drop = FALSE]
  scores <- tapply(eligible$auc, list(eligible$cancer, eligible$source_model), mean)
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
  for (i in seq_len(nrow(tcga_models))) pairs[[tcga_models$column[i]]] <- unname(scores[, tcga_models$id[i]])
  pairs
}

prepare_tcga_panel <- function(figure_root) {
  source(file.path(figure_root, "scripts", "survival_transfer.R"), local = TRUE)
  source(file.path(figure_root, "scripts", "tcga_fold_scores.R"), local = TRUE)
  suppressPackageStartupMessages({library(survival); library(timeROC)})
  survival_root <- file.path(dirname(figure_root), "survival_complete")
  predictions <- read_tcga_benchmark(survival_root, tcga_models, head_epoch, read_predictions, checked_prediction_file)
  # evaluate_set checks sample and patient identifiers, outcomes and folds
  # against the same FoundationDX reference before choosing the common horizon.
  skcm <- predictions[predictions$cohort == "TCGA_SKCM" & predictions$model == tcga_models$id[1L], ]
  if (nrow(skcm) != 454L || sum(skcm$event) != 322L) stop("Expected the expanded SKCM cohort.")
  folds <- evaluate_tcga_folds(predictions, evaluate_set, tcga_models)
  list(folds = folds, pairs = tcga_cancer_means(folds),
       axes = data.frame(minimum = -0.21, maximum = 0.21, head_epoch = head_epoch, tick_limit = 0.20))
}

write_tcga_panel <- function(pdf, pairs, axes) {
  suppressPackageStartupMessages(library(grid))
  rows <- pairs[order(-pairs$bilinear_auc, pairs$cancer, method = "radix"), ]
  comparators <- tcga_models[-1L, ]
  limits <- c(axes$minimum, axes$maximum)
  tick_limit <- axes[["tick_limit"]] %||% axes$maximum
  differences <- rows$bilinear_auc - as.matrix(rows[comparators$column])
  if (nrow(rows) != 25L || anyDuplicated(rows$cancer) || nrow(axes) != 1L || axes$head_epoch != head_epoch ||
      limits[1] >= 0 || limits[1] != -limits[2] ||
      !is.finite(tick_limit) || tick_limit <= 0 || tick_limit > limits[2] ||
      any(!is.finite(differences) | differences < limits[1] | differences > limits[2])) {
    stop("Unexpected Figure 2c inputs or differences outside the common axis.", call. = FALSE)
  }

  staged <- tempfile(".2c-", tmpdir = dirname(pdf), fileext = ".pdf")
  on.exit(unlink(staged))
  # Millimetres at the final A4 print size. Columns 3, 5, 7 and 9 contain bars.
  widths <- c(0.6, 32, 32, 5.5, 32, 5.5, 32, 5.5, 32, 4.9)
  heights <- c(7.5, 8, 82.5, 14)
  grDevices::cairo_pdf(staged, width = sum(widths) / 25.4, height = sum(heights) / 25.4,
                       family = "DejaVu Sans")
  tryCatch({
    grid.newpage()
    pushViewport(viewport(layout = grid.layout(length(heights), length(widths),
                                              widths = unit(widths, "mm"), heights = unit(heights, "mm"))))
    ink <- "#24323C"
    aubergine <- "#593B5E"
    gray <- "#A3A3AA"
    row_text <- gpar(col = ink, fontsize = 8.3)
    mean_text <- gpar(col = aubergine, fontsize = 8.3, fontface = "bold")
    column_text <- gpar(col = ink, fontsize = 8.3, fontface = "bold")
    pushViewport(viewport(layout.pos.row = 1, layout.pos.col = 2:9))
    grid.text("c", x = 0, y = 0.58, just = "left", gp = gpar(col = ink, fontsize = 13, fontface = "bold"))
    grid.text("Progression-free survival across TCGA cancers", x = unit(5.8, "mm"), y = 0.58,
              just = "left", gp = gpar(col = ink, fontsize = 10.4, fontface = "bold"))
    popViewport()
    n <- nrow(rows)
    y <- rev(seq_len(n)) + 1L
    row_limits <- c(0.5, n + 1.5)
    pushViewport(viewport(layout.pos.row = 3, layout.pos.col = 2:9, yscale = row_limits))
    grid.rect(y = unit(y[seq.int(2L, n, by = 2L)], "native"), height = unit(1, "native"),
              gp = gpar(fill = "#F7F6F8", col = NA))
    grid.rect(y = unit(1, "native"), height = unit(1, "native"), gp = gpar(fill = "#EAE2F0", col = NA))
    popViewport()
    pushViewport(viewport(layout.pos.row = 2, layout.pos.col = 2))
    score_x <- .85
    model_y <- .78
    label_y <- .32
    grid.text("FoundationDX", x = score_x, y = model_y, gp = column_text)
    grid.text("Cancer", x = 0, y = label_y, just = "left", gp = column_text)
    grid.text("TD-AUC", x = score_x, y = label_y, gp = column_text)
    popViewport()
    pushViewport(viewport(layout.pos.row = 3, layout.pos.col = 2, yscale = row_limits))
    grid.text(rows$label, x = 0, y = unit(y, "native"), just = "left", gp = row_text)
    grid.text(sprintf("%.2f", rows$bilinear_auc), x = score_x, y = unit(y, "native"), just = "centre", gp = row_text)
    grid.text(sprintf("Mean across %d", n), x = 0, y = unit(1, "native"), just = "left", gp = mean_text)
    popViewport()

    ticks <- c(-tick_limit, 0, tick_limit)
    tick_labels <- scales::label_number(accuracy = .01, style_positive = "plus", style_negative = "minus")(ticks)
    tick_labels[2L] <- "0"
    # Move the end labels inward so adjacent axes fit in the smaller gaps.
    label_x <- unit(ticks, "native") + unit(c(1.3, 0, -1.3), "mm")
    axis_edits <- gEditList(gEdit("labels", x = label_x))
    headings <- sub("^M1000 mean pooling$", "Mean pooling", comparators$label)
    for (i in seq_len(nrow(comparators))) {
      column <- 2L * i + 1L
      pushViewport(viewport(layout.pos.row = 2, layout.pos.col = column))
      grid.text(headings[i], y = model_y, gp = column_text)
      popViewport()
      pushViewport(viewport(layout.pos.row = 3, layout.pos.col = column, xscale = limits, yscale = row_limits))
      guides <- unit(c(-tick_limit, tick_limit) / 2, "native")
      grid.segments(x0 = guides, x1 = guides, y0 = 0, y1 = 1, gp = gpar(col = "#DDD9E0", lwd = .5))
      grid.segments(x0 = unit(0, "native"), x1 = unit(0, "native"), y0 = 0, y1 = 1,
                    gp = gpar(col = "#625D67", lwd = .7))
      delta <- differences[, i]
      mean_delta <- mean(delta)
      bars <- c(delta, mean_delta)
      both_below <- rows$bilinear_auc < .5 & rows[[comparators$column[i]]] < .5
      grid.rect(x = unit(bars / 2, "native"), y = unit(c(y, 1), "native"), width = unit(abs(bars), "native"),
                height = unit(.62, "native"), gp = gpar(fill = c(ifelse(both_below, gray, aubergine), aubergine), col = NA))
      grid.text(sprintf("%+.3f", mean_delta), x = .99, y = unit(1, "native"), just = "right", gp = mean_text)
      grid.xaxis(at = ticks, label = tick_labels, edits = axis_edits,
                 gp = gpar(col = ink, fontsize = 7.3, lwd = .6))
      popViewport()
    }
    pushViewport(viewport(layout.pos.row = 4, layout.pos.col = 2))
    grid.rect(x = 0, y = .39, width = unit(2.4, "mm"), height = unit(1.7, "mm"), just = "left",
              gp = gpar(fill = gray, col = NA))
    grid.text("Both TD-AUCs < 0.50", x = unit(3.2, "mm"), y = .39, just = "left", gp = gpar(col = ink, fontsize = 7))
    grid.text("(x/5) eligible test folds", x = 0, y = .16, just = "left", gp = gpar(col = ink, fontsize = 7))
    popViewport()
    pushViewport(viewport(layout.pos.row = 4, layout.pos.col = 3:9))
    grid.text("Δ TD-AUC", y = .39, gp = gpar(col = ink, fontsize = 8.4))
    grid.text("FoundationDX − comparator", y = .16, gp = gpar(col = ink, fontsize = 7))
    popViewport(2)
  }, finally = grDevices::dev.off())
  if (!file.rename(staged, pdf)) stop("Could not publish ", pdf, call. = FALSE)
}

main <- function() {
  args <- commandArgs(trailingOnly = TRUE)
  if (identical(args, "--help")) {
    cat("Usage: Rscript 2c.R [--check]\nUse --check to print the matched fold and cancer scores.\n")
    return(invisible(NULL))
  }
  if (length(args) && !identical(args, "--check")) stop("Expected --check or no arguments.", call. = FALSE)
  script_arg <- grep("^--file=", commandArgs(), value = TRUE)
  script_dir <- dirname(normalizePath(sub("^--file=", "", script_arg), mustWork = TRUE))
  figure_root <- dirname(script_dir)
  source(file.path(script_dir, "plot_tables.R"), local = TRUE)
  if (figure_mode == "redraw") {
    data <- list(pairs = read_table("2c", "pairs"), axes = read_table("2c", "axes"))
  } else {
    data <- prepare_tcga_panel(figure_root)
  }
  if (identical(args, "--check")) {
    if (!is.null(data$folds)) print(data$folds, row.names = FALSE)
    print(data$pairs, row.names = FALSE)
  } else if (figure_mode == "prepare") {
    for (name in names(data)) save_table("2c", name, data[[name]])
  } else {
    output <- file.path(pdf_dir, "2c.pdf")
    write_tcga_panel(output, data$pairs, data$axes)
    cat("Wrote", output, "\n")
  }
}

if (sys.nframe() == 0L) main()
