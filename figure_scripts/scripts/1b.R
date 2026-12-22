#!/usr/bin/env Rscript

script_file <- normalizePath(sub("^--file=", "", grep("^--file=", commandArgs(), value = TRUE)))
figure_root <- dirname(dirname(script_file))
source(file.path(dirname(script_file), "figure_type.R"), local = TRUE)
source(file.path(dirname(script_file), "survival_transfer.R"), local = TRUE)
source(file.path(dirname(script_file), "plot_tables.R"), local = TRUE)

models <- c(Coxnet = "raw_coxnet_fixed", BulkRNABERT = "bulkrnabert_mlp_cox", BulkFormer = "bulkformer_mean_cox")
cancers <- data.frame(label = c("Colon", "Soft tissue\nsarcoma", "Melanoma"),
                      tcga = c("COAD", "SARC", "SKCM"), task = c("colon", "soft_tissue_sarcoma", "melanoma"))

prepare_panel <- function(metric) {
  if (metric == "auc") {
    suppressPackageStartupMessages(library(survival))
    suppressPackageStartupMessages(library(timeROC))
  }
  root <- file.path(dirname(figure_root), "survival_complete")
  tasks <- jsonlite::fromJSON(file.path(root, "runs/tcga-external-v1/config/tcga_external.json"),
                              simplifyVector = FALSE)$tasks
  cohorts <- setNames(lapply(tasks, function(t) unlist(t$external_datasets, use.names = FALSE)),
                      vapply(tasks, function(t) t$task, character(1)))
  external_dirs <- list(colon = c("colon/results", "colon/combat_transductive/results"),
                        soft_tissue_sarcoma = "soft_tissue_sarcoma_oneModel/results",
                        melanoma = "melanoma_oneModel/results")

  read_models <- function(directory, saved_models) {
    fields <- c("sample_id", "patient_id", "time", "event", "endpoint", "time_unit", "cohort", "task",
                "branch", "risk", "fold", "model", "route", "correction", "source_job_id")
    encoders <- read_predictions(file.path(root, directory, "predictions.csv.gz"),
                                 c("bulkrnabert", "bulkformer"), intersect(saved_models, models[-1]))
    rows <- encoders[fields]
    # The fixed-Coxnet release stores both colon corrections together under colon/results.
    if (directory != "colon/combat_transductive/results") {
      coxnet <- read_predictions(file.path(root, "reports/coxnet_fixed", directory, "predictions.csv.gz"),
                                 "penalized_cox", models[["Coxnet"]])
      rows <- rbind(rows, coxnet[fields])
    }
    rows[rows$route == "native_source_coordinate", , drop = FALSE]
  }

  keys <- data.frame(model = names(models), saved_model = unname(models), correction = "none", setting = 1L)
  external <- rbind(transform(keys, setting = 2L), transform(keys, correction = "combat_transductive", setting = 3L))
  do.call(rbind, lapply(seq_len(nrow(cancers)), function(i) {
    cancer <- cancers[i, ]
    evaluate_cancer(cancer, read_models, keys, external, external_dirs[[cancer$task]], cohorts[[cancer$task]],
                    metric = metric)
  }))
}

panel_means <- function(audit, metric) {
  expected <- matrix(c(5L, 5L, 5L, 4L, 6L, 7L, 4L, 6L, 7L), nrow = 3L)
  scores <- audit[[metric]]
  if (is.null(scores) || anyNA(audit) || any(audit$status != "ok") ||
      any(!is.finite(scores) | scores < 0 | scores > 1) ||
      anyDuplicated(audit[c("cancer", "setting", "model", "test_set")]) ||
      !setequal(audit$cancer, cancers$label) || !setequal(audit$setting, 1:3) ||
      !setequal(audit$model, names(models))) stop("Unexpected held-out ", metric, " scores.")
  if (metric == "auc" && any(audit$cases < minimum_auc_support | audit$controls < minimum_auc_support)) {
    stop("Insufficient cases or controls at the held-out horizon.")
  }
  if (metric == "cindex" && any(audit$comparable_pairs <= 0)) stop("Missing comparable survival pairs.")
  for (model in names(models)) {
    rows <- audit[audit$model == model, ]
    counts <- table(factor(rows$cancer, levels = cancers$label), factor(rows$setting, levels = 1:3))
    if (any(counts != expected)) stop("Incomplete fold or cohort coverage for ", model)
  }
  aggregate(audit[metric], by = audit[c("cancer", "setting", "model")], FUN = mean)
}

draw_page <- function(audit, means, metric, panel_label) {
  ink <- "#24323C"
  backgrounds <- c("#EAE2F0", "#F5F3EF", "#F5F3EF")
  headings <- c("TCGA 5-fold CV", "External without ComBat", "External (ComBat)")
  left <- 29.5
  gap <- 1.8
  width <- (181.5 - left - 2 * gap) / 3
  group_left <- left + (0:2) * (width + gap)
  group_right <- group_left + width
  slot <- width / 3
  centers <- rep(group_left, each = 3L) + rep((seq_len(3L) - 0.5) * slot, times = 3L)
  columns <- expand.grid(model = names(models), setting = 1:3, stringsAsFactors = FALSE)
  column_key <- paste(columns$model, columns$setting)
  audit$x <- centers[match(paste(audit$model, audit$setting), column_key)]
  means$x <- centers[match(paste(means$model, means$setting), column_key)]

  scores <- audit[[metric]]
  score_floor <- max(0, min(0.4, floor(100 * (min(scores) - 0.015)) / 100))
  score_top <- min(1, max(0.6, ceiling(10 * (max(scores) + 0.015)) / 10))
  ticks <- seq(ceiling(10 * score_floor) / 10, score_top, by = 0.1)

  par(mar = rep(0, 4), xaxs = "i", yaxs = "i", fg = ink, col = ink)
  plot.new()
  # Page coordinates in mm, measured from the top left.
  plot.window(xlim = c(0, 182), ylim = c(85, 0))
  main <- panel_label == "B"
  text(0.7, 2.8, panel_label, adj = 0, cex = if (main) 1.2 else 1.30, font = if (main) 1 else 2)
  title_x <- max(7, 0.7 + strwidth(panel_label, cex = if (main) 1.2 else 1.30, font = if (main) 1 else 2) + 2.1)
  text(title_x, 2.8, "Survival prediction across cohorts", adj = 0, cex = if (main) .94 else 1.04, font = 2)
  metric_label <- if (metric == "auc") "TD-AUC" else "Harrell’s C-index"
  text(left - 1.6, 14.8, metric_label, adj = 1, cex = if (main) .70 else 0.78, font = if (main) 1 else 2)
  rect(group_left, 7.1, group_right, 17.5, col = backgrounds, border = NA)
  text(group_left + width / 2, 9.15, headings, cex = if (main) .70 else 0.88, font = 2)
  text(centers, 14.25, rep(c("Coxnet", "BulkRNA\nBERT", "BulkFormer"), times = 3L), cex = if (main) .70 else 0.73)

  for (i in seq_len(nrow(cancers))) {
    cancer <- cancers$label[i]
    top <- 19.65 + (i - 1L) * 22.05
    bottom <- top + 15.1
    at_score <- function(value) bottom - (value - score_floor) / (score_top - score_floor) * (bottom - top)
    text(0.7, (top + bottom) / 2, cancer, adj = 0, cex = if (main) .94 else 0.85, font = 2)
    text(left - 1.6, at_score(ticks), sprintf("%.1f", ticks), adj = 1, cex = 0.70)
    text(left - 1.6, bottom + 2.9, "Mean", adj = 1, cex = if (main) .70 else 0.76, font = 2)
    rect(group_left, top, group_right, bottom, col = backgrounds, border = NA)
    for (x in group_left) {
      segments(x, at_score(ticks), x + width, at_score(ticks), col = "#D3D0D2", lwd = 0.55)
      segments(x, at_score(0.5), x + width, at_score(0.5), col = "#85818A", lty = "dashed", lwd = 0.65)
    }
    bars <- means[means$cancer == cancer, ]
    rect(bars$x - 0.27 * slot, bottom, bars$x + 0.27 * slot, at_score(bars[[metric]]), col = "#593B5E", border = NA)
    dots <- audit[audit$cancer == cancer, ]
    points(dots$x, at_score(dots[[metric]]), pch = 21, bg = "white", col = "#333333", cex = 0.76, lwd = 0.7)
    text(bars$x, bottom + 2.9, sprintf("%.4f", bars[[metric]]), cex = if (main) .70 else 0.78, font = if (main) 1 else 2)
  }
}

draw_panel <- function(path, audit, means, metric, panel_label) {
  staged <- tempfile(".transfer-", tmpdir = dirname(path), fileext = ".pdf")
  on.exit(unlink(staged))
  if (panel_label == "B") main_device(staged, 182 / 25.4, 85 / 25.4, pointsize = 10) else
    grDevices::cairo_pdf(staged, width = 182 / 25.4, height = 85 / 25.4, pointsize = 10, family = "DejaVu Sans")
  tryCatch(draw_page(audit, means, metric, panel_label), finally = grDevices::dev.off())
  if (panel_label == "B") main_letter(staged, "B")
  if (!file.rename(staged, path)) stop("Could not publish ", path)
}

run_transfer_comparison <- function(panel, metric, panel_label) {
  args <- commandArgs(trailingOnly = TRUE)
  if (identical(args, "--help")) {
    cat(sprintf("Usage: Rscript %s.R [--check]\n", panel),
        "Use --check to score the saved predictions and print the 27 means.\n", sep = "")
    return(invisible(NULL))
  }
  if (length(args) && !identical(args, "--check")) stop("Expected --check or no arguments.")
  audit <- if (figure_mode == "redraw") read_table(panel, "audit") else prepare_panel(metric)
  means <- panel_means(audit, metric)
  if (identical(args, "--check")) {
    print(means, row.names = FALSE, digits = 8)
  } else if (figure_mode == "prepare") {
    save_table(panel, "audit", audit)
  } else {
    path <- file.path(pdf_dir, paste0(panel, ".pdf"))
    draw_panel(path, audit, means, metric, panel_label)
    cat("Wrote", path, "\n")
  }
}

if (sys.nframe() == 0L) run_transfer_comparison("1b", "auc", "B")
