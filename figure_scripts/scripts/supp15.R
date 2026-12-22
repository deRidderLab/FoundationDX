#!/usr/bin/env Rscript

pair_scores <- function(rows) {
  lr_name <- "Raw-expression logistic regression"
  rf_name <- "Raw-expression random forest"
  baseline <- rows[rows$method %in% c(lr_name, rf_name), c("task_id", "method", "mean_auprc")]
  if (anyNA(baseline) || any(!nzchar(baseline$task_id)) || anyDuplicated(baseline[c("task_id", "method")]) ||
      any(!is.finite(baseline$mean_auprc) | baseline$mean_auprc < 0 | baseline$mean_auprc > 1)) {
    stop("Each task and model must have one finite AUPRC between zero and one.", call. = FALSE)
  }
  cols <- c("task_id", "mean_auprc")
  pairs <- merge(baseline[baseline$method == lr_name, cols], baseline[baseline$method == rf_name, cols],
                 by = "task_id", all = TRUE, suffixes = c("_lr", "_rf"))
  if (nrow(pairs) != 100L || anyNA(pairs)) {
    stop("Expected logistic regression and random forest scores for the same 100 mutation tasks.", call. = FALSE)
  }
  pairs
}

draw_panel <- function(pairs, statistics) {
  ink <- "#24323C"
  ticks <- seq(0, 1, by = 0.2)
  ggplot(pairs, aes(mean_auprc_lr, mean_auprc_rf)) +
    geom_abline(slope = 1, intercept = 0, linetype = "dashed", color = "#7B8991", linewidth = 0.48) +
    geom_point(shape = 21, size = 2.25, stroke = 0.32, fill = "#4B8CB3", color = "#2D6384", alpha = 0.72) +
    annotate("text", x = 0.04, y = 0.965, label = statistics, hjust = 0, vjust = 1,
             color = ink, size = 3.4, lineheight = 1.15) +
    scale_x_continuous(limits = c(0, 1), breaks = ticks, expand = expansion(0)) +
    scale_y_continuous(limits = c(0, 1), breaks = ticks, expand = expansion(0)) +
    coord_fixed() +
    labs(title = "TCGA mutation prediction from raw expression",
         subtitle = "Five-fold mean trapezoidal AUPRC for each cancer–mutation task",
         x = "Logistic regression mean AUPRC", y = "Random forest mean AUPRC") +
    theme_minimal(base_family = "sans", base_size = 10) +
    theme(text = element_text(color = ink), axis.text = element_text(color = ink),
          axis.title.x = element_text(margin = margin(t = 7)), axis.title.y = element_text(margin = margin(r = 7)),
          panel.grid.minor = element_blank(), panel.grid.major = element_line(color = "#E0E5E8", linewidth = 0.35),
          plot.title.position = "plot", plot.title = element_text(face = "bold", size = 14),
          plot.subtitle = element_text(size = 9, margin = margin(t = 3, b = 9)),
          plot.margin = margin(12, 14, 11, 12))
}

main <- function() {
  args <- commandArgs(trailingOnly = TRUE)
  if (identical(args, "--help")) {
    cat("Usage: Rscript supp15.R [--check]\n--check reports the paired task count and correlations.\n")
    return(invisible(NULL))
  }
  if (length(args) && !identical(args, "--check")) stop("Expected --check or no arguments.", call. = FALSE)
  path_arg <- grep("^--file=", commandArgs(), value = TRUE)
  script_dir <- dirname(normalizePath(sub("^--file=", "", path_arg), mustWork = TRUE))
  figure_root <- dirname(script_dir)
  source(file.path(script_dir, "plot_tables.R"), local = TRUE)
  if (figure_mode == "prepare") {
    # Both panels publish the same file, including the other methods displayed in Figure 2B.
    boxplot_panel <- new.env(parent = environment())
    sys.source(file.path(script_dir, "2b.R"), envir = boxplot_panel)
    rows <- boxplot_panel$load_benchmark_scores(figure_root)$rows[c("task_id", "method", "mean_auprc")]
  } else {
    rows <- read_table("1g", "scores")
  }
  pairs <- pair_scores(rows)
  pearson <- cor(pairs$mean_auprc_lr, pairs$mean_auprc_rf, method = "pearson")
  spearman <- cor(pairs$mean_auprc_lr, pairs$mean_auprc_rf, method = "spearman")
  if (!all(is.finite(c(pearson, spearman)))) stop("Both models need varying task scores.", call. = FALSE)
  statistics <- sprintf("Pearson r = %.3f\nSpearman ρ = %.3f\nn = %d tasks", pearson, spearman, nrow(pairs))
  cat(statistics, "\n")
  if (figure_mode == "prepare") {
    save_table("1g", "scores", rows)
    return(invisible(NULL))
  }
  if (identical(args, "--check")) return(invisible(NULL))
  suppressPackageStartupMessages(library(ggplot2))
  output <- file.path(pdf_dir, "supp15.pdf")
  staged <- tempfile(".supp15-", tmpdir = pdf_dir, fileext = ".pdf")
  on.exit(unlink(staged))
  ggsave(staged, draw_panel(pairs, statistics), device = grDevices::cairo_pdf, width = 5.3, height = 5.65, units = "in")
  if (!file.rename(staged, output)) stop("Could not publish ", output, call. = FALSE)
  cat("Wrote", output, "\n")
}

if (sys.nframe() == 0L) main()
