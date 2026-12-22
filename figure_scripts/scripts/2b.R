#!/usr/bin/env Rscript

checkpoint <- "m1000_128d_best_validation_step558000"
methods <- data.frame(
  model = c(rep("raw_expression", 2L), "autoencoder_archs4", "bulkrnabert_tcga", "bulkformer_tcga",
            rep(checkpoint, 4L)),
  head = c("logreg", "random_forest", rep("native", 3L), "max", "mean", "pma_native",
           "trainable_attention"),
  label = c("Raw-expression logistic regression", "Raw-expression random forest", "ARCHS4 autoencoder",
            "BulkRNABERT", "BulkFormer", "M1000 max pooling", "M1000 mean pooling", "M1000 PMA",
            "M1000 trainable attention"),
  axis_label = c("Raw expr.\nlogistic\nregression", "Raw expr.\nrandom\nforest", "ARCHS4\nautoencoder",
                 "BulkRNA\nBERT", "BulkFormer", "Max\npooling", "Mean\npooling", "PMA",
                 "Trainable\nattention"),
  fill = c("#80B1C8", "#B2CCDA", rep("#C9D6DC", 3L), "#128173", "#CB5529", "#7452A3", "#B27D10")
)
method_key <- function(rows) paste(rows$model, rows$head, sep = "/")

load_scores <- function(summary_path, random_forest_sources) {
  scores <- read.csv(summary_path)
  rf_key <- "raw_expression/random_forest"
  rf_source <- summary_path
  if (!rf_key %in% method_key(scores)) {
    for (path in random_forest_sources[file.exists(random_forest_sources)]) {
      candidate <- read.csv(path)
      rf <- candidate[method_key(candidate) == rf_key, names(scores), drop = FALSE]
      if (nrow(rf)) {
        scores <- rbind(scores, rf)
        rf_source <- path
        break
      }
    }
  }

  scores <- scores[!grepl("bilinear", method_key(scores), ignore.case = TRUE) &
                     scores$head != "dual_pca_logreg", ]
  keys <- method_key(scores)
  expected <- method_key(methods)
  if (!setequal(keys, expected)) {
    stop("Missing or unregistered methods in the mutation summary. Missing: ",
         paste(setdiff(expected, keys), collapse = ", "), ". Other: ",
         paste(setdiff(keys, expected), collapse = ", "), call. = FALSE)
  }
  if (anyDuplicated(scores[c("model", "head", "task_id")]) ||
      any(!is.finite(scores$mean_auprc) | scores$mean_auprc < 0 | scores$mean_auprc > 1)) {
    stop("Invalid task or AUPRC rows in the mutation summary.", call. = FALSE)
  }
  fields <- c("task_id", "cancer", "target", "n_folds", "n_test_total", "n_pos_test_total", "n_neg_test_total")
  roster <- function(rows) {
    rows <- rows[order(rows$task_id), fields]
    rownames(rows) <- NULL
    rows
  }
  reference <- roster(scores[keys == "raw_expression/logreg", ])
  if (anyNA(reference) || !all(reference$n_folds == 5L)) {
    stop("Expected complete five-fold raw-expression logistic regression results.", call. = FALSE)
  }
  for (key in expected) {
    if (!identical(roster(scores[keys == key, ]), reference)) {
      stop("Task identities or fold/test counts differ from logistic regression for ", key, call. = FALSE)
    }
  }

  scores$method <- factor(methods$label[match(keys, expected)], levels = methods$label)
  list(rows = scores, n_tasks = nrow(reference), random_forest_source = rf_source)
}

load_benchmark_scores <- function(figure_root) {
  m1000 <- dirname(figure_root)
  load_scores(file.path(m1000, "mutation_tasks/outputs/results/all_summary_long.csv"), c(
    file.path(m1000, "mutation_tasks/outputs/metrics/raw_expression/summary.csv"),
    file.path(dirname(m1000), "foundationDX_d64/figure2_complete_final/outputs/results/all_summary_long.csv")
  ))
}

draw_panel <- function(data) {
  ink <- "#24323C"
  stopifnot(all(table(data$rows$method) == 100L), all(is.finite(data$rows$mean_auprc)))
  medians <- tapply(data$rows$mean_auprc, data$rows$method, median)
  lr_median <- medians[["Raw-expression logistic regression"]]
  data$rows$method <- factor(data$rows$method, levels = names(sort(medians, decreasing = TRUE)))
  ggplot(data$rows, aes(x = method, y = mean_auprc, fill = method)) +
    geom_boxplot(orientation = "x", width = 0.55, color = ink, linewidth = 0.45,
                 coef = 1.5, outlier.shape = 21, outlier.size = 1.7, outlier.stroke = 0.4) +
    geom_hline(yintercept = lr_median, linewidth = .42, color = "#593B5E", linetype = "dashed") +
    annotate("label", x = 8.5, y = lr_median + .052, label = "LR median", size = 7 / .pt, hjust = .5,
             linewidth = 0, label.padding = grid::unit(.07, "lines"), color = "#593B5E", fontface = "plain") +
    scale_fill_manual(values = setNames(methods$fill, methods$label), guide = "none") +
    scale_x_discrete(labels = setNames(methods$axis_label, methods$label)) +
    scale_y_continuous(limits = c(0, 1), breaks = seq(0, 1, by = 0.2), expand = expansion(add = 0.018)) +
    labs(
      title = "B   TCGA mutation prediction",
      x = NULL, y = "5fold mean AUPRC",
      caption = sprintf("Each box summarizes trapezoidal AUPRC across %d matched cancer–mutation tasks.",
                        data$n_tasks)
    ) +
    theme_minimal(base_family = "sans", base_size = 10) +
    theme(
      text = element_text(color = ink),
      axis.text.y = element_text(color = ink), axis.title.y = element_text(margin = margin(r = 8)),
      axis.text.x = element_text(color = ink, size = 8.3, lineheight = 1, vjust = 1, margin = margin(t = 6)),
      panel.grid.major.x = element_blank(), panel.grid.minor = element_blank(),
      panel.grid.major.y = element_line(color = "#E0E5E8", linewidth = 0.35),
      plot.title.position = "plot", plot.title = element_text(face = "bold", size = 14, margin = margin(b = 12)),
      plot.caption.position = "plot", plot.caption = element_text(hjust = 0, size = 8, margin = margin(t = 11)),
      plot.margin = margin(12, 13, 11, 11)
    )
}

main <- function() {
  args <- commandArgs(trailingOnly = TRUE)
  if (identical(args, "--help")) {
    cat("Usage: Rscript 2b.R [--check]\nRun in r_env. --check reports task and method coverage.\n")
    return(invisible(NULL))
  }
  if (length(args) && !identical(args, "--check")) stop("Expected --check or no arguments.", call. = FALSE)

  script_arg <- grep("^--file=", commandArgs(), value = TRUE)
  script_file <- normalizePath(sub("^--file=", "", script_arg), mustWork = TRUE)
  figure_root <- dirname(dirname(script_file))
  source(file.path(dirname(script_file), "plot_tables.R"), local = TRUE)
  source(file.path(dirname(script_file), "figure_type.R"), local = TRUE)
  suppressPackageStartupMessages(library(ggplot2))
  if (figure_mode == "redraw") {
    rows <- read_table("1g", "scores")
    rows$method <- factor(rows$method, levels = methods$label)
    data <- list(rows = rows, n_tasks = length(unique(rows$task_id)))
  } else {
    data <- load_benchmark_scores(figure_root)
    cat(nlevels(data$rows$method), "boxes across", data$n_tasks, "matched tasks\n")
    cat("Random forest source", data$random_forest_source, "\n")
    if (figure_mode == "prepare") {
      save_table("1g", "scores", data$rows[c("task_id", "method", "mean_auprc")])
      return(invisible(NULL))
    }
    if (identical(args, "--check")) return(invisible(NULL))
  }
  pdf <- file.path(pdf_dir, "2b.pdf")
  staged <- tempfile(".2b-", tmpdir = dirname(pdf), fileext = ".pdf")
  on.exit(unlink(staged))
  ggsave(staged, draw_panel(data) + main_theme(), device = main_device, width = 7.1, height = 4.85, units = "in")
  main_letter(staged, "B")
  if (!file.rename(staged, pdf)) stop("Could not publish ", pdf, call. = FALSE)
  cat("Wrote", pdf, "\n")
}

if (sys.nframe() == 0L) main()
