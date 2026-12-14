#!/usr/bin/env Rscript

script_arg <- grep("^--file=", commandArgs(), value = TRUE)
script_file <- normalizePath(sub("^--file=", "", script_arg), mustWork = TRUE)
figure_root <- dirname(dirname(script_file))
source(file.path(dirname(script_file), "4e.R"), local = TRUE)
source(file.path(dirname(script_file), "survival_transfer.R"), local = TRUE)
source(file.path(dirname(script_file), "plot_tables.R"), local = TRUE)

ablation_arms <- rbind(
  figure_4b_arms[1L, ],
  data.frame(
    model = c("mean_pooling", "max_pooling", "epoch0", "random_projection"),
    saved_model = c("m1000_step558000_mean", "m1000_step558000_max",
                    "m1000_epoch0_bilinear", "random_projection_bilinear"),
    family = c(rep("m1000", 3L), "random_projection"),
    route = "direct",
    correction = "none",
    setting = 2:5,
    label = c("Mean pooling", "Max pooling", "Untrained encoder + bilinear",
              "Fixed 128D random projection + bilinear"),
    prediction_root = c(rep(".", 3L), "reports/random_projection")
  )
)
delta_columns <- paste0("delta_", ablation_arms$model[-1L])
designs <- list(external = evaluate_cohorts, lodo = evaluate_lodo_cohorts)
design_labels <- c(external = "TCGA-trained external validation",
                   lodo = "Leave-one-dataset-out validation")
metric_labels <- c(auc = "Time-dependent AUC", cindex = "Harrell’s C-index")
pages <- data.frame(design = rep(names(designs), each = length(metric_labels)),
                    metric = rep(names(metric_labels), times = length(designs)))

prepare_ablation <- function(design, metric) {
  survival_root <- file.path(dirname(figure_root), "survival_complete")
  cohorts <- designs[[design]](survival_root, ablation_arms, read_predictions, evaluate_set,
                               minimum_auc_support, metric)
  cohorts$label <- unname(cohort_labels[cohorts$cohort])
  if (anyNA(cohorts$label)) stop("Missing publication label for a ", design, " cohort.", call. = FALSE)
  cohorts[delta_columns] <- lapply(ablation_arms$model[-1L], function(model) {
    cohorts$m1000 - cohorts[[model]]
  })
  cohorts
}

draw_ablation <- function(cohorts, design, metric, limits) {
  cohorts$cancer <- factor(cohorts$cancer, levels = unique(cohorts$cancer))
  means <- summarize_cancers(cohorts, ablation_arms$model, delta_columns)
  rows <- cohort_rows(cohorts, means, delta_columns)
  comparators <- ablation_arms$model[-1L]
  pooling <- comparators[1:2]
  headings <- c("Pooling\nSame checkpoint", "Untrained encoder\nEpoch 0 + bilinear",
                "Random projection\nFixed 128D + bilinear")
  columns <- setNames(factor(headings[c(1L, 1L, 2L, 3L)], levels = headings), comparators)
  colors <- setNames(c("#593B5E", "#A45124", "#216D80", "#216D80"), comparators)
  shapes <- setNames(c(21L, 24L, 21L, 21L), comparators)
  sizes <- setNames(c(1.75, 2.45, 2.2, 2.2), comparators)
  # Put the smaller mean-pooling circle over the rim of the max-pooling triangle at ties.
  order <- comparators[c(2L, 1L, 3L, 4L)]
  points <- do.call(rbind, lapply(order, function(model) {
    transform(rows, comparator = model, comparison = columns[[model]],
              delta = rows[[paste0("delta_", model)]], size = sizes[[model]] * ifelse(is_mean, 1.4, 1))
  }))
  y_labels <- as.expression(Map(function(label, is_mean) {
    if (is_mean) bquote(bold(.(label))) else label
  }, rows$label, rows$is_mean))
  legend_labels <- ablation_arms$label[match(pooling, ablation_arms$model)]
  ticks <- sort(unique(round(c(limits, scales::breaks_width(0.2)(limits)), 1)))
  ink <- "#24323C"

  ggplot(points, aes(delta, y)) +
    geom_rect(data = rows[rows$is_mean, ], inherit.aes = FALSE,
              aes(ymin = y - 0.44, ymax = y + 0.44), xmin = -Inf, xmax = Inf, fill = "#D4E6EE") +
    geom_vline(xintercept = 0, linetype = "dashed", colour = "#657681", linewidth = 0.4) +
    geom_point(data = points[!points$is_mean, ], aes(colour = comparator, shape = comparator, size = size),
               fill = "white", stroke = 0.65) +
    geom_point(data = points[points$is_mean, ],
               aes(colour = comparator, shape = comparator, fill = comparator, size = size),
               stroke = 0.65, show.legend = FALSE) +
    facet_grid(rows = vars(cancer), cols = vars(comparison), scales = "free_y", space = "free_y", switch = "y",
               labeller = labeller(cancer = c("Soft tissue sarcoma" = "Soft tissue\nsarcoma",
                                             Breast = "Breast", Colon = "Colon", Melanoma = "Melanoma"))) +
    scale_y_continuous(breaks = rows$y, labels = y_labels, expand = expansion(add = 0.52)) +
    scale_x_continuous(breaks = ticks,
                       labels = scales::label_number(accuracy = 0.1, style_positive = "plus",
                                                     style_negative = "minus")) +
    scale_colour_manual(values = colors, breaks = pooling, labels = legend_labels) +
    scale_shape_manual(values = shapes, breaks = pooling, labels = legend_labels) +
    scale_fill_manual(values = colors, guide = "none") +
    scale_size_identity() +
    guides(colour = guide_legend(override.aes = list(size = 2.7))) +
    coord_cartesian(xlim = limits) +
    labs(title = "S14   FoundationDX survival ablations",
         subtitle = paste(design_labels[[design]], metric_labels[[metric]], sep = "  |  "),
         x = "FoundationDX − comparator", y = NULL,
         caption = "FoundationDX and pooling use the encoder at 558,000 updates. Direct inputs without ComBat. Cohort means weight cohorts equally.") +
    theme_minimal(base_size = 10, base_family = "sans") +
    theme(
      text = element_text(colour = ink), axis.text = element_text(colour = ink),
      axis.text.x = element_text(size = 8.4), axis.text.y = element_text(size = 8.7, margin = margin(r = 5)),
      axis.title.x = element_text(margin = margin(t = 8)),
      panel.grid.major.x = element_line(colour = "#E0E5E8", linewidth = 0.35),
      panel.grid.major.y = element_blank(), panel.grid.minor = element_blank(),
      panel.spacing.x = unit(17, "pt"), panel.spacing.y = unit(9, "pt"),
      strip.placement = "outside", strip.text = element_text(face = "bold", size = 9),
      strip.text.y.left = element_text(angle = 0, hjust = 0),
      strip.background = element_rect(fill = "#F3F6F7", colour = NA),
      legend.position = "top", legend.justification = "left", legend.title = element_blank(),
      legend.location = "plot", legend.margin = margin(0, 0, 3, 0), legend.box.spacing = unit(1, "pt"),
      plot.title.position = "plot", plot.title = element_text(face = "bold", size = 16),
      plot.subtitle = element_text(margin = margin(t = 2, b = 4)),
      plot.caption.position = "plot", plot.caption = element_text(hjust = 0, size = 8, margin = margin(t = 8)),
      plot.margin = margin(14, 17, 12, 14)
    )
}

run_supp14 <- function() {
  args <- commandArgs(trailingOnly = TRUE)
  if (identical(args, "--help")) {
    cat("Usage: Rscript supp14.R [--check]\n",
        "Run in r_env. --check prints the matched cohort scores and within-cancer means.\n", sep = "")
    return(invisible(NULL))
  }
  if (length(args) && !identical(args, "--check")) stop("Expected --check or no arguments.", call. = FALSE)

  if (figure_mode == "redraw") {
    tables <- Map(function(design, metric) read_table(paste0("supp14_", design), metric),
                  pages$design, pages$metric)
  } else {
    # timeROC evaluates a formula containing unqualified Surv().
    suppressPackageStartupMessages(library(survival))
    suppressPackageStartupMessages(library(timeROC))
    tables <- Map(prepare_ablation, pages$design, pages$metric)
  }

  if (identical(args, "--check") || figure_mode == "prepare") {
    for (i in seq_len(nrow(pages))) {
      page <- pages[i, ]
      cohorts <- tables[[i]]
      if (identical(args, "--check")) {
        cat(design_labels[[page$design]], metric_labels[[page$metric]], "\n")
        write.csv(cohorts, stdout(), row.names = FALSE)
        cat("Within-cancer means and cohort wins\n")
        write.csv(summarize_cancers(cohorts, ablation_arms$model, delta_columns), stdout(), row.names = FALSE)
      } else {
        save_table(paste0("supp14_", page$design), page$metric, cohorts)
      }
    }
    return(invisible(NULL))
  }

  # Use a common limit for the external and LODO pages of each metric.
  limits <- lapply(split(tables, pages$metric), function(pair) {
    extent <- range(0, unlist(lapply(pair, function(cohorts) cohorts[delta_columns]), use.names = FALSE))
    c(floor(10 * extent[1L]), ceiling(10 * extent[2L])) / 10
  })
  suppressPackageStartupMessages(library(ggplot2))
  plots <- Map(function(cohorts, design, metric) {
    draw_ablation(cohorts, design, metric, limits[[metric]])
  }, tables, pages$design, pages$metric)
  path <- file.path(pdf_dir, "supp14.pdf")
  write_comparison(path, plots, height = 8.5)
  cat("Wrote", path, "with", nrow(tables[[1L]]), "external and", nrow(tables[[3L]]), "LODO cohorts\n")
}

if (sys.nframe() == 0L) run_supp14()
