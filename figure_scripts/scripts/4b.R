#!/usr/bin/env Rscript

cancers <- data.frame(
  label = c("Breast", "Colon", "Soft tissue sarcoma", "Melanoma"),
  task = c("breast", "colon", "soft_tissue_sarcoma", "melanoma"),
  directory = c("breast", "colon", "soft_tissue_sarcoma_oneModel", "melanoma_oneModel"),
  combat_subdirectory = c("combat_transductive", "combat_transductive", ".", ".")
)

figure_4b_arms <- data.frame(
  model = c("m1000", "coxnet_none", "coxnet_combat"),
  saved_model = c("m1000_step558000_bilinear", rep("raw_coxnet_fixed", 2L)),
  family = c("m1000", rep("penalized_cox", 2L)),
  route = c("direct", rep("native_source_coordinate", 2L)),
  correction = c("none", "none", "combat_transductive"),
  setting = 1:3,
  label = c("FoundationDX (no ComBat)", "Coxnet (no ComBat)", "Coxnet (ComBat)"),
  prediction_root = c(".", rep("reports/coxnet_fixed", 2L))
)

encoder_comparison_arms <- function(family, saved_model, label) {
  rbind(
    figure_4b_arms[1L, ],
    data.frame(
      model = paste0(family, c("_none", "_combat")),
      saved_model = saved_model,
      family = family,
      route = "native_source_coordinate",
      correction = c("none", "combat_transductive"),
      setting = 2:3,
      label = paste0(label, c(" (no ComBat)", " (ComBat)")),
      prediction_root = "."
    )
  )
}

cohort_labels <- c(
  METABRIC = "METABRIC",
  SCANB_GSE96058 = "SCAN-B",
  GSE14333 = "Jorissen 2009",
  GSE33113 = "de Sousa e Melo 2011",
  GSE39582 = "Marisa 2013",
  SILU = "Roelands 2023",
  GSE21050 = "Chibon 2010",
  GSE271517 = "Chen 2024",
  GSE30929 = "Gobble 2011",
  GSE40018 = "Lagarde 2013 (GSE40018)",
  GSE40021 = "Lagarde 2013 (GSE40021)",
  GSE72545 = "Okada 2016",
  liu_2019_pd1 = "Liu 2019",
  farshidfar_2022_gse190113 = "Farshidfar 2022",
  jayawardana_2015_gse54467 = "Jayawardana 2015",
  jonsson_2010_gse22153 = "Jönsson 2010",
  riaz_2017_gse91061 = "Riaz 2017",
  gide_2019_ici = "Gide 2019",
  vanallen_2015_ctla4 = "Van Allen 2015",
  `TCGA-COAD` = "TCGA",
  TCGA_SARC = "TCGA",
  tcga_skcm = "TCGA"
)

# Only these fields enter the matched survival calculation after the source-specific checks.
score_columns <- c("sample_id", "patient_id", "cohort", "endpoint", "time_unit", "time", "event",
                   "fold", "model", "correction", "risk")

read_test_arm <- function(path, arm, design, read_predictions) {
  rows <- read_predictions(path, arm$family, arm$saved_model)
  rows <- rows[which(rows$route == arm$route & rows$correction == arm$correction), ]
  fields <- c("task", "branch", "cohort", "fold", "event", "source_job_id")
  if (anyNA(rows[fields]) || !setequal(rows$cohort, unlist(design$external_datasets)) ||
      nrow(rows) != design$external_samples || sum(rows$event) != design$external_events ||
      any(rows$task != design$task | rows$branch != "external" | rows$fold != 0L) ||
      length(unique(rows$source_job_id)) != 1L ||
      any(!nzchar(rows$source_job_id))) {
    stop("Expected one TCGA-trained fit covering every external cohort for ",
         design$task, " / ", arm$label, call. = FALSE)
  }
  rows[score_columns]
}

evaluate_cohort <- function(predictions, arms, cohort, evaluate_set, minimum_support, metric) {
  scores <- evaluate_set(
    predictions[predictions$cohort == cohort$cohort, ],
    arms, cohort$cancer, cohort$cohort, minimum_support, metric = metric
  )
  values <- scores[[metric]]
  if (any(scores$status != "ok") || any(!is.finite(values) | values < 0 | values > 1)) {
    stop("Missing or invalid matched ", metric, " for ", cohort$cancer, " / ", cohort$cohort, call. = FALSE)
  }
  fields <- c("endpoint", "time_unit", "n_patients", "n_events")
  result <- data.frame(cohort, scores[1L, fields])
  if (metric == "auc") {
    result[c("horizon", "cases", "controls")] <- scores[1L, c("horizon", "cases", "controls")]
    result$target_controls <- max(minimum_support, floor(0.20 * result$n_patients))
    result$control_fraction <- result$controls / result$n_patients
  } else {
    if (length(unique(scores$comparable_pairs)) != 1L) {
      stop("Comparable-pair counts differ within ", cohort$cancer, " / ", cohort$cohort, call. = FALSE)
    }
    result$comparable_pairs <- scores$comparable_pairs[1L]
  }
  result[scores$model] <- as.list(values)
  result
}

evaluate_cohorts <- function(survival_root, arms, read_predictions, evaluate_set, minimum_support, metric) {
  design <- jsonlite::fromJSON(file.path(
    survival_root, "runs/tcga-external-v1/config/tcga_external.json"
  ), simplifyVector = FALSE)$tasks
  names(design) <- vapply(design, function(task) task$task, character(1))
  results <- lapply(seq_len(nrow(cancers)), function(i) {
    cancer <- cancers[i, ]
    task <- design[[cancer$task]]
    if (is.null(task)) stop("Missing TCGA external design for ", cancer$task, call. = FALSE)
    # The breast and colon releases store the ComBat arm in a separate directory.
    correction_subdirectory <- ifelse(
      arms$prediction_root == "." & arms$correction == "combat_transductive",
      cancer$combat_subdirectory, "."
    )
    paths <- file.path(
      survival_root, arms$prediction_root,
      cancer$directory, correction_subdirectory, "results", "predictions.csv.gz"
    )
    predictions <- do.call(rbind, lapply(seq_len(nrow(arms)), function(j) {
      read_test_arm(paths[j], arms[j, ], task, read_predictions)
    }))
    do.call(rbind, lapply(task$external_datasets, function(cohort) {
      target <- data.frame(cancer = cancer$label, training_dataset = task$training_dataset, cohort = cohort)
      evaluate_cohort(predictions, arms, target, evaluate_set, minimum_support, metric)
    }))
  })
  cohorts <- do.call(rbind, results)
  cohorts$cancer <- factor(cohorts$cancer, levels = cancers$label)
  cohorts
}

summarize_cancers <- function(cohorts, model_columns, delta_columns) {
  value_columns <- c(model_columns, delta_columns)
  do.call(rbind, lapply(split(cohorts, cohorts$cancer), function(rows) {
    wins <- lapply(rows[delta_columns], function(delta) sum(delta > 0))
    names(wins) <- sub("^delta_", "wins_", delta_columns)
    data.frame(
      cancer = rows$cancer[1L], label = "Cohort mean", n_cohorts = nrow(rows),
      as.list(colMeans(rows[value_columns])), wins
    )
  }))
}

cohort_rows <- function(cohorts, means, model_columns) {
  columns <- c("cancer", "label", model_columns)
  rows <- do.call(rbind, lapply(levels(cohorts$cancer), function(cancer) {
    cohort_rows <- cohorts[cohorts$cancer == cancer, columns]
    mean_row <- means[means$cancer == cancer, columns]
    rbind(transform(cohort_rows, is_mean = FALSE), transform(mean_row, is_mean = TRUE))
  }))
  rows$y <- rev(seq_len(nrow(rows)))
  rows
}

label_cohort_counts <- function(rows, cohorts) {
  # Match labels within each cancer before attaching the cohort counts.
  key <- function(x) paste(x$cancer, x$label, sep = "/")
  individual <- !rows$is_mean
  indices <- match(key(rows[individual, ]), key(cohorts))
  if (anyDuplicated(key(cohorts)) || anyNA(indices) || anyDuplicated(indices) ||
      length(indices) != nrow(cohorts) || anyNA(cohorts[c("n_patients", "n_events")]) ||
      any(cohorts$n_patients <= 0 | cohorts$n_events < 0 | cohorts$n_events > cohorts$n_patients)) {
    stop("Expected one matched sample and event count per cohort.", call. = FALSE)
  }
  counts <- cohorts[indices, ]
  rows$label[individual] <- sprintf("%s  (%s/%s)", rows$label[individual],
                                    format(counts$n_patients, big.mark = ",", trim = TRUE),
                                    format(counts$n_events, big.mark = ",", trim = TRUE))
  rows
}

draw_absolute <- function(rows, limits, arms, panel, legend_location, title, axis_title) {
  # Nested markers remain distinguishable when scores are close on the same row.
  order <- seq_len(nrow(arms))
  shapes <- setNames(c(21, 24, 15, 23)[order], arms$model)
  sizes <- setNames(c(3.15, 2.5, 1.75, 2.2)[order], arms$model)
  colors <- setNames(c("#216D80", "#62518B", "#AC501E", "#2B7251")[order], arms$model)
  if (startsWith(panel, "supp")) {
    panel_label <- sub("^supp", "S", panel)
  } else {
    panel_label <- toupper(sub("^[0-9]+", "", panel))
  }
  points <- do.call(rbind, lapply(arms$model, function(model) {
    transform(rows, arm = model, value = rows[[model]],
              point_size = sizes[[model]] * ifelse(is_mean, 1.4, 1))
  }))
  labels <- as.expression(Map(function(label, is_mean) {
    if (is_mean) bquote(bold(.(label))) else label
  }, rows$label, rows$is_mean))

  ggplot(points, aes(value, y)) +
    geom_rect(data = rows[rows$is_mean, ], inherit.aes = FALSE,
              aes(ymin = y - 0.43, ymax = y + 0.43), xmin = -Inf, xmax = Inf, fill = "#D4E6EE") +
    geom_line(data = points[!points$is_mean, ], aes(group = y), colour = "#B3BEC5", linewidth = 0.55) +
    geom_line(data = points[points$is_mean, ], aes(group = y), colour = "#647E89", linewidth = 0.85) +
    geom_point(aes(colour = arm, shape = arm, size = point_size), stroke = 0.8) +
    facet_grid(rows = vars(cancer), scales = "free_y", space = "free_y", switch = "y",
               labeller = labeller(cancer = c("Soft tissue sarcoma" = "Soft tissue\nsarcoma",
                                             Breast = "Breast", Colon = "Colon", Melanoma = "Melanoma"))) +
    scale_y_continuous(breaks = rows$y, labels = labels, expand = expansion(add = 0.52)) +
    scale_x_continuous(breaks = seq(0, 1, by = 0.10), labels = scales::label_number(accuracy = 0.1)) +
    scale_colour_manual(values = colors, breaks = arms$model, labels = arms$label) +
    scale_shape_manual(values = shapes, breaks = arms$model, labels = arms$label) +
    scale_size_identity() +
    guides(colour = guide_legend(nrow = if (nrow(arms) == 4L) 2L else NULL,
                                 override.aes = list(size = unname(sizes)))) +
    coord_cartesian(xlim = limits) +
    labs(title = paste0(panel_label, "   ", title), x = axis_title, y = NULL) +
    theme_minimal(base_size = 10, base_family = "sans") +
    theme(
      text = element_text(color = "#24323C"), axis.text = element_text(color = "#24323C"),
      axis.text.y = element_text(size = 8.7, margin = margin(r = 6)),
      axis.title.x = element_text(margin = margin(t = 7)),
      panel.grid.major = element_line(color = "#E0E5E8", linewidth = 0.35),
      panel.grid.minor = element_blank(),
      panel.spacing.y = unit(8, "pt"), panel.grid.major.y = element_blank(),
      strip.text = element_text(face = "bold", size = 10),
      strip.placement = "outside", strip.text.y.left = element_text(angle = 0, hjust = 0),
      strip.background = element_rect(fill = "#F3F6F7", colour = NA),
      legend.position = "top", legend.justification = "left", legend.title = element_blank(),
      legend.location = legend_location,
      legend.margin = margin(1, 0, 4, 0), legend.box.spacing = unit(0, "pt"),
      plot.title.position = "plot", plot.title = element_text(face = "bold", size = 16),
      plot.margin = margin(14, 16, 12, 14)
    )
}

write_comparison <- function(path, plots, height = 9) {
  panel <- tools::file_path_sans_ext(basename(path))
  staged <- tempfile(paste0(".", panel, "-"), tmpdir = dirname(path), fileext = ".pdf")
  on.exit(unlink(staged))
  if (grepl("^4[b-e]$", panel)) {
    script <- normalizePath(sub("^--file=", "", grep("^--file=", commandArgs(), value = TRUE)))
    source(file.path(dirname(script), "figure_type.R"), local = TRUE)
    stopifnot(length(plots) == 1L)
    ggsave(staged, plots[[1L]] + main_theme(), device = main_device, width = 8.15, height = height, units = "in")
    main_letter(staged, toupper(sub("^4", "", panel)))
  } else if (length(plots) == 1L) {
    ggsave(staged, plots[[1L]], device = grDevices::cairo_pdf, width = 8.15, height = height, units = "in")
  } else {
    grDevices::cairo_pdf(staged, width = 8.15, height = height, onefile = TRUE)
    tryCatch(for (plot in plots) print(plot), finally = grDevices::dev.off())
  }
  if (!file.rename(staged, path)) stop("Could not publish ", path, call. = FALSE)
}

run_cohort_panel <- function(panel, arms, comparison_names = arms$model[-1L],
                             legend_location = "plot", evaluate = evaluate_cohorts,
                             cohort_label = "External", title = "External survival prediction performance",
                             height = 9, metrics = "auc") {
  axis_titles <- c(auc = "Time-dependent AUC", cindex = "Harrell’s C-index")
  metrics <- match.arg(metrics, names(axis_titles), several.ok = TRUE)
  page_ids <- if (length(metrics) > 1L) paste0(panel, "_", metrics) else panel
  args <- commandArgs(trailingOnly = TRUE)
  if (identical(args, "--help")) {
    cat(sprintf("Usage: Rscript %s.R [--check]\n", panel),
        "Run in r_env. --check prints the cohort scores and cancer means.\n", sep = "")
    return(invisible(NULL))
  }
  if (length(args) && !identical(args, "--check")) stop("Expected --check or no arguments.", call. = FALSE)

  script_arg <- grep("^--file=", commandArgs(), value = TRUE)
  script_file <- normalizePath(sub("^--file=", "", script_arg), mustWork = TRUE)
  source(file.path(dirname(script_file), "survival_transfer.R"), local = TRUE)
  figure_root <- dirname(dirname(script_file))
  source(file.path(dirname(script_file), "plot_tables.R"), local = TRUE)
  suppressPackageStartupMessages(library(ggplot2))
  render_page <- function(rows, axes, metric, cohorts) {
    # Match the main Figure 4 panels while preserving the separate supplement order.
    cancer_order <- if (startsWith(panel, "supp")) {
      c("Breast", "Soft tissue sarcoma", "Melanoma", "Colon")
    } else {
      cancers$label
    }
    stopifnot(all(rows$cancer %in% cancer_order))
    rows$cancer <- factor(rows$cancer, levels = cancer_order)
    if (!startsWith(panel, "supp")) {
      rows <- label_cohort_counts(rows, cohorts)
    }
    metric_label <- c(auc = "TD-AUC", cindex = "C-index")[[metric]]
    rows$label[rows$is_mean] <- paste(rows$cancer[rows$is_mean], metric_label, "mean")
    draw_absolute(rows, c(axes$minimum, axes$maximum), arms, panel, legend_location, title,
                  axis_titles[[metric]])
  }
  if (figure_mode == "redraw") {
    plots <- Map(function(page, metric) {
      render_page(read_table(page, "rows"), read_table(page, "axes"), metric, read_table(page, "cohorts"))
    }, page_ids, metrics)
    write_comparison(file.path(pdf_dir, paste0(panel, ".pdf")), plots, height)
    return(invisible(NULL))
  }
  if ("auc" %in% metrics) {
    suppressPackageStartupMessages(library(survival))
    suppressPackageStartupMessages(library(timeROC))
  }
  survival_root <- file.path(dirname(figure_root), "survival_complete")
  evaluate_page <- function(metric) {
    cohorts <- evaluate(survival_root, arms, read_predictions, evaluate_set, minimum_auc_support, metric)
    cohorts$label <- unname(cohort_labels[cohorts$cohort])
    cohorts$label[is.na(cohorts$label)] <- cohorts$cohort[is.na(cohorts$label)]
    delta_columns <- paste0("delta_", comparison_names)
    cohorts[delta_columns] <- lapply(arms$model[-1L], function(comparator) {
      cohorts[[arms$model[1L]]] - cohorts[[comparator]]
    })
    means <- summarize_cancers(cohorts, arms$model, delta_columns)
    if (identical(args, "--check")) {
      cat(cohort_label, "cohort", axis_titles[[metric]], "scores\n")
      write.csv(cohorts, stdout(), row.names = FALSE)
      cat("Within-cancer means and cohort wins\n")
      write.csv(means, stdout(), row.names = FALSE)
      return(invisible(NULL))
    }

    rows <- cohort_rows(cohorts, means, arms$model)
    limits <- range(unlist(cohorts[arms$model]))
    axes <- data.frame(minimum = floor(10 * limits[1L]) / 10, maximum = ceiling(10 * limits[2L]) / 10)
    list(rows = rows, axes = axes, cohorts = cohorts)
  }

  tables <- lapply(metrics, evaluate_page)
  if (identical(args, "--check")) return(invisible(NULL))
  if (figure_mode == "prepare") {
    for (i in seq_along(page_ids)) {
      for (kind in names(tables[[i]])) save_table(page_ids[i], kind, tables[[i]][[kind]])
    }
    return(invisible(NULL))
  }
  plots <- Map(function(page, metric) render_page(page$rows, page$axes, metric, page$cohorts), tables, metrics)
  path <- file.path(figure_root, "figures", paste0(panel, ".pdf"))
  write_comparison(path, plots, height)
  cohorts <- tables[[1L]]$cohorts
  cat("Wrote", path, "with", nrow(cohorts), tolower(cohort_label),
      "cohorts across", length(unique(cohorts$cancer)), "cancers\n")
}

if (sys.nframe() == 0L) {
  run_cohort_panel("4b", figure_4b_arms, comparison_names = c("none", "combat"))
}
