#!/usr/bin/env Rscript

# Shared evaluation and layout for the TCGA-to-external survival panels.
minimum_auc_support <- 10L

read_predictions <- function(path, family, saved_models) {
  file <- gzfile(path, open = "rt")
  on.exit(close(file))
  rows <- read.csv(file, colClasses = c(
    sample_id = "character", patient_id = "character", time = "numeric",
    event = "integer", risk = "numeric", fold = "integer"
  ))
  rows[which(rows$family %in% family & rows$model %in% saved_models), , drop = FALSE]
}

select_horizon <- function(time, event, minimum_support = minimum_auc_support) {
  observed <- sort(unique(time))
  if (length(observed) < 2L) return(NULL)

  # Interior midpoints give an unambiguous case/control split at tied follow-up times.
  left <- head(observed, -1L)
  right <- tail(observed, -1L)
  candidates <- left + (right - left) / 2
  candidates <- candidates[candidates > left & candidates < right]
  cases <- findInterval(candidates, sort(time[event == 1L]))
  controls <- length(time) - findInterval(candidates, sort(time))
  eligible <- which(cases >= minimum_support & controls >= minimum_support)
  if (!length(eligible)) return(NULL)

  target_controls <- max(minimum_support, floor(0.20 * length(time)))
  selected <- eligible[which.min(abs(controls[eligible] - target_controls))]
  list(time = candidates[selected], cases = cases[selected], controls = controls[selected])
}

score_auc <- function(time, event, risk, horizon, context) {
  risk_sd <- sd(risk)
  if (!is.finite(risk_sd)) stop("Invalid risk scale in ", context, call. = FALSE)
  standardized <- if (risk_sd == 0) rep(0, length(risk)) else (risk - mean(risk)) / risk_sd
  if (!identical(rank(risk, ties.method = "min"), rank(standardized, ties.method = "min"))) {
    stop("Z-scoring changed risk ranks or ties in ", context, call. = FALSE)
  }

  evaluate <- function(marker) {
    roc <- timeROC(T = time, delta = event, marker = marker, cause = 1,
                   weighting = "marginal", times = horizon, iid = FALSE)
    unname(roc$AUC[match(horizon, roc$times)])
  }
  estimate <- evaluate(standardized)
  raw_estimate <- evaluate(risk)
  if (!is.finite(estimate) || !is.finite(raw_estimate) || abs(estimate - raw_estimate) > 1e-10) {
    stop("AUC replay failed in ", context, call. = FALSE)
  }
  estimate
}

score_cindex <- function(rows) {
  # Harrell concordance on all observed follow-up, using the benchmark's risk direction and time ties.
  fit <- survival::concordance(survival::Surv(time, event) ~ risk, data = rows,
                               reverse = TRUE, timewt = "n", timefix = FALSE)
  counts <- fit$count
  pairs <- sum(counts[c("concordant", "discordant", "tied.x")])
  data.frame(concordant = counts[["concordant"]], discordant = counts[["discordant"]],
             tied_risk = counts[["tied.x"]], comparable_pairs = pairs,
             cindex = if (pairs > 0) fit$concordance else NA_real_,
             status = if (pairs > 0) "ok" else "no_comparable_pairs")
}

evaluate_set <- function(rows, keys, cancer, unit, minimum_support = minimum_auc_support, metric = "auc") {
  context <- paste(gsub("\n", " ", cancer), unit)
  outcome_fields <- c("sample_id", "patient_id", "cohort", "endpoint", "time_unit", "time", "event", "fold")
  matched <- lapply(seq_len(nrow(keys)), function(i) {
    selected <- rows[which(rows$model == keys$saved_model[i] & rows$correction == keys$correction[i]), ]
    if (!nrow(selected) || anyNA(selected[outcome_fields]) || anyDuplicated(selected$sample_id) ||
        anyDuplicated(selected$patient_id) || any(!nzchar(selected$sample_id)) ||
        any(!nzchar(selected$patient_id)) || any(!is.finite(selected$time) | selected$time < 0) ||
        any(!selected$event %in% c(0L, 1L)) || any(!is.finite(selected$risk)) ||
        length(unique(selected$endpoint)) != 1L || length(unique(selected$time_unit)) != 1L) {
      stop("Invalid held-out predictions in ", context, " for ", keys$saved_model[i],
           " / ", keys$correction[i], call. = FALSE)
    }
    selected <- selected[order(selected$sample_id, method = "radix"), ]
    rownames(selected) <- NULL
    selected
  })
  reference <- matched[[1L]]
  identical_outcomes <- vapply(matched, function(rows) {
    identical(rows[outcome_fields], reference[outcome_fields])
  }, logical(1))
  if (!all(identical_outcomes)) {
    stop("Held-out patients or outcomes differ across models or arms in ", context, call. = FALSE)
  }

  audit <- data.frame(
    cancer = cancer, model = keys$model, setting = keys$setting, test_set = unit,
    source_model = keys$saved_model, correction = keys$correction,
    endpoint = reference$endpoint[1L], time_unit = reference$time_unit[1L],
    n_patients = nrow(reference), n_events = sum(reference$event)
  )
  if (metric == "cindex") return(cbind(audit, do.call(rbind, lapply(matched, score_cindex))))

  horizon <- select_horizon(reference$time, reference$event, minimum_support)
  audit$horizon <- NA_real_
  audit$cases <- NA_integer_
  audit$controls <- NA_integer_
  audit$auc <- NA_real_
  audit$status <- "insufficient_support"
  if (is.null(horizon)) return(audit)

  audit$horizon <- horizon$time
  audit$cases <- horizon$cases
  audit$controls <- horizon$controls
  audit$auc <- vapply(matched, function(rows) {
    score_auc(rows$time, rows$event, rows$risk, horizon$time,
              paste(context, rows$model[1L], rows$correction[1L]))
  }, numeric(1))
  audit$status <- "ok"
  audit
}

evaluate_cancer <- function(cancer, read_panel_predictions, tcga_keys, external_keys,
                            external_dirs, cohorts, external_route = "native_source_coordinate",
                            metric = "auc") {
  tcga_code <- cancer$tcga
  task <- cancer$task
  tcga <- read_panel_predictions(file.path("tcga/outputs/by_cancer", tcga_code), tcga_keys$saved_model)
  if (!identical(sort(unique(tcga$fold)), 1:5) ||
      any(tcga$branch != "tcga" | tcga$correction != "none" | tcga$endpoint != "PFS" |
            tcga$cohort != paste0("TCGA_", tcga_code)) ||
      anyDuplicated(tcga[c("model", "patient_id")]) || anyDuplicated(tcga[c("model", "sample_id")])) {
    stop("Expected five disjoint TCGA PFS test folds for ", tcga_keys$model, " in ", tcga_code, call. = FALSE)
  }
  folds <- lapply(1:5, function(fold) {
    evaluate_set(tcga[tcga$fold == fold, ], tcga_keys, cancer$label, paste("Fold", fold), metric = metric)
  })

  external <- do.call(rbind, lapply(external_dirs, read_panel_predictions, external_keys$saved_model))
  external <- external[which(external$route == external_route), ]
  if (!setequal(external$cohort, cohorts) ||
      !setequal(external$correction, external_keys$correction) ||
      any(external$branch != "external" | external$task != task | external$fold != 0L) ||
      anyDuplicated(external[c("model", "correction", "cohort", "sample_id")])) {
    stop("External predictions differ from the published TCGA-trained design for ", task, call. = FALSE)
  }
  fits <- interaction(external$model, external$correction, drop = TRUE)
  fits_per_arm <- vapply(split(external$source_job_id, fits), function(ids) {
    length(unique(ids))
  }, integer(1))
  if (any(fits_per_arm != 1L)) stop("Expected one TCGA fit job per correction in ", task, call. = FALSE)

  transfer <- lapply(cohorts, function(cohort) {
    evaluate_set(external[external$cohort == cohort, ], external_keys, cancer$label, cohort, metric = metric)
  })
  do.call(rbind, c(folds, transfer))
}

plot_page <- function(bars, points, score_floor, title, subtitle, y_label, compact, main = FALSE) {
  ink <- "#24323C"
  bar_fill <- "#593B5E"
  tcga_background <- "#EAE2F0"
  external_background <- "#F5F3EF"
  dot_outline <- "#333333"
  regular_breaks <- seq(0.1, 1, by = 0.1)
  y_breaks <- c(score_floor, regular_breaks[regular_breaks >= score_floor + 0.075])
  # Reserve a separate white row for the means beneath each compact panel.
  score_span <- 1 - score_floor
  mean_y <- if (compact) score_floor - 0.125 * score_span else score_floor + 0.043
  panel_bottom <- if (compact) score_floor - 0.205 * score_span else score_floor
  axis_breaks <- if (compact) c(mean_y, y_breaks) else y_breaks
  axis_labels <- c(if (compact) "Mean", sprintf("%.2f", y_breaks))
  background_bottom <- if (compact) score_floor else 0
  label_offset <- if (compact) 0 else 0.29
  columns <- if (compact) {
    geom_rect(data = bars, aes(xmin = setting - 0.25, xmax = setting + 0.25, ymax = value),
              ymin = score_floor, fill = bar_fill)
  } else {
    geom_col(data = bars, aes(x = setting, y = value), width = 0.52, fill = bar_fill)
  }
  caption <- if (!compact) paste(
    sprintf("Bars average test folds or cohorts. Each test-set horizon requires at least %d cases and %d controls.",
            minimum_auc_support, minimum_auc_support),
    "TCGA folds use PFS. External endpoints vary by cohort. ComBat uses training and external expression.",
    sep = "\n"
  )
  ggplot() +
    annotate("rect", xmin = 0.5, xmax = 1.5, ymin = background_bottom, ymax = 1, fill = tcga_background) +
    annotate("rect", xmin = 1.5, xmax = 3.5, ymin = background_bottom, ymax = 1, fill = external_background) +
    geom_hline(yintercept = y_breaks[y_breaks != 0.5], color = "#D7DDE1", linewidth = 0.25) +
    columns +
    geom_hline(yintercept = 0.5, color = "#566672", linetype = "dashed", linewidth = 0.35) +
    geom_point(data = points, aes(x = x, y = value), shape = 21, fill = "white", color = dot_outline,
               size = if (compact) 1.65 else 1.9, stroke = 0.35) +
    geom_text(data = bars, aes(x = setting + label_offset, label = mean_label), y = mean_y,
              hjust = if (compact) 0.5 else 0, color = ink, size = if (main) 7 / .pt else 3, fontface = if (main) "plain" else "bold") +
    facet_grid(rows = vars(cancer), switch = "y") +
    scale_x_continuous(
      position = "top", breaks = 1:3, limits = c(0.5, 3.5), expand = expansion(0),
      labels = c("TCGA\n5-fold CV", "External\nNo ComBat", "External\nComBat")
    ) +
    scale_y_continuous(limits = c(min(0, panel_bottom), 1), breaks = axis_breaks, expand = expansion(0),
                       labels = axis_labels) +
    coord_cartesian(ylim = c(panel_bottom, 1)) +
    labs(x = NULL, y = y_label, title = title, subtitle = subtitle, caption = caption) +
    theme_minimal(base_size = 10, base_family = "sans") +
    theme(
      text = element_text(color = ink), panel.grid = element_blank(),
      panel.spacing.y = grid::unit(if (compact) 6 else 10, "pt"), strip.placement = "outside",
      strip.text.y.left = element_text(angle = 0, hjust = 0, face = "bold",
                                       margin = margin(r = if (compact) 4 else 9)),
      axis.text.x.top = element_text(color = ink, face = "bold", size = if (compact) 7.0,
                                     lineheight = 1.05, margin = margin(b = if (compact) 4 else 5)),
      axis.text.y = element_text(color = ink),
      axis.title.y = element_text(margin = margin(r = if (compact) 5 else 8)),
      plot.title.position = "plot",
      plot.title = element_text(face = "bold", size = if (compact) 11.6 else 14,
                                margin = if (compact) margin(b = 5)),
      plot.subtitle = element_text(margin = margin(t = 2, b = 11)),
      plot.caption.position = "plot", plot.caption = element_text(hjust = 0, size = 8, margin = margin(t = 9)),
      plot.margin = if (compact) margin(8, 8, 5, 7) else margin(12, 13, 11, 11)
    )
}

write_figure <- function(path, bars, points, title, subtitle, decimals, metric, y_label, compact) {
  # Leave room below the lowest marker.
  bars$value <- bars[[metric]]
  points$value <- points[[metric]]
  score_floor <- max(0, min(0.4, floor(100 * (min(points$value) - 0.015)) / 100))
  bars$mean_label <- sprintf("%.*f", decimals, bars$value)
  staged <- tempfile(paste0(".", basename(path), "-"), tmpdir = dirname(path), fileext = ".pdf")
  on.exit(unlink(staged))
  main <- basename(path) == "4a.pdf"
  if (main) {
    script <- normalizePath(sub("^--file=", "", grep("^--file=", commandArgs(), value = TRUE)))
    source(file.path(dirname(script), "figure_type.R"), local = TRUE)
  }
  if (main) main_device(staged, 3.9, 4.75) else
    grDevices::cairo_pdf(staged, width = if (compact) 3.9 else 7.1, height = if (compact) 4.75 else 5.65,
                       onefile = TRUE, family = "sans")
  tryCatch({
    plot <- plot_page(bars, points, score_floor, title, subtitle, y_label, compact, main)
    print(if (main) plot + main_theme() else plot)
  }, finally = grDevices::dev.off())
  if (main) main_letter(staged, "A")
  if (!file.rename(staged, path)) stop("Could not publish ", path, call. = FALSE)
}

run_transfer_panel <- function(panel, model, family, tcga_model, title, subtitle = NULL,
                               external_model = tcga_model, decimals = 2L, metric = c("auc", "cindex"),
                               compact = TRUE, external_route = "native_source_coordinate", prediction_root = ".",
                               colon_dirs = c("colon/results", "colon/combat_transductive/results")) {
  metric <- match.arg(metric)
  y_label <- if (metric == "auc") "Time-dependent AUC" else "Harrell’s C-index"
  args <- commandArgs(trailingOnly = TRUE)
  if (identical(args, "--help")) {
    cat(sprintf("Usage: Rscript %s.R [--check]\n", panel))
    cat(sprintf("Run in r_env. --check prints the %s audit without writing the PDF.\n", y_label))
    return(invisible(NULL))
  }
  if (length(args) && !identical(args, "--check")) {
    stop("Expected --check or no arguments.", call. = FALSE)
  }

  script_arg <- grep("^--file=", commandArgs(), value = TRUE)
  script_file <- normalizePath(sub("^--file=", "", script_arg), mustWork = TRUE)
  figure_root <- dirname(dirname(script_file))
  source(file.path(dirname(script_file), "plot_tables.R"), local = TRUE)
  suppressPackageStartupMessages(library(ggplot2))
  if (figure_mode == "redraw") {
    points <- read_table(panel, "points")
    bars <- read_table(panel, "bars")
    levels <- unique(bars$cancer)
    bars$cancer <- factor(bars$cancer, levels = levels)
    points$cancer <- factor(points$cancer, levels = levels)
    write_figure(file.path(pdf_dir, paste0(panel, ".pdf")), bars, points, title, subtitle,
                 decimals, metric, y_label, compact)
    return(invisible(NULL))
  }
  if (metric == "auc") {
    # timeROC evaluates a formula containing unqualified Surv().
    suppressPackageStartupMessages(library(survival))
    suppressPackageStartupMessages(library(timeROC))
  }
  survival_root <- file.path(dirname(figure_root), "survival_complete")
  read_panel_predictions <- function(directory, saved_models) {
    read_predictions(file.path(survival_root, prediction_root, directory, "predictions.csv.gz"), family, saved_models)
  }

  cancers <- data.frame(
    label = c("Colon", "Soft tissue\nsarcoma", "Melanoma"),
    tcga = c("COAD", "SARC", "SKCM"),
    task = c("colon", "soft_tissue_sarcoma", "melanoma")
  )
  external_dirs <- list(
    colon = colon_dirs,
    soft_tissue_sarcoma = "soft_tissue_sarcoma_oneModel/results",
    melanoma = "melanoma_oneModel/results"
  )
  design <- jsonlite::fromJSON(file.path(
    survival_root, "runs/tcga-external-v1/config/tcga_external.json"
  ), simplifyVector = FALSE)$tasks
  external_cohorts <- setNames(
    lapply(design, function(task) unlist(task$external_datasets, use.names = FALSE)),
    vapply(design, function(task) task$task, character(1))
  )
  tcga_models <- if (length(tcga_model) == 1L) {
    setNames(rep(tcga_model, nrow(cancers)), cancers$tcga)
  } else {
    tcga_model
  }
  external_keys <- data.frame(
    model = model, saved_model = external_model, correction = c("none", "combat_transductive"), setting = 2:3
  )

  audit <- do.call(rbind, lapply(seq_len(nrow(cancers)), function(i) {
    cancer <- cancers[i, ]
    tcga_keys <- data.frame(
      model = model, saved_model = tcga_models[[cancer$tcga]], correction = "none", setting = 1L
    )
    evaluate_cancer(cancer, read_panel_predictions, tcga_keys, external_keys,
                    external_dirs[[cancer$task]], external_cohorts[[cancer$task]], external_route, metric)
  }))
  audit$cancer <- factor(audit$cancer, levels = cancers$label)
  if (metric == "auc" && any(audit$setting == 1L & audit$status != "ok")) {
    stop("At least one saved TCGA fold lacks a horizon with ", minimum_auc_support,
         " cases and ", minimum_auc_support, " controls.", call. = FALSE)
  }
  if (metric == "cindex" && any(audit$status != "ok")) {
    stop("A published fold or cohort has no comparable pairs for ", model, call. = FALSE)
  }
  points <- audit[audit$status == "ok", ]
  formula <- reformulate(c("cancer", "model", "setting"), response = metric)
  bars <- aggregate(formula, data = points, FUN = mean)
  counts <- aggregate(formula, data = points, FUN = length)
  bars$n_test_sets <- counts[[metric]]
  if (nrow(bars) != nrow(cancers) * 3L) {
    stop("Every cancer requires three estimable bars.", call. = FALSE)
  }
  points$x <- points$setting
  if (!compact) {
    groups <- interaction(points$cancer, points$setting, drop = TRUE)
    points$x <- points$setting + ave(points[[metric]], groups, FUN = function(values) {
      if (length(values) == 1L) 0 else seq(-0.19, 0.19, length.out = length(values))
    })
  }

  if (figure_mode == "prepare") {
    save_table(panel, "bars", bars)
    save_table(panel, "points", points[c("cancer", "model", "setting", "test_set", metric, "x")])
    save_table(panel, "audit", audit)
    return(invisible(NULL))
  }
  cat("Test-set", y_label, "\n")
  audit$cancer <- gsub("\n", " ", audit$cancer)
  write.csv(audit, stdout(), row.names = FALSE)
  cat("Bar means\n")
  summary <- bars
  summary$cancer <- gsub("\n", " ", summary$cancer)
  write.csv(summary, stdout(), row.names = FALSE)

  if (!identical(args, "--check")) {
    output <- file.path(figure_root, "figures", paste0(panel, ".pdf"))
    write_figure(output, bars, points, title, subtitle, decimals, metric, y_label, compact)
    cat("Wrote", output, "\n")
  }
}

run_coxnet_panel <- function(panel, title, metric) {
  run_transfer_panel(panel = panel, model = "Coxnet", family = "penalized_cox",
                     tcga_model = "raw_coxnet_fixed", prediction_root = "reports/coxnet_fixed",
                     colon_dirs = "colon/results", decimals = 4L, title = title, metric = metric)
}

run_bulkrnabert_panel <- function(panel, title, metric) {
  run_transfer_panel(panel = panel, model = "BulkRNABERT", family = "bulkrnabert",
                     tcga_model = "bulkrnabert_mlp_cox", decimals = 4L, title = title, metric = metric)
}
