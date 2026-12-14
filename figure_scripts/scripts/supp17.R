#!/usr/bin/env Rscript

cancer_event_scores <- function(folds, pairs, cancer_means) {
  fdx <- "m1000_step558000_bilinear"
  coxnet <- "raw_coxnet_fixed"
  if (!all(c(fdx, coxnet) %in% folds$source_model) || any(folds$endpoint != "PFS" | folds$correction != "none") ||
      any(folds$model[folds$source_model == fdx] != "M1000 bilinear (head epoch 10)")) {
    stop("Expected standard epoch-10 FoundationDX and fixed Coxnet TCGA PFS folds from Figure 2c.", call. = FALSE)
  }
  fields <- c("cancer", "fold", "n_patients", "n_events", "status", "horizon", "cases", "controls")
  fold_info <- function(model) {
    rows <- folds[folds$source_model == model, fields]
    rows <- rows[order(rows$cancer, rows$fold), ]
    rownames(rows) <- NULL
    rows
  }
  subjects <- fold_info(fdx)
  if (!identical(subjects, fold_info(coxnet)) || anyNA(subjects[c("cancer", "fold", "n_patients", "n_events")]) ||
      length(unique(subjects$cancer)) != 25L || !setequal(subjects$fold, 1:5) ||
      any(table(subjects$cancer, subjects$fold) != 1L) || any(subjects$n_patients <= 0) ||
      any(subjects$n_events < 0 | subjects$n_events > subjects$n_patients)) {
    stop("Both models must share the same five test folds and event counts for each of 25 cancers.", call. = FALSE)
  }
  expected <- cancer_means(folds)
  pairs <- pairs[order(pairs$cancer), ]
  expected <- expected[order(expected$cancer), ]
  metrics <- c("bilinear_auc", "coxnet_auc", "eligible_folds")
  if (!identical(pairs$cancer, expected$cancer) ||
      !isTRUE(all.equal(as.matrix(pairs[metrics]), as.matrix(expected[metrics]), tolerance = 1e-12,
                        check.attributes = FALSE))) {
    stop("The released Figure 2c scores must agree with the matched, eligible test folds.", call. = FALSE)
  }
  # Total observed events use each disjoint test fold once, including folds without an eligible AUC horizon.
  totals <- aggregate(cbind(n_events, n_patients) ~ cancer, data = subjects, FUN = sum)
  scores <- merge(pairs, totals, by = "cancer")
  scores$delta <- scores$bilinear_auc - scores$coxnet_auc
  scores
}

draw_event_plot <- function(scores) {
  ink <- "#24323C"
  fit <- lm(delta ~ n_events, data = scores)
  trend <- data.frame(n_events = seq(min(scores$n_events), max(scores$n_events), length.out = 100))
  trend <- cbind(trend, predict(fit, newdata = trend, interval = "confidence", level = 0.95))
  nearest_line <- ifelse(abs(scores$delta) < abs(residuals(fit)), 0, fitted(fit))
  label_offset <- ifelse(scores$delta >= nearest_line, 0.007, -0.007)
  partial <- scores[scores$eligible_folds < 5L, ]
  partial <- partial[order(partial$eligible_folds, partial$cancer), ]
  support <- "TD-AUC uses five held-out folds per cancer."
  if (nrow(partial)) {
    exceptions <- sprintf("%s (%d/5)", partial$cancer, partial$eligible_folds)
    support <- paste0("TD-AUC uses five folds per cancer except ", paste(exceptions, collapse = ", "), ".")
  }
  ggplot(scores, aes(n_events, delta)) +
    geom_ribbon(data = trend, aes(x = n_events, ymin = lwr, ymax = upr), inherit.aes = FALSE,
                fill = "#BCC8CE", alpha = 0.55) +
    geom_line(data = trend, aes(x = n_events, y = fit), inherit.aes = FALSE, color = "#293841", linewidth = 0.75) +
    geom_hline(yintercept = 0, color = "#78858C", linetype = "dashed", linewidth = 0.5) +
    geom_point(shape = 21, size = 2.65, stroke = 0.38, color = "#2D6384", fill = "#5894B5") +
    ggrepel::geom_text_repel(aes(label = cancer), nudge_y = label_offset, seed = 17L, max.overlaps = Inf, max.iter = 15000,
                             max.time = Inf, size = 3, color = ink, box.padding = 0.30,
                             point.padding = 0.29, min.segment.length = 0, segment.size = 0.22,
                             segment.color = "#92A0A8") +
    scale_x_continuous(limits = c(0, NA), breaks = scales::breaks_width(50),
                       expand = expansion(mult = c(0, 0.06))) +
    scale_y_continuous(breaks = scales::breaks_width(0.05), labels = function(v) sprintf("%.2f", v),
                       expand = expansion(mult = c(0.15, 0.14))) +
    labs(title = "PFS event counts and the FoundationDX–Coxnet difference",
         subtitle = sprintf("%d TCGA cancers     Pearson r = %.3f", nrow(scores), cor(scores$n_events, scores$delta)),
         x = "Observed PFS events in the full cohort", y = "TD-AUC difference (FoundationDX − Coxnet)",
         caption = paste("Shading shows the 95% confidence interval for the mean linear trend.", support, sep = "\n")) +
    theme_minimal(base_family = "sans", base_size = 10) +
    theme(text = element_text(color = ink), axis.text = element_text(color = ink),
          axis.title.x = element_text(margin = margin(t = 7)), axis.title.y = element_text(margin = margin(r = 8)),
          panel.grid.minor = element_blank(), panel.grid.major.x = element_blank(),
          panel.grid.major.y = element_line(color = "#E0E5E8", linewidth = 0.35),
          plot.title.position = "plot", plot.title = element_text(face = "bold", size = 14),
          plot.subtitle = element_text(size = 9.5, margin = margin(t = 3, b = 8)),
          plot.caption.position = "plot", plot.caption = element_text(hjust = 0, size = 8, lineheight = 1.15,
                                                                      margin = margin(t = 10)),
          plot.margin = margin(12, 14, 11, 12))
}

main <- function() {
  args <- commandArgs(trailingOnly = TRUE)
  if (identical(args, "--help")) {
    cat("Usage: Rscript supp17.R [--check]\n--check reports the full-cohort event counts and Figure 2c differences.\n")
    return(invisible(NULL))
  }
  if (length(args) && !identical(args, "--check")) stop("Expected --check or no arguments.", call. = FALSE)
  script_arg <- grep("^--file=", commandArgs(), value = TRUE)
  script_dir <- dirname(normalizePath(sub("^--file=", "", script_arg), mustWork = TRUE))
  figure_root <- dirname(script_dir)
  source(file.path(script_dir, "plot_tables.R"), local = TRUE)
  source(file.path(script_dir, "2c.R"), local = TRUE)
  if (figure_mode == "prepare") {
    tables <- prepare_tcga_panel(figure_root)
    for (name in c("folds", "pairs")) save_table("2c", name, tables[[name]])
  }
  scores <- cancer_event_scores(read_table("2c", "folds"), read_table("2c", "pairs"), tcga_cancer_means)
  cat(sprintf("%d cancers, %d patients, %d PFS events, %d eligible folds, Pearson r = %.6f\n",
              nrow(scores), sum(scores$n_patients), sum(scores$n_events), sum(scores$eligible_folds),
              cor(scores$n_events, scores$delta)))
  if (identical(args, "--check")) print(scores[c("cancer", "n_events", "eligible_folds", "delta")], row.names = FALSE)
  if (figure_mode == "prepare" || identical(args, "--check")) return(invisible(NULL))
  suppressPackageStartupMessages(library(ggplot2))
  output <- file.path(pdf_dir, "supp17.pdf")
  staged <- tempfile(".supp17-", tmpdir = pdf_dir, fileext = ".pdf")
  on.exit(unlink(staged))
  ggsave(staged, draw_event_plot(scores), device = grDevices::cairo_pdf, width = 6.85, height = 5.35, units = "in")
  if (!file.rename(staged, output)) stop("Could not publish ", output, call. = FALSE)
  cat("Wrote", output, "\n")
}

if (sys.nframe() == 0L) main()
