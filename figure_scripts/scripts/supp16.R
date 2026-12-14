#!/usr/bin/env Rscript

pooling_methods <- c("Mean pooling" = "M1000 mean pooling", "Trainable attention" = "M1000 trainable attention",
                     "Max pooling" = "M1000 max pooling", "PMA" = "M1000 PMA")

pooling_scores <- function(rows) {
  rows <- rows[rows$method %in% pooling_methods, c("task_id", "method", "mean_auprc")]
  tasks <- sort(unique(rows$task_id), method = "radix")
  if (length(tasks) != 100L || anyNA(rows) || any(!nzchar(tasks)) || anyDuplicated(rows[c("task_id", "method")])) {
    stop("Expected one score per pooling head and cancer–mutation task on the 100-task panel.", call. = FALSE)
  }
  scores <- vapply(pooling_methods, function(method) {
    head <- rows[rows$method == method, ]
    head$mean_auprc[match(tasks, head$task_id)]
  }, numeric(length(tasks)))
  if (any(!is.finite(scores) | scores < 0 | scores > 1) || any(apply(scores, 2, sd) == 0)) {
    stop("Every head needs 100 matched, finite and varying AUPRCs between zero and one.", call. = FALSE)
  }
  rownames(scores) <- tasks
  scores
}

draw_pooling_matrix <- function(scores, correlations) {
  ink <- "#24323C"
  ticks <- c(0, 0.5, 1)
  guides <- c(0.25, 0.5, 0.75)
  cols <- seq_len(ncol(scores))
  bandwidth <- median(vapply(cols, function(i) bw.nrd0(scores[, i]), numeric(1)))
  curves <- lapply(cols, function(i) density(scores[, i], bw = bandwidth, from = 0, to = 1, n = 512))
  density_limit <- ceiling(2 * max(vapply(curves, function(d) max(d$y), numeric(1)))) / 2
  density_ticks <- pretty(c(0, density_limit), n = 3)
  density_ticks <- density_ticks[density_ticks >= 0 & density_ticks <= density_limit]

  # Square cells with physical gutters keep the column and row scales aligned in the PDF.
  mm <- function(x) unit(x, "mm")
  down <- function(y) unit(1, "npc") - mm(y)
  page_text <- function(x, y, value, size, just = "centre", face = "plain", rotation = 0) {
    grid.text(value, x = mm(x), y = down(y), just = just, rot = rotation,
              gp = gpar(fontsize = size, fontface = face, col = ink))
  }
  left <- 15
  top <- 24.3
  cell <- 35
  pitch <- 39.5
  end <- (length(cols) - 1) * pitch + cell
  grid.newpage()
  page_text(6, 6, "Pooling heads on the FoundationDX encoder", 15, "left", "bold")
  page_text(6, 12.8, sprintf("Five-fold mean trapezoidal AUPRC across %d TCGA cancer–mutation tasks", nrow(scores)),
            9.3, "left")
  for (i in cols) {
    offset <- (i - 1) * pitch
    page_text(left + offset + cell / 2, 20.7, colnames(scores)[i], 9.1, face = "bold")
    page_text(left + end + 4.2, top + offset + cell / 2, colnames(scores)[i], 9.1, face = "bold", rotation = -90)
    page_text(left + offset + ticks * cell, top + end + 3.2, ticks, 8)
  }
  page_text(left + end / 2, top + end + 9.2, "Mean AUPRC", 10)

  for (row in cols) {
    y <- top + (row - 1) * pitch
    axis_ticks <- if (row == 1) density_ticks else ticks
    axis_limit <- if (row == 1) density_limit else 1
    page_text(left - 1.8, y + cell * (1 - axis_ticks / axis_limit), axis_ticks, 8, "right")
    for (column in cols) {
      x <- left + (column - 1) * pitch
      pushViewport(viewport(x = mm(x), y = down(y), width = mm(cell), height = mm(cell),
                            just = c("left", "top"), xscale = c(0, 1),
                            yscale = c(0, if (row == column) density_limit else 1)))
      grid.rect(gp = gpar(fill = if (row < column) "#F1F6F9" else "white", col = "#D6E0E5", lwd = 0.65))
      if (row < column) {
        grid.text("Pearson r", y = 0.62, gp = gpar(col = "#47616F", fontsize = 9))
        grid.text(sprintf("%.3f", correlations[row, column]), y = 0.415,
                  gp = gpar(col = "#265D7A", fontsize = 17, fontface = "bold"))
      } else {
        grid.segments(guides, 0, guides, 1, gp = gpar(col = "#E4EAED", lwd = 0.55))
        horizontal <- if (row == column) density_ticks[density_ticks > 0 & density_ticks < density_limit] / density_limit else guides
        grid.segments(0, horizontal, 1, horizontal, gp = gpar(col = "#E4EAED", lwd = 0.55))
        if (row == column) {
          grid.lines(unit(curves[[row]]$x, "native"), unit(curves[[row]]$y, "native"),
                     gp = gpar(col = "#2D6384", lwd = 1.5))
          if (row == 1) grid.text("Density", x = 0.94, y = 0.90, just = "right",
                                  gp = gpar(col = "#47616F", fontsize = 8))
        } else {
          grid.points(unit(scores[, column], "native"), unit(scores[, row], "native"),
                      pch = 21, size = mm(1.7),
                      gp = gpar(col = "#2D638499", fill = "#4B8CB380", lwd = 0.4))
        }
      }
      popViewport()
    }
  }
}

main <- function() {
  args <- commandArgs(trailingOnly = TRUE)
  if (identical(args, "--help")) {
    cat("Usage: Rscript supp16.R [--check]\n--check reports the six task-level pooling correlations.\n")
    return(invisible(NULL))
  }
  if (length(args) && !identical(args, "--check")) stop("Expected --check or no arguments.", call. = FALSE)
  script_arg <- grep("^--file=", commandArgs(), value = TRUE)
  script_dir <- dirname(normalizePath(sub("^--file=", "", script_arg), mustWork = TRUE))
  figure_root <- dirname(script_dir)
  source(file.path(script_dir, "plot_tables.R"), local = TRUE)
  if (figure_mode == "prepare") {
    owner <- new.env(parent = environment())
    sys.source(file.path(script_dir, "1d.R"), envir = owner)
    rows <- owner$load_benchmark_scores(figure_root)$rows[c("task_id", "method", "mean_auprc")]
  } else {
    rows <- read_table("1d", "scores")
  }
  scores <- pooling_scores(rows)
  correlations <- cor(scores, method = "pearson")
  print(round(correlations, 6))
  if (figure_mode == "prepare") {
    save_table("1d", "scores", rows)
    return(invisible(NULL))
  }
  if (identical(args, "--check")) return(invisible(NULL))
  suppressPackageStartupMessages(library(grid))
  output <- file.path(pdf_dir, "supp16.pdf")
  staged <- tempfile(".supp16-", tmpdir = pdf_dir, fileext = ".pdf")
  on.exit(unlink(staged))
  grDevices::cairo_pdf(staged, width = 180 / 25.4, height = 192 / 25.4, family = "sans")
  tryCatch(draw_pooling_matrix(scores, correlations), finally = grDevices::dev.off())
  if (!file.rename(staged, output)) stop("Could not publish ", output, call. = FALSE)
  cat("Wrote", output, "\n")
}

if (sys.nframe() == 0L) main()
