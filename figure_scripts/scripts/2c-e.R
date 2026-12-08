#!/usr/bin/env Rscript

args <- commandArgs(trailingOnly = TRUE)
if (identical(args, "--help")) {
  cat("Usage: Rscript figure_scripts/scripts/2c-e.R\n",
      "Draw the combined 2c–2e layout using the published plotting tables.\n", sep = "")
} else {
  if (length(args)) stop("Expected --help or no arguments.", call. = FALSE)
  script_arg <- grep("^--file=", commandArgs(), value = TRUE)
  script_file <- normalizePath(sub("^--file=", "", script_arg), mustWork = TRUE)
  figure_root <- dirname(dirname(script_file))
  source(file.path(dirname(script_file), "2d.R"), local = TRUE)
  source(file.path(dirname(script_file), "plot_tables.R"), local = TRUE)

  panels <- c("2c", "2d", "2e")
  comparators <- c("raw_coxnet_fixed", "bulkrnabert_mlp_cox", "m1000_step558000_mean")
  labels <- models$label[match(comparators, models$id)]
  comparisons <- lapply(panels, read_tcga_comparison, read_table = read_table)
  path <- file.path(pdf_dir, "2c-e.pdf")
  write_tcga_delta(path, comparisons, panels, labels)
  cat("Wrote", path, "\n")
}
