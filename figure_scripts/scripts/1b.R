#!/usr/bin/env Rscript

script_arg <- grep("^--file=", commandArgs(), value = TRUE)
script_file <- normalizePath(sub("^--file=", "", script_arg), mustWork = TRUE)
source(file.path(dirname(script_file), "1a.R"), local = TRUE)

run_bulkrnabert_panel <- function(panel, title, metric) {
  run_transfer_panel(panel = panel, model = "BulkRNABERT", family = "bulkrnabert",
                     tcga_model = "bulkrnabert_mlp_cox", decimals = 4L, title = title, metric = metric)
}

if (sys.nframe() == 0L) run_bulkrnabert_panel("1b", "b   BulkRNABERT across domains", "auc")
