#!/usr/bin/env Rscript

script_arg <- grep("^--file=", commandArgs(), value = TRUE)
script_file <- normalizePath(sub("^--file=", "", script_arg), mustWork = TRUE)
source(file.path(dirname(script_file), "survival_transfer.R"), local = TRUE)

run_m1000_bilinear_panel <- function(panel, title, metric) {
  run_transfer_panel(panel = panel, model = "M1000 bilinear", family = "m1000",
                     tcga_model = "m1000_step558000_bilinear", external_route = "direct",
                     decimals = 4L, title = title, metric = metric)
}

if (sys.nframe() == 0L) run_m1000_bilinear_panel("4a", "a   M1000 bilinear across domains", "auc")
