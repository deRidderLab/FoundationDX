#!/usr/bin/env Rscript

script_arg <- grep("^--file=", commandArgs(), value = TRUE)
script_file <- normalizePath(sub("^--file=", "", script_arg), mustWork = TRUE)
source(file.path(dirname(script_file), "4b.R"), local = TRUE)

figure_4d_arms <- encoder_comparison_arms("bulkformer", "bulkformer_mean_cox", "BulkFormer")

if (sys.nframe() == 0L) {
  run_cohort_panel("4d", figure_4d_arms, comparison_names = c("none", "combat"), legend_location = "plot")
}
