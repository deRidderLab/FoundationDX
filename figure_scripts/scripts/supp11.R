#!/usr/bin/env Rscript

script_arg <- grep("^--file=", commandArgs(), value = TRUE)
script_file <- normalizePath(sub("^--file=", "", script_arg), mustWork = TRUE)
source(file.path(dirname(script_file), "4c.R"), local = TRUE)

run_cohort_panel("supp11", figure_4c_arms, comparison_names = c("none", "combat"),
                 legend_location = "plot", metrics = "cindex")
