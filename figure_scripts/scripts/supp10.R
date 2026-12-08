#!/usr/bin/env Rscript

script_arg <- grep("^--file=", commandArgs(), value = TRUE)
script_file <- normalizePath(sub("^--file=", "", script_arg), mustWork = TRUE)
source(file.path(dirname(script_file), "4b.R"), local = TRUE)

run_cohort_panel("supp10", figure_4b_arms, comparison_names = c("none", "combat"), metrics = "cindex")
