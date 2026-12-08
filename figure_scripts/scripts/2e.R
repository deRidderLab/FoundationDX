#!/usr/bin/env Rscript

script_arg <- grep("^--file=", commandArgs(), value = TRUE)
script_file <- normalizePath(sub("^--file=", "", script_arg), mustWork = TRUE)
source(file.path(dirname(script_file), "2d.R"), local = TRUE)
run_tcga_auc_panel("2e", "m1000_step558000_mean")
