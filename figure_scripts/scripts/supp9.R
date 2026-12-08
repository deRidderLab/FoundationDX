#!/usr/bin/env Rscript

script_arg <- grep("^--file=", commandArgs(), value = TRUE)
script_file <- normalizePath(sub("^--file=", "", script_arg), mustWork = TRUE)
source(file.path(dirname(script_file), "4a.R"), local = TRUE)

run_m1000_bilinear_panel("supp9", "S9   M1000 bilinear across domains", "cindex")
