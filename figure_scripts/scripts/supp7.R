#!/usr/bin/env Rscript

script_arg <- grep("^--file=", commandArgs(), value = TRUE)
script_file <- normalizePath(sub("^--file=", "", script_arg), mustWork = TRUE)
source(file.path(dirname(script_file), "1a.R"), local = TRUE)

run_coxnet_panel("supp7", "S7   Raw-expression Coxnet across domains", "cindex")
