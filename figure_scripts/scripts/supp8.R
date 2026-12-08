#!/usr/bin/env Rscript

script_arg <- grep("^--file=", commandArgs(), value = TRUE)
script_file <- normalizePath(sub("^--file=", "", script_arg), mustWork = TRUE)
source(file.path(dirname(script_file), "1b.R"), local = TRUE)

run_bulkrnabert_panel("supp8", "S8   BulkRNABERT across domains", "cindex")
