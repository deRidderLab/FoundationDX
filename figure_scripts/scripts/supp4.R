#!/usr/bin/env Rscript

script_arg <- grep("^--file=", commandArgs(), value = TRUE)
script_dir <- dirname(normalizePath(sub("^--file=", "", script_arg), mustWork = TRUE))
source(file.path(script_dir, "2e.R"))

# Keep both original vector renderers. The TD-AUC page uses PDF Helvetica
# and the C-index page uses the original Cairo device with DejaVu Sans.
write_supp4 <- function(output, data) {
  stage <- tempfile(".supp4-", tmpdir = dirname(output))
  dir.create(stage)
  on.exit(unlink(stage, recursive = TRUE))
  pages <- file.path(stage, c("auc.pdf", "cindex.pdf"))
  for (i in seq_along(pages)) {
    do.call(write_tcga_panel, c(list(pdf = pages[i], metric = names(data)[i]), data[[i]]))
  }
  python <- Sys.getenv("M1000_FIGURE_PYTHON", "python")
  script <- file.path(script_dir, "figure_type.py")
  combined <- file.path(stage, "supp4.pdf")
  status <- system2(python, c("-B", shQuote(script), "--supp4", shQuote(c(pages, combined))))
  if (status != 0L || !file.rename(combined, output)) stop("Could not assemble ", output)
}

if (sys.nframe() == 0L) run_tcga_figure("supp4", write_supp4)
