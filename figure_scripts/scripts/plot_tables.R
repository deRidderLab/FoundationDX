# Modes set by paper.py. A direct invocation keeps the full-source calculation.
figure_mode <- Sys.getenv("M1000_FIGURE_MODE", "source")
table_dir <- Sys.getenv("M1000_FIGURE_DATA", file.path(figure_root, "plot_data"))
pdf_dir <- Sys.getenv("M1000_FIGURE_OUTPUT", file.path(figure_root, "figures"))
panel_table <- function(panel, table) file.path(table_dir, paste0(panel, "_", table, ".csv"))
read_table <- function(panel, table) {
  read.csv(panel_table(panel, table), stringsAsFactors = FALSE, check.names = FALSE,
           fileEncoding = "UTF-8")
}
save_table <- function(panel, table, x) {
  # R's default CSV conversion rounds doubles to 15 digits. Preserve each IEEE double for label placement.
  for (key in names(x)) {
    if (is.double(x[[key]]) && !is.factor(x[[key]])) {
      numeric_values <- x[[key]]
      x[[key]] <- ifelse(is.na(numeric_values), NA_character_, sprintf("%.17g", numeric_values))
    }
  }
  write.csv(x, panel_table(panel, table), row.names = FALSE, fileEncoding = "UTF-8")
}
