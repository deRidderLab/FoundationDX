# The main panels use the same PDF Helvetica faces as the A4 assembly.
main_device <- function(file, width, height, ...) {
  grDevices::pdf(file, width = width, height = height, family = "Helvetica",
                 encoding = "WinAnsi.enc", useDingbats = FALSE, ...)
}

main_theme <- function() {
  ggplot2::theme(
    plot.title = ggplot2::element_text(size = 9.4, face = "bold"),
    axis.title = ggplot2::element_text(size = 8.5, face = "plain"),
    axis.text = ggplot2::element_text(size = 7),
    axis.text.x = ggplot2::element_text(size = 7),
    axis.text.y = ggplot2::element_text(size = 7),
    strip.text = ggplot2::element_text(size = 7, face = "bold"),
    legend.text = ggplot2::element_text(size = 7),
    plot.caption = ggplot2::element_text(size = 6.3)
  )
}

main_letter <- function(file, letter) {
  path <- normalizePath(sub("^--file=", "", grep("^--file=", commandArgs(), value = TRUE)))
  script <- file.path(dirname(path), "figure_type.py")
  python <- Sys.getenv("M1000_FIGURE_PYTHON", "python")
  status <- system2(python, c("-B", shQuote(script), shQuote(file), letter))
  if (status != 0L) stop("Could not place the Figure 3 panel letter in ", file)
}
