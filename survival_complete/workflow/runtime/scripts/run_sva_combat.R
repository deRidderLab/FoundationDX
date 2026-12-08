#!/usr/bin/env Rscript
suppressPackageStartupMessages({
  library(sva)
  library(jsonlite)
  library(digest)
})

fail <- function(...) stop(sprintf(...), call. = FALSE)
args <- commandArgs(trailingOnly = TRUE)
read_arg <- function(name) {
  index <- match(name, args)
  if (is.na(index) || index == length(args)) fail("Missing argument %s", name)
  args[[index + 1L]]
}
read_optional_arg <- function(name, default) {
  index <- match(name, args)
  if (is.na(index)) return(default)
  if (index == length(args)) fail("Missing argument value for %s", name)
  args[[index + 1L]]
}
expression_path <- normalizePath(read_arg("--expression"), mustWork = TRUE)
batch_path <- normalizePath(read_arg("--batches"), mustWork = TRUE)
output_dir <- normalizePath(read_arg("--output-dir"), mustWork = TRUE)
required_sva <- read_arg("--required-sva-version")
arm <- read_optional_arg("--arm", "combat_transductive")
if (!arm %in% c("combat_train_only", "combat_transductive")) fail("Invalid ComBat arm: %s", arm)
heldout_expression_included <- identical(
  tolower(read_optional_arg("--heldout-expression-included", if (arm == "combat_transductive") "true" else "false")),
  "true"
)
if (arm == "combat_train_only" && heldout_expression_included) {
  fail("combat_train_only cannot include held-out expression")
}

if (as.character(packageVersion("sva")) != required_sva) {
  fail("sva version mismatch: required %s, found %s", required_sva, as.character(packageVersion("sva")))
}

expression <- read.csv(expression_path, stringsAsFactors = FALSE, check.names = FALSE)
batches <- read.csv(batch_path, stringsAsFactors = FALSE, check.names = FALSE)
if (!"sample_id" %in% names(expression) || !all(c("sample_id", "dataset_id") %in% names(batches))) {
  fail("Expression/batch schemas are invalid")
}
if (!identical(names(batches), c("sample_id", "dataset_id"))) {
  fail("Batch input must be outcome-free and contain exactly sample_id,dataset_id")
}
if (anyDuplicated(expression$sample_id) || anyDuplicated(batches$sample_id)) fail("Duplicate sample IDs")
if (!identical(expression$sample_id, batches$sample_id)) fail("Expression and batch sample ordering differs")
batch <- factor(batches$dataset_id)
batch_counts <- table(batch)
if (length(batch_counts) < 2L || any(batch_counts < 2L)) fail("ComBat requires >=2 batches and >=2 samples per batch")

gene_names <- setdiff(names(expression), "sample_id")
if (!length(gene_names) || anyDuplicated(gene_names)) fail("Invalid gene columns")
matrix_samples_genes <- as.matrix(expression[, gene_names, drop = FALSE])
storage.mode(matrix_samples_genes) <- "double"
matrix_samples_genes[!is.finite(matrix_samples_genes)] <- NA_real_

medians <- apply(matrix_samples_genes, 2L, function(value) {
  result <- median(value, na.rm = TRUE)
  if (is.finite(result)) result else NA_real_
})
for (column in seq_len(ncol(matrix_samples_genes))) {
  missing <- !is.finite(matrix_samples_genes[, column])
  if (any(missing) && is.finite(medians[[column]])) {
    matrix_samples_genes[missing, column] <- medians[[column]]
  }
}

variance_by_batch <- sapply(levels(batch), function(level) {
  apply(matrix_samples_genes[batch == level, , drop = FALSE], 2L, var)
})
if (is.null(dim(variance_by_batch))) variance_by_batch <- matrix(variance_by_batch, ncol = 1L)
colnames(variance_by_batch) <- levels(batch)
adjustable <- apply(variance_by_batch, 1L, function(value) all(is.finite(value) & value > 1e-12))
adjustable <- adjustable & apply(matrix_samples_genes, 2L, var) > 1e-12
if (sum(adjustable) < 2L) fail("Fewer than two genes are ComBat-adjustable")

combat_input <- t(matrix_samples_genes[, adjustable, drop = FALSE])
corrected_adjustable <- sva::ComBat(
  dat = combat_input,
  batch = batch,
  mod = NULL,
  par.prior = TRUE,
  prior.plots = FALSE,
  mean.only = FALSE,
  ref.batch = NULL
)
corrected <- matrix_samples_genes
corrected[, adjustable] <- t(corrected_adjustable)
if (any(!is.finite(corrected[, adjustable, drop = FALSE]))) {
  fail("ComBat produced non-finite values in adjustable genes")
}

atomic_csv <- function(value, path) {
  temporary <- paste0(path, ".tmp.", Sys.getpid())
  write.csv(value, temporary, row.names = FALSE, quote = TRUE)
  if (!file.rename(temporary, path)) fail("Atomic promotion failed: %s", path)
}
atomic_json <- function(value, path) {
  temporary <- paste0(path, ".tmp.", Sys.getpid())
  writeLines(toJSON(value, auto_unbox = TRUE, pretty = TRUE, null = "null"), temporary)
  if (!file.rename(temporary, path)) fail("Atomic promotion failed: %s", path)
}

output_path <- file.path(output_dir, "expression_combat.csv.gz")
temporary_output <- paste0(output_path, ".tmp.", Sys.getpid())
connection <- gzfile(temporary_output, "wt")
write.csv(data.frame(sample_id = expression$sample_id, corrected, check.names = FALSE), connection, row.names = FALSE, quote = TRUE)
close(connection)
if (!file.rename(temporary_output, output_path)) fail("Could not promote ComBat expression output")

variance_audit <- data.frame(gene = gene_names, variance_by_batch, adjusted = adjustable, check.names = FALSE)
atomic_csv(variance_audit, file.path(output_dir, "gene_variance_audit.csv"))
atomic_csv(data.frame(gene = gene_names, training_median = as.numeric(medians)), file.path(output_dir, "gene_imputation_medians.csv"))
atomic_csv(data.frame(dataset_id = names(batch_counts), n_samples = as.integer(batch_counts)), file.path(output_dir, "batch_counts.csv"))
manifest <- list(
  schema_version = "foundationdx-survival-extended-combat-1.1",
  status = "complete",
  engine = "sva::ComBat",
  sva_version = as.character(packageVersion("sva")),
  arm = arm,
  label = if (arm == "combat_transductive") "ComBat (transductive leakage)" else "Train-only ComBat (new batch uncorrected)",
  scope = if (arm == "combat_transductive") "global outcome-blind transductive leakage" else "exact training identities only",
  heldout_expression_used_in_correction_fit = heldout_expression_included,
  heldout_combat_adjusted = if (arm == "combat_transductive") heldout_expression_included else FALSE,
  outcome_columns_read = FALSE,
  batch_source = "outcome-free sample registry",
  reference_batch = NULL,
  mod = NULL,
  par_prior = TRUE,
  prior_plots = FALSE,
  mean_only = FALSE,
  n_samples = nrow(expression),
  n_batches = length(batch_counts),
  n_genes = length(gene_names),
  n_adjusted_genes = sum(adjustable),
  n_skipped_zero_variance_genes = sum(!adjustable),
  identities = list(
    sample_id_sha256 = digest(paste(expression$sample_id, collapse = "\n"), algo = "sha256", serialize = FALSE),
    gene_order_sha256 = digest(paste(gene_names, collapse = "\n"), algo = "sha256", serialize = FALSE),
    batch_vector_sha256 = digest(paste(as.character(batch), collapse = "\n"), algo = "sha256", serialize = FALSE)
  ),
  files = list(
    expression_input_sha256 = digest(file = expression_path, algo = "sha256", serialize = FALSE),
    batches_sha256 = digest(file = batch_path, algo = "sha256", serialize = FALSE),
    expression_output_sha256 = digest(file = output_path, algo = "sha256", serialize = FALSE),
    imputation_medians_sha256 = digest(file = file.path(output_dir, "gene_imputation_medians.csv"), algo = "sha256", serialize = FALSE),
    variance_audit_sha256 = digest(file = file.path(output_dir, "gene_variance_audit.csv"), algo = "sha256", serialize = FALSE)
  )
)
atomic_json(manifest, file.path(output_dir, "combat_manifest.json"))
cat(sprintf("PASS: ComBat adjusted %d/%d genes across %d samples and %d batches\n", sum(adjustable), length(gene_names), nrow(expression), length(batch_counts)))
