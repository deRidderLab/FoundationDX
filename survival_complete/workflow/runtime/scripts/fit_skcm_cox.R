#!/usr/bin/env Rscript
# Replay the historical TCGA Cox protocols on one fixed outer fold.
suppressPackageStartupMessages({library(glmnet); library(survival); library(jsonlite)})
args <- commandArgs(trailingOnly = TRUE)
spec <- fromJSON(args[[1]])
out <- args[[2]]
head <- args[[3]]
fold <- as.integer(args[[4]])
training_events <- fromJSON(args[[5]], simplifyVector = FALSE)
stopifnot(as.character(packageVersion("glmnet")) == "5.0")
stopifnot(head %in% c("cox", "cox_bic"), fold %in% 1:5)

read_matrix <- function(item) {
  conn <- file(item$path, "rb")
  on.exit(close(conn))
  values <- readBin(conn, "double", n = item$nrow * item$ncol, endian = "little")
  stopifnot(length(values) == item$nrow * item$ncol)
  matrix(values, item$nrow, item$ncol, byrow = TRUE)
}

train <- read_matrix(spec$train)
test <- read_matrix(spec$target)
labs <- read.csv(spec$train_labels, stringsAsFactors = FALSE)
ids <- read.csv(spec$target_ids, stringsAsFactors = FALSE)$sample_id
genes <- fromJSON(spec$genes)
stopifnot(length(genes) == ncol(train), ncol(train) == ncol(test),
          nrow(labs) == nrow(train), length(ids) == nrow(test),
          length(intersect(ids, labs$sample_id)) == 0,
          all(labs$event %in% c(0L, 1L)), all(is.finite(labs$time)), all(labs$time >= 0))

bic <- identical(head, "cox_bic")
alpha <- if (bic) 0.5 else 0.01
if (bic) {
  train <- log2(train + 1)
  test <- log2(test + 1)
}
variances <- apply(train, 2L, var, na.rm = TRUE)
keep <- which(is.finite(variances) & variances > 0)
stopifnot(length(keep) > 1)
train <- train[, keep, drop = FALSE]
test <- test[, keep, drop = FALSE]
colnames(train) <- colnames(test) <- genes[keep]
medians <- apply(train, 2L, median, na.rm = TRUE)
for (j in seq_along(medians)) {
  train[is.na(train[, j]), j] <- medians[j]
  test[is.na(test[, j]), j] <- medians[j]
}
stopifnot(all(is.finite(train)), all(is.finite(test)))

# Apply the historical fitting-only time adjustment. Exports use canonical PFS.
time <- ifelse(labs$time == 0, 0.01, labs$time)
y <- Surv(time, labs$event)
events <- sum(labs$event)
stopifnot(events > 0)

make_foldid <- function(event) {
  folds <- integer(length(event))
  for (group in unique(event)) {
    ix <- which(event == group)
    folds[ix] <- sample(rep(1:3, length.out = length(ix)))
  }
  folds
}
foldid <- integer()
if (!bic) {
  # Preserve the RNG sequence of one standalone five-fold execution, including on resume.
  set.seed(1)
  for (k in seq_len(fold)) foldid <- make_foldid(unlist(training_events[[k]]))
  stopifnot(identical(as.integer(unlist(training_events[[fold]])), as.integer(labs$event)),
            length(unique(foldid)) == 3)
}
warnings <- character()
fit <- withCallingHandlers(
  if (bic) {
    glmnet(train, y, family = "cox", alpha = alpha, standardize = TRUE, cox.ties = "breslow")
  } else {
    cv.glmnet(train, y, family = "cox", alpha = alpha, standardize = TRUE,
              type.measure = "deviance", grouped = TRUE, foldid = foldid, cox.ties = "breslow")
  },
  warning = function(w) {
    warnings <<- c(warnings, conditionMessage(w))
    invokeRestart("muffleWarning")
  }
)
path <- if (bic) fit else fit$glmnet.fit
if (path$jerr != 0L || any(grepl("converg|error code|returned solutions|numerical", warnings,
                                 ignore.case = TRUE))) {
  stop("Historical glmnet fitting failed: jerr=", path$jerr, " warnings=", paste(warnings, collapse = " | "))
}
if (bic) {
  lambdas <- path$lambda
  df <- path$df
  objective <- (1 - path$dev.ratio) * path$nulldev + path$df * log(events)
  eligible <- which(path$df > 0)
  if (!length(eligible)) eligible <- seq_along(path$lambda)
  selected <- eligible[which.min(objective[eligible])]
  lambda <- path$lambda[selected]
} else {
  lambdas <- fit$lambda
  df <- path$df[match(lambdas, path$lambda)]
  lambda <- fit$lambda.min
  selected <- match(lambda, lambdas)
  objective <- fit$cvm
}
stopifnot(length(selected) == 1, is.finite(lambda), lambda > 0,
          !is.na(selected), is.finite(objective[selected]), all(is.finite(df)))

predict_link <- function(object) {
  if (bic) as.numeric(predict(object, newx = test, s = lambda, type = "link"))
  else as.numeric(predict(object, newx = test, s = "lambda.min", type = "link"))
}
beta <- as.numeric(coef(path, s = lambda))
risk <- predict_link(fit)
model_path <- file.path(out, "head.rds")
saveRDS(list(fit = fit, keep = keep, genes = genes[keep], medians = medians, lambda = lambda,
             foldid = foldid, transform = if (bic) "log2p1" else "linear_TPM"), model_path)
saved <- readRDS(model_path)
stopifnot(all(is.finite(risk)), identical(risk, predict_link(saved$fit)),
          isTRUE(all.equal(as.numeric(test %*% beta), risk, tolerance = 1e-9)))
write.csv(data.frame(sample_id = ids, risk = risk, fold = fold),
          file.path(out, "predictions.csv"), row.names = FALSE)
write.csv(data.frame(lambda = lambdas, objective = objective, df = df),
          file.path(out, "lambda_path.csv"), row.names = FALSE)
write_json(list(alpha = alpha, lambda = lambda, df = unname(df[selected]), ties = "breslow",
                criterion = if (bic) "BIC_nonzero_preferred" else "grouped_deviance_lambda.min",
                fit_time_zero_to_0_01 = sum(labs$time == 0), inner_foldid = foldid,
                jerr = path$jerr, warnings = warnings, replay = TRUE),
           file.path(out, "selection.json"), auto_unbox = TRUE, pretty = TRUE, digits = 17)
writeLines(capture.output(sessionInfo()), file.path(out, "sessionInfo.txt"))
