#!/usr/bin/env Rscript
# Tiny production-helper checks only; execute inside a genuine CPU allocation.
if(!nzchar(Sys.getenv('SLURM_JOB_ID')))stop('Run this fixture inside a Slurm allocation')
root <- Sys.getenv('M1000_COMPLETE_ROOT')
if(!nzchar(root))stop('Set M1000_COMPLETE_ROOT to the isolated recovery folder')
source(file.path(root,'scripts/glmnet_helpers.R'))
cfg <- read_json(file.path(root,'config/glmnet.json'),simplifyVector=TRUE)
stopifnot(as.character(packageVersion('glmnet'))==cfg$glmnet_version)
expect_error <- function(expr,pattern=NULL) {
  value <- tryCatch({force(expr);NULL},error=function(e)conditionMessage(e))
  if(is.null(value))stop('Expected strict-path rejection did not occur')
  if(!is.null(pattern)&&!grepl(pattern,value,fixed=TRUE))stop(value)
  invisible(value)
}
set.seed(3814)
n <- 64L
x <- matrix(rnorm(n*8L),nrow=n)
groups <- rep(c('A','B'),each=n/2)
x[groups=='B',] <- x[groups=='B',]+3
genes <- paste0('gene',seq_len(ncol(x)))
labels <- data.frame(sample_id=paste0('patient',seq_len(n)),dataset_id=groups,
  time=rep(c(256,256,512,512,1024,2048,4096,8192),n/8),
  event=rep(c(1,0,1,0,1,1,0,1),n/8))
penalties <- c(.4,.2,.1,.05)
results <- list()
for(stratified in c(FALSE,TRUE))for(bic in c(FALSE,TRUE)){
  key <- paste(if(stratified)'stratified'else'pooled',if(bic)'bic'else'main',sep='_')
  prep <- prepare_features(x,genes=genes,cfg=cfg,bic=bic)
  tr <- training_contract(labels,stratified,bic,cfg=cfg)
  alpha <- if(bic)cfg$bic$alpha else cfg$alpha
  untouched <- serialize(list(x=prep$train,tr=tr,cfg=cfg,labels=labels),NULL,version=2)
  fit <- fit_path(prep$train,tr,cfg,alpha,lambda=penalties)
  source_identity <- strict_refit_fit_identity(fit)
  strict <- fit_strict_path(fit,4L,prep$train,tr,cfg,alpha)
  stopifnot(identical(strict$lambda,penalties),
    identical(strict$strict_refit$source_lambda_grid,penalties),
    strict$strict_refit$strategy=='descending_lambda_prefix',
    identical(strict$strict_refit$controls,numerical_controls(cfg,TRUE,strict)))
  # A shared longer strict path must serve every earlier index without fitting.
  checks <- (function(){
    en <- environment(verified_selection);old <- get('fit_path',envir=en)
    on.exit(assign('fit_path',old,envir=en))
    assign('fit_path',function(...)stop('Unexpected extra fit while reusing a strict path'),envir=en)
    lapply(c(1L,2L,4L),function(i){
      checked <- verified_selection(fit,i,prep$train,labels,tr,cfg,alpha,strict=strict)
      stopifnot(identical(checked$beta,as.numeric(fit$beta[,i])),
        checked$audit$strict_refit_target_index==i,
        checked$audit$strict_refit_fitted_through_index==4L,
        checked$audit$strict_refit_path_points==4L,
        identical(checked$audit$strict_refit_lambda_grid,penalties),
        checked$audit$strict_refit_strategy=='descending_lambda_prefix',
        checked$audit$verified)
      checked$audit[c('relative_kkt','strict_refit_kkt',
        'centered_training_prediction_max_difference','prediction_difference_limit')]
    })
  })()
  short <- fit_strict_path(fit,2L,prep$train,tr,cfg,alpha)
  stopifnot(identical(short$lambda,penalties[1:2]))
  default <- verified_selection(fit,3L,prep$train,labels,tr,cfg,alpha)
  stopifnot(identical(default$strict$lambda,penalties[1:3]),
    default$audit$strict_refit_path_points==3L,
    identical(source_identity,strict_refit_fit_identity(fit)),
    identical(untouched,serialize(list(x=prep$train,tr=tr,cfg=cfg,labels=labels),NULL,version=2)))
  roundtrip <- unserialize(serialize(strict,NULL,version=3))
  validate_strict_path(roundtrip,fit,4L,prep$train,tr,cfg,alpha)
  expect_error(validate_strict_path(short,fit,4L,prep$train,tr,cfg,alpha),'does not cover')
  altered_x <- prep$train;altered_x[1,1] <- altered_x[1,1]+1e-7
  expect_error(validate_strict_path(strict,fit,4L,altered_x,tr,cfg,alpha),'identity differs')
  altered_source <- fit;altered_source$beta[1,1] <- altered_source$beta[1,1]+1e-7
  expect_error(validate_strict_path(strict,altered_source,4L,prep$train,tr,cfg,alpha),'identity differs')
  altered_strict <- strict;altered_strict$beta[1,1] <- altered_strict$beta[1,1]+1e-7
  expect_error(validate_strict_path(altered_strict,fit,4L,prep$train,tr,cfg,alpha),'identity differs')
  altered_controls <- cfg;altered_controls$verification_thresh <- cfg$verification_thresh/2
  expect_error(validate_strict_path(strict,fit,4L,prep$train,tr,altered_controls,alpha),'controls differ')
  altered_grid <- fit;altered_grid$lambda[1] <- altered_grid$lambda[1]*1.00001
  expect_error(validate_strict_path(strict,altered_grid,4L,prep$train,tr,cfg,alpha),'grid differs')
  absent <- strict;absent$strict_refit <- NULL
  expect_error(validate_strict_path(absent,fit,4L,prep$train,tr,cfg,alpha),'provenance')
  expect_error(validate_strict_path(strict,fit,4L,prep$train,tr,cfg,alpha+.1),'alpha')
  for(i in c(0,1.5,5,NA_real_))expect_error(fit_strict_path(fit,i,prep$train,tr,cfg,alpha))
  results[[key]] <- checks
}
# The solver's first warning remains fatal under the new prefix strategy.
limited <- cfg;limited$maxit <- 1L
expect_error(fit_strict_path(fit,4L,prep$train,tr,limited,alpha),'warning/error')
cat(toJSON(results,auto_unbox=TRUE,digits=17,pretty=TRUE),'\n')
cat('PASS: exact warm prefixes, shared-path reuse without fitting, direct coefficients, strict controls, identity rejection, and fatal warnings\n')
