#!/usr/bin/env Rscript
# Tiny tests of the native tied-censor fix; no real cohort fitting.
if(!nzchar(Sys.getenv('SLURM_JOB_ID')))stop('Run inside an existing Slurm allocation')
args <- commandArgs(trailingOnly=TRUE)
root <- if(length(args))args[1]else Sys.getenv('M1000_COMPLETE_ROOT')
if(!nzchar(root))stop('Supply the isolated time-safe run root')
source(file.path(root,'scripts/glmnet_helpers.R'))
cfg <- read_json(file.path(root,'config/glmnet.json'),simplifyVector=TRUE)
stopifnot(solver_time_policy(cfg)=='ordered_unique_rank_fraction',
          solver_time_policy(NULL)=='none',
          as.character(packageVersion('glmnet'))==cfg$glmnet_version,
          as.character(packageVersion('survival'))==cfg$survival_version,
          cfg$alpha==.01,cfg$bic$alpha==.5,cfg$bic$observation_weights=='unit',
          cfg$thresh==1e-12,cfg$verification_thresh==1e-14,
          cfg$epsnr==1e-10,cfg$verification_epsnr==1e-12,
          cfg$kkt_relative_tolerance==1e-5,isTRUE(cfg$standardize),
          isTRUE(cfg$bic$standardize),cfg$preprocessing$maximum_genes==0)
Sys.unsetenv('M1000_GLMNET_DIAGNOSTICS')
set.seed(41893)
labels <- data.frame(sample_id=paste0('sample_',seq_len(48)),
  dataset_id=rep(c('A','B'),each=24),
  time=rep(rep(c(0,256,512,1024,2048,8192),each=4),2),
  event=rep(c(1L,0L,1L,0L),12),inner_fold=rep(1:4,12))
labels$event[c(27,35)] <- 0L
x <- sweep(matrix(rnorm(48*5),48,5),2,seq(1,3,length.out=5),'+')
x[c(3,18),2] <- NA_real_
genes <- paste0('gene_',1:5)
target <- matrix(rnorm(3*5),3,5)
original_labels <- labels;original_x <- x;original_target <- target
eta <- rnorm(nrow(labels))
permutation <- sample(seq_len(nrow(labels)))
canonical_deviance <- getFromNamespace('coxnet.deviance2','glmnet')
results <- list();native_bug_seen <- FALSE
for(stratified in c(FALSE,TRUE))for(bic in c(FALSE,TRUE)){
  name <- paste(if(stratified)'stratified'else'pooled',if(bic)'BIC'else'main',sep='_')
  alpha <- if(bic)cfg$bic$alpha else cfg$alpha
  prep <- prepare_features(x,target=target,genes=genes,cfg=cfg,bic=bic)
  old <- training_contract(labels,stratified,bic)
  tr <- training_contract(labels,stratified,bic,cfg=cfg)
  info <- tr$solver_time
  stopifnot(info$type=='ordered_unique_rank_fraction',info$applied,
            info$order_preserved,info$ties_preserved,info$censor_increment_representable,
            info$censor_increment_does_not_cross_next_time,!info$held_out_data_used,
            identical(labels,original_labels),identical(x,original_x),identical(target,original_target),
            identical(tr$groups,old$groups),identical(tr$events,old$events),
            identical(tr$weights,old$weights),identical(tr$lambda_factor,old$lambda_factor),
            identical(tr$time_adjustment,old$time_adjustment),
            identical(as.numeric(tr$y[,'status']),as.numeric(old$y[,'status'])),
            identical(as.numeric(old$y[,'time']),info$original_positive_times),
            identical(as.numeric(tr$y[,'time']),info$solver_times),
            all(info$original_positive_times[labels$time>0]==labels$time[labels$time>0]),
            all(info$original_positive_times[labels$time==0]==if(bic).01 else 128),
            identical(apply_features(x,prep$contract),prep$train))
  # Every risk set is identical, including mixed event/censor ties and zero-time replacement.
  for(group in unique(tr$groups)){
    ix <- which(tr$groups==group)
    stopifnot(identical(outer(old$y[ix,'time'],old$y[ix,'time'],'>='),
                        outer(tr$y[ix,'time'],tr$y[ix,'time'],'>=')))
  }
  reference <- as.numeric(canonical_deviance(pred=eta,y=old$y,weights=tr$weights,std.weights=FALSE))
  native_before <- as.numeric(coxnet.deviance(pred=eta,y=old$y,weights=tr$weights,std.weights=FALSE))
  native_permuted_before <- as.numeric(coxnet.deviance(pred=eta[permutation],
    y=old$y[permutation,,drop=FALSE],weights=tr$weights[permutation],std.weights=FALSE))
  native_after <- as.numeric(coxnet.deviance(pred=eta,y=tr$y,weights=tr$weights,std.weights=FALSE))
  native_bug_seen <- native_bug_seen||abs(native_before-reference)>1e-8
  gp <- coxgrad(eta,old$y,w=tr$weights,std.weights=TRUE)
  gn <- coxgrad(eta,tr$y,w=tr$weights,std.weights=TRUE)
  stopifnot(abs(native_after-reference)<1e-9,max(abs(gp-gn))<1e-12)
  # Native deviance is now invariant to row order and clinical time units.
  permuted <- training_contract(labels[permutation,],stratified,bic,cfg=cfg)
  scaled_labels <- labels;scaled_labels$time <- scaled_labels$time*1000
  scaled <- training_contract(scaled_labels,stratified,bic,cfg=cfg)
  stopifnot(identical(as.numeric(scaled$y[,'time']),as.numeric(tr$y[,'time'])),
    abs(as.numeric(coxnet.deviance(pred=eta[permutation],y=permuted$y,
      weights=permuted$weights,std.weights=FALSE))-reference)<1e-9)
  # These three tiny fits use identical penalties and unchanged preprocessing.
  penalties <- c(.2,.1,.05)
  fit <- fit_path(prep$train,tr,cfg,alpha,lambda=penalties,verification=TRUE)
  reordered <- fit_path(prep$train[permutation,,drop=FALSE],permuted,cfg,alpha,
                       lambda=penalties,verification=TRUE)
  rescaled_time <- fit_path(prep$train,scaled,cfg,alpha,lambda=penalties,verification=TRUE)
  coefficients <- as.matrix(coef(fit))
  permutation_difference <- max(abs(coefficients-as.matrix(coef(reordered))))
  time_unit_difference <- max(abs(coefficients-as.matrix(coef(rescaled_time))))
  stopifnot(permutation_difference<1e-6,time_unit_difference<1e-10,
            identical(fit$lambda,penalties),identical(fit$df,reordered$df),
            identical(fit$df,rescaled_time$df),
            solver_time_info(fit)$type=='ordered_unique_rank_fraction',
            numerical_controls(cfg,TRUE,fit)$solver_time_coordinate=='ordered_unique_rank_fraction')
  risks <- as.matrix(predict(fit,newx=prep$train,type='link'))
  canonical_path <- vapply(seq_len(ncol(risks)),function(i)
    as.numeric(canonical_deviance(pred=risks[,i],y=old$y,weights=tr$weights,std.weights=FALSE)),0.0)
  fitted_path <- (1-fit$dev.ratio)*fit$nulldev
  stopifnot(max(abs(canonical_path-fitted_path))<1e-8)
  if(bic){
    stopifnot(identical(tr$weights,rep(1,nrow(labels))),prep$contract$log2_conversion)
    canonical_bic <- canonical_path+fit$df*log(sum(labels$event))
    saved_bic <- fitted_path+fit$df*log(sum(labels$event))
    stopifnot(max(abs(canonical_bic-saved_bic))<1e-8)
  }
  # Verify automatic lambda_max against the canonical original-time null gradient.
  automatic_cfg <- cfg;automatic_cfg$nlambda <- 5L
  automatic_cfg$lambda_min_ratio_low_dimensional <- .25
  automatic <- fit_path(prep$train,tr,automatic_cfg,alpha,verification=TRUE)
  scales <- getFromNamespace('weighted_mean_sd','glmnet')(prep$train,tr$weights)
  null_gradient <- -coxgrad(rep(0,nrow(labels)),old$y,w=tr$weights,std.weights=TRUE)
  standardized_gradient <- drop(crossprod(sweep(prep$train,2,scales$mean),null_gradient))/scales$sd
  canonical_lambda_max <- max(abs(standardized_gradient))/alpha
  lambda_max_log_error <- abs(log(automatic$lambda[1]/canonical_lambda_max))
  stopifnot(lambda_max_log_error<1e-10)
  verified <- verified_selection(fit,3L,prep$train,labels,tr,cfg,alpha)
  restored <- unserialize(serialize(fit,NULL,version=3))
  risk <- as.numeric(predict(restored,newx=prep$target,s=penalties[3],type='link'))
  stopifnot(verified$audit$verified,
            verified$audit$relative_kkt<cfg$kkt_relative_tolerance,
            verified$audit$strict_refit_kkt<cfg$kkt_relative_tolerance,
            verified$audit$strict_refit_solver_time$type=='ordered_unique_rank_fraction',
            identical(solver_time_info(fit),solver_time_info(restored)),
            max(abs(risk-drop(prep$target%*%verified$beta)))<1e-12,
            is.null(solver_time_info(fit,compact=TRUE)$mapping),
            is.null(solver_time_info(fit,compact=TRUE)$solver_times))
  mismatch <- tryCatch(fit_path(prep$train,old,cfg,alpha,lambda=.05),error=function(e)e)
  stopifnot(inherits(mismatch,'error'),grepl('time policy differs',conditionMessage(mismatch),fixed=TRUE))
  forged <- tr;forged$solver_time$solver_times[1] <- forged$solver_time$solver_times[1]+.01
  stopifnot(inherits(tryCatch(fit_path(prep$train,forged,cfg,alpha,lambda=.05),error=function(e)e),'error'))
  missing <- tr;missing$solver_time <- NULL
  stopifnot(inherits(tryCatch(fit_path(prep$train,missing,cfg,alpha,lambda=.05),error=function(e)e),'error'))
  results[[name]] <- list(status='passed',alpha=alpha,stratified=stratified,
    native_original_deviance_error=native_before-reference,
    native_original_time_permutation_drift=native_permuted_before-native_before,
    encoded_deviance_error=native_after-reference,gradient_max_difference=max(abs(gp-gn)),
    permutation_coefficient_max_difference=permutation_difference,
    time_unit_coefficient_max_difference=time_unit_difference,
    canonical_path_deviance_max_difference=max(abs(canonical_path-fitted_path)),
    automatic_lambda_max_log_error=lambda_max_log_error,
    selected_kkt=verified$audit$relative_kkt,strict_kkt=verified$audit$strict_refit_kkt)
  last_fit <- fit;last_prep <- prep;last_tr <- tr;last_alpha <- alpha
}
stopifnot(native_bug_seen,identical(labels,original_labels))
legacy_cfg <- cfg;legacy_cfg$solver_time_coordinate <- NULL
legacy_fit <- last_fit;legacy_fit$solver_time <- NULL
stopifnot(solver_time_policy(legacy_cfg)=='none',solver_time_info(legacy_fit)$type=='none',
          numerical_controls(cfg,fit=legacy_fit)$solver_time_coordinate=='none',
          numerical_controls(cfg,fit=legacy_fit)$solver_time_coordinate_requested=='ordered_unique_rank_fraction')
invalid <- cfg;invalid$solver_time_coordinate <- 'arbitrary_time_jitter'
stopifnot(inherits(tryCatch(solver_time_policy(invalid),error=function(e)e),'error'))
# Regression for the original misleading error: zero drift must not be reported as failing.
(function(){
  en <- environment(verified_selection)
  old_fit <- get('fit_path',envir=en);old_stationarity <- get('stationarity',envir=en)
  on.exit({assign('fit_path',old_fit,envir=en);assign('stationarity',old_stationarity,envir=en)})
  assign('fit_path',function(...)last_fit,envir=en)
  assign('stationarity',function(...)list(relative_kkt=2e-5),envir=en)
  failure <- tryCatch(verified_selection(last_fit,3L,last_prep$train,labels,last_tr,cfg,last_alpha),error=function(e)e)
  stopifnot(inherits(failure,'error'),grepl('path KKT',conditionMessage(failure),fixed=TRUE),
            grepl('strict-refit KKT',conditionMessage(failure),fixed=TRUE),
            !grepl('prediction drift',conditionMessage(failure),fixed=TRUE))
})()
cat(toJSON(results,auto_unbox=TRUE,digits=17,pretty=TRUE),'\n')
cat('PASS: native Cox tie handling, canonical gradients/BIC, risk sets, time/row invariance, metadata, and failure reporting\n')
