#!/usr/bin/env Rscript
# Tiny numerical-equivalence test. Run inside an existing Slurm CPU allocation.
if(!nzchar(Sys.getenv('SLURM_JOB_ID')))stop('Run this fixture inside a Slurm allocation')
args <- commandArgs(trailingOnly=TRUE)
root <- if(length(args))args[1]else Sys.getenv('M1000_COMPLETE_ROOT')
if(!nzchar(root))stop('Supply the isolated run root')
source(file.path(root,'scripts/glmnet_helpers.R'))
cfg <- read_json(file.path(root,'config/glmnet.json'),simplifyVector=TRUE)
stopifnot(as.character(packageVersion('glmnet'))==cfg$glmnet_version,
          as.character(packageVersion('survival'))==cfg$survival_version,
          cfg$family=='cox',cfg$alpha==.01,isTRUE(cfg$standardize),
          cfg$thresh==1e-12,cfg$verification_thresh==1e-14,
          cfg$epsnr==1e-10,cfg$verification_epsnr==1e-12,
          cfg$maxit==1000000,cfg$kkt_relative_tolerance==1e-5,
          cfg$nlambda==100,cfg$fdev==1e-5,cfg$devmax==.999,cfg$mnlam==5,
          cfg$lambda_min_ratio_high_dimensional==.01,
          cfg$lambda_min_ratio_low_dimensional==.0001,
          cfg$bic$alpha==.5,isTRUE(cfg$bic$standardize),
          cfg$bic$observation_weights=='unit',
          cfg$bic$criterion=='(1-dev.ratio)*nulldev + df*log(actual_training_events)',
          cfg$bic$null_candidate_policy=='exclude_when_any_nonzero_candidate_exists',
          cfg$preprocessing$imputation=='training_median',
          cfg$preprocessing$maximum_genes==0,
          solver_centering_policy(cfg)=='within_risk_stratum_preserve_original_weighted_scale')
Sys.unsetenv('M1000_GLMNET_DIAGNOSTICS')
# Give the uncentered reference ample iterations; production settings stay intact.
reference_cfg <- cfg; reference_cfg$mxitnr <- 10000L
reference_cfg$solver_centering <- 'none'
centered_cfg <- reference_cfg; centered_cfg$solver_centering <- 'weighted_training_mean'
set.seed(8821)
x <- sweep(matrix(rnorm(32*4),32,4),2,c(1,1.5,2,2.5),'+')
x[c(2,7),2] <- NA_real_
genes <- paste0('g',1:4)
labels <- data.frame(sample_id=paste0('s',1:32),
  dataset_id=rep(c('A','B'),c(20,12)),
  time=sample(rep(1:8,4)),event=rep(c(1,1,0,1),8))
original_x <- x
for(bic in c(FALSE,TRUE)){
  prep <- prepare_features(x,genes=genes,cfg=cfg,bic=bic)
  # Even extreme held-out expression cannot alter fitted preprocessing or means.
  with_target <- prepare_features(x,target=matrix(1e12,2,4),genes=genes,cfg=cfg,bic=bic)
  stopifnot(identical(prep$train,with_target$train),identical(prep$contract,with_target$contract),
            identical(x,original_x),identical(apply_features(x,prep$contract),prep$train))
  tr <- training_contract(labels,TRUE,bic,cfg=cfg)
  alpha <- if(bic)cfg$bic$alpha else cfg$alpha
  if(bic)stopifnot(identical(tr$weights,rep(1,nrow(x))))
  mu <- drop(crossprod(tr$weights,prep$train)/sum(tr$weights))
  shifted <- center_solver_features(prep$train,tr,centered_cfg)
  stopifnot(shifted$info$type=='weighted_training_mean',isTRUE(shifted$info$applied),
            !shifted$info$held_out_data_used,isTRUE(shifted$info$training_only),
            identical(shifted$info$feature_order,genes),
            max(abs(mu-shifted$info$training_means))<1e-12,
            identical(prep$train,with_target$train))
  mu2 <- drop(crossprod(tr$weights,shifted$x)/sum(tr$weights))
  sd1 <- sqrt(colSums(sweep(prep$train,2,mu)^2*tr$weights)/sum(tr$weights))
  sd2 <- sqrt(colSums(sweep(shifted$x,2,mu2)^2*tr$weights)/sum(tr$weights))
  stopifnot(max(abs(sd1-sd2))<1e-12,max(abs(mu2))<1e-12)
  a <- fit_path(prep$train,tr,reference_cfg,alpha,lambda=c(1,.5,.2),verification=TRUE)
  b <- fit_path(prep$train,tr,centered_cfg,alpha,lambda=c(1,.5,.2),verification=TRUE)
  stopifnot(solver_centering_info(a)$type=='none',solver_centering_info(b)$type=='weighted_training_mean',
            numerical_controls(centered_cfg,TRUE,b)$solver_centering=='weighted_training_mean')
  ba <- as.numeric(coef(a,s=.2)); bb <- as.numeric(coef(b,s=.2))
  ka <- stationarity(prep$train,labels,tr,ba,.2,alpha)
  kb <- stationarity(prep$train,labels,tr,bb,.2,alpha)
  pa <- as.numeric(predict(a,newx=prep$train,s=.2,type='link'))
  pb <- as.numeric(predict(b,newx=prep$train,s=.2,type='link'))
  ps <- as.numeric(predict(b,newx=shifted$x,s=.2,type='link'))
  drift <- max(abs((pa-mean(pa))-(pb-mean(pb))))
  shift_error <- max(abs(pb-ps-sum(mu*bb)))
  restored <- unserialize(serialize(b,NULL,version=3))
  replay <- as.numeric(predict(restored,newx=prep$train,s=.2,type='link'))
  stopifnot(max(abs(ba-bb))<1e-5,drift<1e-5,shift_error<1e-12,
            max(abs(pb-drop(prep$train%*%bb)))<1e-12,identical(pb,replay),
            ka$relative_kkt<1e-5,kb$relative_kkt<1e-5,
            abs(a$nulldev-b$nulldev)<1e-12,max(abs(a$dev.ratio-b$dev.ratio))<1e-8,
            identical(solver_centering_info(b),solver_centering_info(restored)))
  # The derived automatic lambda grid and historical training BIC are invariant.
  ca <- reference_cfg; ca$nlambda <- 5L; ca$lambda_min_ratio_low_dimensional <- .25
  cb <- ca; cb$solver_centering <- 'weighted_training_mean'
  aa <- fit_path(prep$train,tr,ca,alpha,verification=TRUE)
  ab <- fit_path(prep$train,tr,cb,alpha,verification=TRUE)
  ic_a <- (1-aa$dev.ratio)*aa$nulldev+aa$df*log(sum(labels$event))
  ic_b <- (1-ab$dev.ratio)*ab$nulldev+ab$df*log(sum(labels$event))
  eligible_a <- which(aa$df>0); if(!length(eligible_a))eligible_a <- seq_along(ic_a)
  eligible_b <- which(ab$df>0); if(!length(eligible_b))eligible_b <- seq_along(ic_b)
  stopifnot(max(abs(log(aa$lambda/ab$lambda)))<1e-12,identical(aa$df,ab$df),
            max(abs(ic_a-ic_b))<1e-7,
            identical(eligible_a[which.min(ic_a[eligible_a])],eligible_b[which.min(ic_b[eligible_b])]))
  verified <- verified_selection(b,3L,prep$train,labels,tr,centered_cfg,alpha)
  stopifnot(verified$audit$verified,
            verified$audit$strict_refit_controls$solver_centering=='weighted_training_mean',
            identical(solver_centering_info(verified$strict)$training_means,as.numeric(mu)))
  legacy <- a; legacy$solver_centering <- NULL
  old_cfg <- reference_cfg; old_cfg$solver_centering <- NULL
  stopifnot(solver_centering_policy(old_cfg)=='none',solver_centering_info(legacy)$type=='none',
            numerical_controls(centered_cfg,fit=legacy)$solver_centering=='none',
            numerical_controls(centered_cfg,fit=legacy)$solver_centering_requested=='weighted_training_mean')
  cat(toJSON(list(branch=if(bic)'historical_BIC'else'main',status='passed',
    coefficient_max_difference=max(abs(ba-bb)),centered_prediction_max_difference=drift,
    original_kkt=ka$relative_kkt,centered_kkt=kb$relative_kkt,
    constant_risk_shift_error=shift_error,automatic_lambda_log_difference=max(abs(log(aa$lambda/ab$lambda))),
    historical_BIC_max_difference=max(abs(ic_a-ic_b)),held_out_data_used=FALSE),
    auto_unbox=TRUE,digits=17),'\n')
}
within_cfg <- reference_cfg
within_cfg$solver_centering <- 'within_risk_stratum_preserve_original_weighted_scale'
# Include an invariant stratum contrast and an originally excluded tiny feature.
# Main filtering removes the tiny feature; historical BIC retains it for glmnet.
within_x <- cbind(x,stratum_constant=ifelse(labels$dataset_id=='A',2,5),
                 original_tiny=seq_len(nrow(x))*1e-10)
within_genes <- c(genes,'stratum_constant','original_tiny')
for(bic in c(FALSE,TRUE)){
  prep <- prepare_features(within_x,genes=within_genes,cfg=cfg,bic=bic)
  tr <- training_contract(labels,TRUE,bic,cfg=cfg);alpha <- if(bic)cfg$bic$alpha else cfg$alpha
  work <- center_solver_features(prep$train,tr,within_cfg)
  info <- work$info
  original <- getFromNamespace('weighted_mean_sd','glmnet')(prep$train,tr$weights)
  stopifnot(identical(info$original_weighted_sd,as.numeric(original$sd)),
            identical(info$original_excluded_indices_one_based,as.integer(which(original$sd==0))),
            identical(info$new_invariant_excluded_indices_one_based,5L),
            identical(info$feature_order,prep$contract$genes),!work$standardize,
            identical(rownames(info$stratum_means),unique(tr$groups)),
            identical(colnames(info$stratum_means),prep$contract$genes),
            !info$held_out_data_used,isTRUE(info$training_only))
  if(bic)stopifnot(identical(info$original_excluded_indices_one_based,6L),work$beta_divisor[6]==1)
  a <- fit_path(prep$train,tr,centered_cfg,alpha,lambda=c(1,.5,.2),verification=TRUE)
  b <- fit_path(prep$train,tr,within_cfg,alpha,lambda=c(1,.5,.2),verification=TRUE)
  ba <- as.numeric(coef(a,s=.2));bb <- as.numeric(coef(b,s=.2))
  pa <- as.numeric(predict(a,newx=prep$train,s=.2,type='link'))
  pb <- as.numeric(predict(b,newx=prep$train,s=.2,type='link'))
  solver_risk <- drop(work$x%*%(bb*work$beta_divisor))
  offsets <- drop(info$stratum_means[tr$groups,,drop=FALSE]%*%bb)
  kkt_a <- stationarity(prep$train,labels,tr,ba,.2,alpha)
  kkt_b <- stationarity(prep$train,labels,tr,bb,.2,alpha)
  restored <- unserialize(serialize(b,NULL,version=3))
  stopifnot(max(abs(ba-bb))<1e-5,max(abs(pa-pb))<1e-5,
            max(abs(pb-solver_risk-offsets))<1e-12,
            identical(rownames(b$beta),prep$contract$genes),identical(dimnames(a$beta),dimnames(b$beta)),
            identical(a$df,b$df),bb[5]==0,
            max(abs(pb-drop(prep$train%*%bb)))<1e-12,
            identical(pb,as.numeric(predict(restored,newx=prep$train,s=.2,type='link'))),
            identical(solver_centering_info(restored),solver_centering_info(b)),
            kkt_a$relative_kkt<1e-5,kkt_b$relative_kkt<1e-5,
            abs(kkt_a$objective-kkt_b$objective)<1e-8,
            abs(a$nulldev-b$nulldev)<1e-12)
  if(bic)stopifnot(bb[6]==0,identical(kkt_b$original_excluded_indices_one_based,6L))
  compact <- solver_centering_info(b,compact=TRUE)
  stopifnot(is.null(compact$stratum_means),is.null(compact$original_weighted_sd),
            compact$training_features==ncol(prep$train),compact$new_invariant_excluded_count==1L,
            !compact$solver_standardize)
  forbidden <- tryCatch(predict(b,newx=prep$train,s=.2,exact=TRUE),error=function(e)e)
  stopifnot(inherits(forbidden,'error'),grepl('exact=TRUE is prohibited',conditionMessage(forbidden),fixed=TRUE))
  ca <- centered_cfg;ca$nlambda <- 5L;ca$lambda_min_ratio_low_dimensional <- .25
  cb <- ca;cb$solver_centering <- within_cfg$solver_centering
  aa <- fit_path(prep$train,tr,ca,alpha,verification=TRUE)
  ab <- fit_path(prep$train,tr,cb,alpha,verification=TRUE)
  ic_a <- (1-aa$dev.ratio)*aa$nulldev+aa$df*log(sum(labels$event))
  ic_b <- (1-ab$dev.ratio)*ab$nulldev+ab$df*log(sum(labels$event))
  eligible_a <- which(aa$df>0);if(!length(eligible_a))eligible_a <- seq_along(ic_a)
  eligible_b <- which(ab$df>0);if(!length(eligible_b))eligible_b <- seq_along(ic_b)
  stopifnot(max(abs(log(aa$lambda/ab$lambda)))<1e-12,identical(aa$df,ab$df),
            max(abs(ic_a-ic_b))<1e-7,
            identical(eligible_a[which.min(ic_a[eligible_a])],eligible_b[which.min(ic_b[eligible_b])]))
  verified <- verified_selection(b,3L,prep$train,labels,tr,within_cfg,alpha)
  stopifnot(verified$audit$verified,
            verified$audit$strict_refit_controls$solver_centering==within_cfg$solver_centering,
            !verified$audit$strict_refit_controls$solver_standardize,
            identical(solver_centering_info(verified$strict)$stratum_means,info$stratum_means),
            verified$audit$coordinate=='original_prepared_expression_with_original_glmnet_weighted_scales')
  # Retained real variation must never disappear through the solver's variance floor.
  bad <- cbind(prep$train,newly_tiny=ifelse(labels$dataset_id=='A',2,5)+seq_len(nrow(x))*1e-10)
  guarded <- tryCatch(center_solver_features(bad,tr,within_cfg),error=function(e)e)
  stopifnot(inherits(guarded,'error'),grepl('genuinely varying features',conditionMessage(guarded),fixed=TRUE))
  cat(toJSON(list(branch=if(bic)'historical_BIC_within_risk'else'main_within_risk',status='passed',
    coefficient_max_difference=max(abs(ba-bb)),raw_prediction_max_difference=max(abs(pa-pb)),
    relative_kkt=kkt_b$relative_kkt,objective_difference=abs(kkt_a$objective-kkt_b$objective),
    per_stratum_offset_error=max(abs(pb-solver_risk-offsets)),
    automatic_lambda_log_difference=max(abs(log(aa$lambda/ab$lambda))),
    BIC_max_difference=max(abs(ic_a-ic_b)),original_excluded=info$original_excluded_indices_one_based,
    invariant_excluded=info$new_invariant_excluded_indices_one_based,
    held_out_data_used=FALSE),auto_unbox=TRUE,digits=17),'\n')
}
pooled <- training_contract(labels,FALSE,FALSE,cfg=cfg)
unstratified <- center_solver_features(prepare_features(x,genes=genes,cfg=cfg)$train,pooled,within_cfg)
single_labels <- labels; single_labels$dataset_id <- 'one'
single <- training_contract(single_labels,TRUE,FALSE,cfg=cfg)
one_stratum <- center_solver_features(prepare_features(x,genes=genes,cfg=cfg)$train,single,within_cfg)
stopifnot(unstratified$info$type=='none',one_stratum$info$type=='none')
invalid <- centered_cfg; invalid$solver_centering <- 'per_dataset_training_mean'
stopifnot(inherits(tryCatch(solver_centering_policy(invalid),error=function(e)e),'error'))
cat('PASS: solver-only centering, historical settings, saved prediction replay, and legacy audit guards\n')
