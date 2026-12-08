#!/usr/bin/env Rscript
args<-commandArgs(trailingOnly=TRUE)
if(length(args)==0||'--help'%in%args){cat('Usage: glmnet_partition.R MODE PARTITION_JSON OUTPUT_DIR CONFIG_JSON [GRID_OR_SELECTION_JSON]\n');quit(status=0)}
if(!nzchar(Sys.getenv('SLURM_JOB_ID')))stop('Production fitting requires a Slurm allocation')
root<-Sys.getenv('M1000_COMPLETE_ROOT');source(file.path(root,'scripts/glmnet_helpers.R'))
mode<-args[1];part<-read_json(args[2],simplifyVector=TRUE);out<-args[3];cfg<-read_json(args[4],simplifyVector=TRUE)
dir.create(out,recursive=TRUE,showWarnings=FALSE)
if(!startsWith(normalizePath(out),paste0(normalizePath(root),'/')))stop('Output is outside isolated run')
if(as.character(packageVersion('glmnet'))!=cfg$glmnet_version||as.character(packageVersion('survival'))!=cfg$survival_version)stop('Pinned R package version differs')
labels<-read.csv(part$train_labels,stringsAsFactors=FALSE);genes<-read_json(part$genes,simplifyVector=TRUE)
x<-read_matrix(part$train);if(nrow(x)!=nrow(labels))stop('Training registry mismatch')
bic<-identical(mode,'bic');prep<-prepare_features(x,genes=genes,cfg=cfg,bic=bic);rm(x);gc()
tr<-training_contract(labels,part$stratified,bic,cfg=cfg);alpha<-if(bic)cfg$bic$alpha else cfg$alpha
execution_software<-list(R=R.version.string,glmnet=as.character(packageVersion('glmnet')),survival=as.character(packageVersion('survival')))
path_cfg<-cfg;path_software<-execution_software;master_source<-NULL
if(mode=='master'||bic){
  fit<-fit_path(prep$train,tr,cfg,alpha)
}else if(mode=='inner'){
  grid<-read_json(args[5],simplifyVector=TRUE);fit<-fit_path(prep$train,tr,cfg,alpha,lambda=grid$lambda_axis*tr$lambda_factor)
}else if(mode=='final'){
  selected<-read_json(args[5],simplifyVector=TRUE)
  saved<-readRDS(file.path(part$master_directory,'path.rds'))
  if(!identical(saved$contract,prep$contract)||!identical(saved$train_ids,labels$sample_id))stop('Master preprocessing changed')
  if(!is.list(saved$cfg)||!identical(saved$training_contract,tr)||saved$cfg$alpha!=alpha)
    stop('Master training settings or saved configuration changed')
  fit<-saved$fit
  path_cfg<-saved$cfg
  path_software<-if(!is.null(saved$software))saved$software else list(status='not_recorded_in_imported_master')
  master_source<-list(path=file.path(part$master_directory,'path.rds'),reused=TRUE,
                      saved_config=path_cfg,saved_software=path_software,
                      saved_solver_centering=solver_centering_info(fit,compact=TRUE),
                      saved_solver_time=solver_time_info(fit,compact=TRUE))
}else stop('Unknown fit mode')
validate_glmnet_path(fit)
# Final scoring uses its own completed regular path. The strict path is fitted separately.
base<-if(mode=='final')saved else list(fit=fit,contract=prep$contract,train_ids=labels$sample_id,
                                     training_contract=tr,cfg=path_cfg,software=path_software)
base$master_source<-master_source
base$execution_software<-execution_software
base$solver_centering<-solver_centering_info(fit,compact=TRUE)
base$solver_time<-solver_time_info(fit,compact=TRUE)
if(mode=='final'||bic)base$strict_refit_cfg<-cfg
saveRDS(base,file.path(out,'path.rds'),compress=TRUE)
training_audit<-list(train_ids=labels$sample_id,genes=prep$contract$genes,n_training=nrow(labels),
  training_events=sum(labels$event),n_features=ncol(prep$train),alpha=alpha,standardize=TRUE,
  weight_policy=tr$weight_policy,weights=tr$weights,dataset_ids=tr$groups,time_adjustment=tr$time_adjustment,
  lambda_factor=tr$lambda_factor,thresh=path_cfg$thresh,epsnr=path_cfg$epsnr,mxitnr=path_cfg$mxitnr,maxit=path_cfg$maxit,
  path_controls=numerical_controls(path_cfg,fit=fit),solver_centering=solver_centering_info(fit,compact=TRUE),
  solver_time=solver_time_info(fit,compact=TRUE),
  master_source=master_source,
  strict_refit_requested_controls=if(mode=='final'||bic)numerical_controls(cfg,TRUE)else NULL,
  strict_refit_performed=FALSE,path_points=length(fit$lambda),jerr=fit$jerr,npasses=fit$npasses,
  software=path_software,execution_software=execution_software,
  expression_coordinate=if(bic)'log2_source_expression'else'natural_log_source_expression')
write_json_safe(training_audit,file.path(out,'training_audit.json'))
write_json_safe(list(lambda_glmnet=fit$lambda,lambda_axis=fit$lambda/tr$lambda_factor),file.path(out,'lambda_grid.json'))
if(mode=='master')quit(status=0)
if(mode=='inner'){
  valid<-read.csv(part$validation_labels,stringsAsFactors=FALSE)
  target<-apply_features(read_matrix(part$target),prep$contract)
  if(nrow(target)!=nrow(valid))stop('Validation registry mismatch')
  risk<-as.matrix(predict(fit,newx=target,type='link'))
  if(any(!is.finite(risk)))stop('Nonfinite inner risk')
  scores<-validation_deviance(valid,risk,part$stratified);scores$inner_fold<-part$inner_fold
  scores$lambda_axis<-rep(fit$lambda/tr$lambda_factor,length(unique(scores$dataset_id)))
  write.csv(scores,file.path(out,'validation_scores.csv'),row.names=FALSE)
  con<-gzfile(file.path(out,'validation_predictions.csv.gz'),'wt')
  pred<-data.frame(sample_id=rep(valid$sample_id,times=ncol(risk)),grid_index=rep(seq_len(ncol(risk))-1L,each=nrow(valid)),risk=as.vector(risk))
  write.csv(pred,con,row.names=FALSE);close(con)
  quit(status=0)
}
if(bic){
  dev<-(1-fit$dev.ratio)*fit$nulldev;df<-fit$df;ic<-dev+df*log(sum(labels$event))
  eligible<-which(df>0);if(!length(eligible))eligible<-seq_along(ic)
  index<-eligible[which.min(ic[eligible])]
  selection<-list(rule=cfg$bic$selection,grid_index=index-1L,alpha=alpha,lambda=fit$lambda[index],
    bic=ic[index],deviance=dev[index],df=df[index],training_events=sum(labels$event),
    unconstrained_minimum_index=which.min(ic)-1L,null_excluded=any(df>0),inner_cv=FALSE,
    weighting='unit_observation_weights',historical_script_sha256=cfg$bic$historical_source_script_sha256)
  write.csv(data.frame(grid_index=seq_along(ic)-1L,lambda=fit$lambda,deviance=dev,df=df,bic=ic,
    eligible=seq_along(ic)%in%eligible,selected=seq_along(ic)==index),file.path(out,'bic_path.csv'),row.names=FALSE)
}else{
  index<-selected$grid_index+1L
  if(index<1||index>length(fit$lambda))stop('Selected grid point missing')
  selection<-c(selected,list(alpha=alpha,lambda=fit$lambda[index],lambda_axis=fit$lambda[index]/tr$lambda_factor,inner_cv=TRUE))
}
verified<-verified_selection(fit,index,prep$train,labels,tr,cfg,alpha)
training_audit$strict_refit_performed<-TRUE
training_audit$strict_refit_controls<-verified$audit$strict_refit_controls
training_audit$strict_refit_solver_centering<-verified$audit$strict_refit_solver_centering
training_audit$strict_refit_solver_time<-verified$audit$strict_refit_solver_time
training_audit$strict_refit_strategy<-verified$audit$strict_refit_strategy
training_audit$strict_refit_path_points<-verified$audit$strict_refit_path_points
write_json_safe(training_audit,file.path(out,'training_audit.json'))
target<-apply_features(read_matrix(part$target),prep$contract)
ids<-read.csv(part$target_ids,stringsAsFactors=FALSE)$sample_id
if(length(ids)!=nrow(target)||anyDuplicated(ids)||length(intersect(ids,labels$sample_id)))stop('Invalid held-out population')
risk<-as.numeric(predict(fit,newx=target,s=fit$lambda[index],type='link'))
head<-list(path=fit,selected_index=index,lambda=fit$lambda[index],coef=verified$beta,
  preprocessing=prep$contract,train_ids=labels$sample_id,selection=selection,training_contract=tr,
  software=path_software,execution_software=execution_software,path_cfg=path_cfg,
  strict_refit_cfg=cfg,master_source=master_source,solver_centering=solver_centering_info(fit,compact=TRUE),
  strict_refit_strategy=verified$audit$strict_refit_strategy,
  strict_refit_path_points=verified$audit$strict_refit_path_points,
  strict_refit_solver_centering=verified$audit$strict_refit_solver_centering,
  solver_time=solver_time_info(fit,compact=TRUE),strict_refit_solver_time=verified$audit$strict_refit_solver_time)
saveRDS(head,file.path(out,'head.rds'),compress=TRUE)
reloaded<-readRDS(file.path(out,'head.rds'))
replay<-as.numeric(predict(reloaded$path,newx=target,s=reloaded$lambda,type='link'))
direct<-as.numeric(target%*%reloaded$coef)
if(any(!is.finite(risk))||!isTRUE(all.equal(risk,replay,tolerance=1e-12))||max(abs(risk-direct))>1e-8*max(1,max(abs(risk))))stop('Saved-model prediction replay failed')
write.csv(data.frame(sample_id=ids,risk=risk,fold=0),file.path(out,'predictions.csv'),row.names=FALSE)
write.csv(data.frame(gene=prep$contract$genes,coefficient=verified$beta),file.path(out,'coefficients.csv'),row.names=FALSE)
saveRDS(verified$strict,file.path(out,'strict_verification_fit.rds'),compress=TRUE)
write_json_safe(selection,file.path(out,'selection.json'))
write_json_safe(verified$audit,file.path(out,'convergence.json'))
write_json_safe(prep$contract,file.path(out,'preprocessing.json'))
writeLines(capture.output(sessionInfo()),file.path(out,'sessionInfo.txt'))
cat('Completed',mode,'with',ncol(prep$train),'features;',length(ids),'held-out predictions\n')
