#!/usr/bin/env Rscript
suppressPackageStartupMessages({library(timeROC);library(survival)})
args <- commandArgs(trailingOnly=TRUE)
root <- normalizePath(args[[1]],mustWork=TRUE)
source(file.path(root,'scripts','figure_helpers.R'))
x <- read.csv(gzfile(file.path(root,'reports','predictions.csv.gz')),stringsAsFactors=FALSE)
columns <- c('task','branch','cohort','endpoint','time_unit','family','model','state','head','route','correction',
             'source_set','loss_id','bridge_expression_transductive','combat_expression_transductive','source_panel_restricted')
key <- function(d)do.call(paste,c(d[columns],sep='||'))
tcga_horizon <- function(time,event){
 n<-length(time);ts<-sort(time);ev<-sort(time[event==1]);at_risk<-floor(n*.2)
 if(at_risk<1||length(ev)<10||n<10)return(NA_real_)
 lower<-ev[10];h<-min(max(ts[n-at_risk+1],lower),ts[n-10+1])
 if(!is.finite(h)||h<=lower||sum(time>h)<10||sum(event==1&time<=h)<10)return(NA_real_)
 h
}
rows <- list();fold_rows <- list();standardization <- list()
for(indices in split(seq_len(nrow(x)),key(x))){
 p<-x[indices,];risk<-p$risk
 if(anyDuplicated(p$sample_id)||any(!is.finite(risk)))stop('Invalid evaluation identities/risks')
 tcga<-p$branch[1]=='tcga'
 if(tcga)for(f in sort(unique(p$fold))){
  ix<-which(p$fold==f);s<-sd(risk[ix]);constant<-!is.finite(s)||s==0
  a<-p[1,columns];a$fold<-f;a$n<-length(ix);a$mean<-mean(risk[ix]);a$sample_sd<-s;a$constant<-constant
  standardization[[length(standardization)+1]]<-a
  risk[ix]<-if(constant)0 else (risk[ix]-mean(risk[ix]))/s
 }
 horizon<-if(tcga)tcga_horizon(p$time,p$event)else if(p$task[1]=='breast'){
  if(p$cohort[1]=='METABRIC')5667.4625 else if(p$cohort[1]=='SCANB_GSE96058')2070 else stop('Unknown breast test cohort')
 }else if(nrow(p)>=10&&sum(p$event)>=10)pick_horizon(p$time,p$event)else NA_real_
 row<-p[1,columns];row$policy<-'descriptive_test_outcome_derived_horizon';row$horizon<-horizon
 row$n_patients<-nrow(p);row$n_events<-sum(p$event)
 row$n_cases<-if(is.finite(horizon))sum(p$event==1&p$time<=horizon)else NA_integer_
 row$n_future_controls<-if(is.finite(horizon))sum(p$time>horizon)else NA_integer_
 row$estimate<-NA_real_;row$se<-NA_real_;row$ci_low<-NA_real_;row$ci_high<-NA_real_
 row$status<-'not_estimable_under_locked_horizon_policy'
 if(is.finite(horizon)&&row$n_cases>0&&row$n_future_controls>0){
  fit<-timeROC(T=p$time,delta=p$event,marker=risk,cause=1,weighting='marginal',times=horizon,iid=TRUE)
  j<-which.min(abs(fit$times-horizon));row$estimate<-as.numeric(fit$AUC[j]);row$se<-as.numeric(fit$inference$vect_sd_1[j])
  row$ci_low<-row$estimate-1.96*row$se;row$ci_high<-row$estimate+1.96*row$se
  row$status<-if(is.finite(row$estimate))'ok'else 'not_estimable'
 }
 cfun<-function(ix)as.numeric(concordance(Surv(p$time[ix],p$event[ix])~p$risk[ix],reverse=TRUE,timefix=FALSE)$concordance)
 if(tcga){
  values<-vapply(split(seq_len(nrow(p)),p$fold),cfun,0.0)
  row$cindex<-mean(values)
  for(f in names(values)){
   fr<-p[1,columns];fr$fold<-as.integer(f);fr$cindex<-values[[f]]
   fr$n_patients<-sum(p$fold==as.integer(f));fold_rows[[length(fold_rows)+1]]<-fr
  }
 }else row$cindex<-cfun(seq_len(nrow(p)))
 rows[[length(rows)+1]]<-row
}
metrics<-do.call(rbind,rows)
write.csv(metrics,file.path(root,'reports','metrics.csv'),row.names=FALSE)
if(length(fold_rows)){
 write.csv(do.call(rbind,fold_rows),file.path(root,'reports','tcga_cindex_by_fold.csv'),row.names=FALSE)
 write.csv(do.call(rbind,standardization),file.path(root,'reports','tcga_fold_standardization.csv'),row.names=FALSE)
}
for(task in unique(metrics$task))write.csv(metrics[metrics$task==task,],file.path(root,task,'results','metrics.csv'),row.names=FALSE)
cat('Evaluated',nrow(metrics),'model/cohort cells; no model refitting\n')
