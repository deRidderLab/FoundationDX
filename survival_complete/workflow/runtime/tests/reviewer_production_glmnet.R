#!/usr/bin/env Rscript
# Direct, tiny synthetic checks of production helpers; no Slurm impersonation.
root <- Sys.getenv('M1000_COMPLETE_ROOT')
if(!nzchar(root))stop('Set M1000_COMPLETE_ROOT to the isolated run')
source(file.path(root, "scripts/glmnet_helpers.R"))
cfg <- read_json(file.path(root, "config/glmnet.json"), simplifyVector=TRUE)
stopifnot(as.character(packageVersion("glmnet")) == cfg$glmnet_version)
set.seed(814)
x <- matrix(rnorm(15*6), nrow=15)
x[,4] <- 3
x[1:3,5] <- NA_real_
x[,6] <- NA_real_
genes <- paste0("gene", seq_len(ncol(x)))
target <- matrix(seq_len(12), nrow=2)
target[1,5] <- NA_real_
labels <- data.frame(sample_id=paste0("patient",seq_len(nrow(x))),
    dataset_id=rep(c("A","B"),c(8,7)),
    time=c(0,0,2,2,3,4,5,6,1,2,2,3,3,4,5),
    event=c(1,0,1,1,0,1,0,1,1,0,1,1,0,1,0))
expect_error <- function(expr) {
    value <- tryCatch({force(expr);NULL}, error=function(e) conditionMessage(e))
    if(is.null(value))stop("Expected rejection did not occur")
    value
}
reference <- function(time,event,eta) {
    value <- 0
    gradient <- rep(0,length(eta))
    for(tt in unique(time[event==1])) {
        ei <- which(time==tt & event==1)
        ri <- which(time>=tt)
        z <- max(eta[ri]); re <- exp(eta[ri]-z)
        value <- value-sum(eta[ei])+length(ei)*(z+log(sum(re)))
        gradient[ei] <- gradient[ei]-1
        gradient[ri] <- gradient[ri]+length(ei)*re/sum(re)
    }
    list(loss=value,gradient=gradient)
}

prep <- prepare_features(x,target,genes,cfg)
poison <- target*100000
poison_prep <- prepare_features(x,poison,genes,cfg)
stopifnot(identical(prep$contract,poison_prep$contract),
          identical(prep$train,poison_prep$train),
          identical(prep$target,apply_features(target,prep$contract)),
          identical(prep$contract$indices_zero_based,c(0L,1L,2L,4L)))
bic_prep <- prepare_features(x,target,genes,cfg,bic=TRUE)
stopifnot(max(abs(bic_prep$train-prep$train/log(2))) < 1e-12)
cat("Training-only filtering/imputation and saved-transform replay passed\n")

tr <- training_contract(labels,TRUE,cfg=cfg)
bt <- training_contract(labels,TRUE,bic=TRUE,cfg=cfg)
stopifnot(abs(sum(tr$weights)-nrow(x)) < 1e-12,
          abs(tr$lambda_factor-2/(8/5+7/4)) < 1e-12,
          identical(bt$weights,rep(1,nrow(x))),bt$lambda_factor==1,
          identical(outer(labels$time,labels$time,`>=`),
                    outer(as.numeric(tr$y[,1]),as.numeric(tr$y[,1]),`>=`)))
eta <- seq(-1,1,length.out=nrow(x))
for(g in unique(labels$dataset_id)) {
    ix <- which(labels$dataset_id==g)
    a <- stratum_terms(labels$time[ix],labels$event[ix],eta[ix])
    b <- reference(labels$time[ix],labels$event[ix],eta[ix])
    stopifnot(abs(a$loss-b$loss)<1e-12,max(abs(a$gradient-b$gradient))<1e-12)
}
dv <- validation_deviance(labels,cbind(eta,-eta),TRUE)
for(g in unique(labels$dataset_id)) {
    ix <- which(labels$dataset_id==g)
    expected <- sapply(c(1,-1),function(s)2*reference(labels$time[ix],
        labels$event[ix],s*eta[ix])$loss/sum(labels$event[ix]))
    stopifnot(max(abs(dv$deviance[dv$dataset_id==g]-expected))<1e-12)
}
cat("Time ordering, weights, tied loss/gradient, and equal-cohort CV deviance passed\n")

for(bic in c(FALSE,TRUE)) {
    pp <- if(bic)bic_prep else prep
    tt <- if(bic)bt else tr
    aa <- if(bic)cfg$bic$alpha else cfg$alpha
    fit <- fit_path(pp$train,tt,cfg,aa,lambda=c(.2,.1,.05))
    v <- verified_selection(fit,3,pp$train,labels,tt,cfg,aa)
    beta <- as.numeric(coef(fit,s=.05))
    manual_eta_gradient <- numeric(nrow(x))
    for(g in unique(tt$groups)) {
        ix <- which(tt$groups==g)
        z <- reference(labels$time[ix],labels$event[ix],drop(pp$train[ix,,drop=FALSE]%*%beta))
        manual_eta_gradient[ix] <- z$gradient*tt$weights[ix[1]]/sum(tt$weights)
    }
    mean <- colSums(pp$train*tt$weights)/sum(tt$weights)
    centered <- sweep(pp$train,2,mean)
    scale <- sqrt(colSums(centered^2*tt$weights)/sum(tt$weights))
    grad <- drop(crossprod(centered,manual_eta_gradient))/scale
    bstd <- beta*scale
    kkt <- pmax(abs(grad)-.05*aa,0)
    nz <- beta!=0
    kkt[nz] <- abs(grad[nz]+.05*((1-aa)*bstd[nz]+aa*sign(bstd[nz])))
    stopifnot(abs(v$audit$max_absolute_kkt-max(kkt))<1e-12,
              max(abs(v$audit$weighted_scales-scale))<1e-12)
    cat(if(bic)"BIC" else "Primary", "selected KKT",v$audit$relative_kkt,
        "strict-refit centered prediction drift",v$audit$centered_training_prediction_max_difference,"\n")
}

bad <- labels
bad$event[bad$dataset_id=="B"] <- 0
stopifnot(grepl("no event",expect_error(training_contract(bad,TRUE,cfg=cfg))))
stopifnot(grepl("Invalid",expect_error(positive_times(c(0,-1)))))
tiny_budget <- cfg
tiny_budget$maxit <- 1
stopifnot(grepl("warning/error",expect_error(fit_path(prep$train,tr,tiny_budget,
    cfg$alpha,lambda=c(.001,.0001)))))
cat("No-event strata, negative times, and forced convergence failures were rejected\n")
cat("All production-helper numerical fixtures passed.\n")
