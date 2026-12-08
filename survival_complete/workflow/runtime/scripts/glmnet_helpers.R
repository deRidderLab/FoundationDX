suppressPackageStartupMessages({library(glmnet); library(survival); library(jsonlite)})

write_json_safe <- function(x, path) {
  dir.create(dirname(path), recursive=TRUE, showWarnings=FALSE)
  write_json(x, path, pretty=TRUE, auto_unbox=TRUE, digits=17, null='null', na='null')
}

read_matrix <- function(spec) {
  con <- file(spec$path, 'rb'); on.exit(close(con))
  data <- readBin(con, 'double', n=spec$nrow*spec$ncol, size=8, endian='little')
  if(length(data)!=spec$nrow*spec$ncol)stop('Truncated expression matrix')
  x <- matrix(data, nrow=spec$nrow, ncol=spec$ncol, byrow=TRUE)
  if(any(is.infinite(x)))stop('Infinite expression')
  x
}

prepare_features <- function(train, target=NULL, genes, cfg, bic=FALSE) {
  if(bic){train <- train/log(2); if(!is.null(target))target <- target/log(2)}
  fraction <- colMeans(is.finite(train))
  variance <- apply(train, 2, var, na.rm=TRUE)
  eligible <- is.finite(variance) & variance > (if(bic)0 else cfg$preprocessing$minimum_variance) &
              fraction >= (if(bic)0 else cfg$preprocessing$minimum_finite_fraction)
  keep <- which(eligible)
  if(length(keep)<2)stop('Fewer than two eligible training features')
  train <- train[,keep,drop=FALSE]
  medians <- apply(train,2,median,na.rm=TRUE)
  if(any(!is.finite(medians)))stop('Nonfinite training medians')
  for(j in seq_along(keep))train[!is.finite(train[,j]),j] <- medians[j]
  if(!is.null(target)){
    target <- target[,keep,drop=FALSE]
    for(j in seq_along(keep))target[!is.finite(target[,j]),j] <- medians[j]
  }
  colnames(train) <- genes[keep]
  if(!is.null(target))colnames(target) <- genes[keep]
  list(train=train,target=target,contract=list(indices_zero_based=keep-1L, genes=genes[keep],
    medians=medians, source_width=length(genes), log2_conversion=bic,
    minimum_finite_fraction=if(bic)0 else cfg$preprocessing$minimum_finite_fraction,
    minimum_variance=if(bic)0 else cfg$preprocessing$minimum_variance, maximum_genes=0,
    standardization='glmnet_weighted_training_population_sd', n_training=nrow(train)))
}

apply_features <- function(x, contract) {
  if(ncol(x)!=contract$source_width)stop('Scoring feature width changed')
  if(contract$log2_conversion)x <- x/log(2)
  x <- x[,contract$indices_zero_based+1L,drop=FALSE]
  for(j in seq_len(ncol(x)))x[!is.finite(x[,j]),j] <- contract$medians[j]
  colnames(x) <- contract$genes
  x
}

positive_times <- function(time, historical=FALSE) {
  if(any(!is.finite(time))||any(time<0))stop('Invalid survival times')
  result <- time
  eps <- if(historical)0.01 else if(any(time>0))min(time[time>0])/2 else 1
  if(historical&&any(time==0)&&any(time>0 & time<=eps))stop('Historical zero-time replacement would change ordering')
  result[time==0] <- eps
  if(any(result<=0)||!identical(order(time,method='radix'),order(result,method='radix')))
    stop('Zero-time adjustment failed to preserve order')
  list(time=result, zero_count=sum(time==0), replacement=eps,
       policy=if(historical)'historical_zero_to_0.01; positive_times_unchanged; ordering_checked'else'zero_to_half_smallest_positive_training_time; positive_times_unchanged')
}

solver_time_policy <- function(cfg=NULL) {
  policy <- if(is.null(cfg$solver_time_coordinate))'none'else cfg$solver_time_coordinate
  if(length(policy)!=1L||!is.character(policy)||is.na(policy)||
     !policy%in%c('none','ordered_unique_rank_fraction'))stop('Unsupported solver time coordinate')
  policy
}

solver_time_transform <- function(time, cfg=NULL) {
  if(!length(time)||any(!is.finite(time))||any(time<=0))stop('Solver time input must be finite and positive')
  policy <- solver_time_policy(cfg)
  original <- sort(unique(time))
  values <- if(policy=='none')original else seq_along(original)/(length(original)+1)
  encoded <- as.numeric(values[match(time,original)])
  order_preserved <- identical(order(time,method='radix'),order(encoded,method='radix'))
  ties_preserved <- identical(duplicated(time),duplicated(encoded))&&
                    (length(values)==1L||all(diff(values)>0))
  if(!order_preserved||!ties_preserved)stop('Solver time encoding changed an ordering or tie')
  info <- list(type=policy,applied=policy!='none',requested_policy=policy,
    original_positive_times=as.numeric(time),solver_times=encoded,
    mapping=data.frame(original_positive_time=as.numeric(original),solver_time=as.numeric(values)),
    n_training=length(time),unique_time_count=length(original),
    order_preserved=order_preserved,ties_preserved=ties_preserved,
    clinical_times_unchanged=TRUE,training_only=TRUE,held_out_data_used=FALSE,
    zero_time_adjustment_precedes_encoding=TRUE)
  if(policy!='none'){
    increment <- 100*.Machine$double.eps
    next_time <- c(values[-1L],1)
    represented <- all(values+increment>values)
    no_crossing <- all(values+increment<next_time)
    if(any(encoded<=0)||any(encoded>=1)||!represented||!no_crossing)
      stop('Solver time coordinate cannot preserve the native censor-time increment safely')
    info$censor_increment <- increment
    info$censor_increment_representable <- represented
    info$censor_increment_does_not_cross_next_time <- no_crossing
    info$minimum_gap_after_censor_increment <- min(next_time-values-increment)
    info$definition <- 'rank among distinct positive training times divided by (number of distinct times + 1)'
    info$interpretation <- 'solver-only monotone time coordinate; original clinical times retained for evaluation'
  }
  list(time=encoded,info=info)
}

compact_solver_time <- function(info) {
  if(!is.null(info$original_positive_times))info$original_positive_time_range <- range(info$original_positive_times)
  if(!is.null(info$solver_times))info$solver_time_range <- range(info$solver_times)
  info[c('original_positive_times','solver_times','mapping')] <- NULL
  if(isTRUE(info$applied))info$full_transform_storage <- 'training_contract$solver_time and associated glmnet fit RDS: $solver_time'
  info
}

validate_solver_time <- function(info, n=NULL) {
  if(!is.list(info)||length(info$type)!=1L||!is.character(info$type)||is.na(info$type)||
     !info$type%in%c('none','ordered_unique_rank_fraction')||
     !identical(info$applied,info$type!='none'))stop('Invalid saved solver time metadata')
  if(!is.null(info$solver_times)){
    if((!is.null(n)&&length(info$solver_times)!=n)||
       length(info$solver_times)!=length(info$original_positive_times)||
       any(!is.finite(info$solver_times))||any(info$solver_times<=0)||
       any(!is.finite(info$original_positive_times))||any(info$original_positive_times<=0))
      stop('Invalid saved solver time vectors')
  }
  if(isTRUE(info$applied)&&(!isTRUE(info$order_preserved)||!isTRUE(info$ties_preserved)||
     !isTRUE(info$censor_increment_representable)||
     !isTRUE(info$censor_increment_does_not_cross_next_time)))stop('Saved solver time invariants failed')
  if(isTRUE(info$applied)){
    if(is.null(info$solver_times)||is.null(info$original_positive_times)||!is.data.frame(info$mapping))
      stop('Saved solver time mapping is missing')
    expected <- solver_time_transform(info$original_positive_times,
      list(solver_time_coordinate=info$type))$info
    if(!identical(info$solver_times,expected$solver_times)||!identical(info$mapping,expected$mapping)||
       !identical(as.numeric(info$n_training),as.numeric(expected$n_training))||
       !identical(as.numeric(info$unique_time_count),as.numeric(expected$unique_time_count)))
      stop('Saved solver time mapping does not match the original positive times')
  }else if(!is.null(info$solver_times)&&!identical(info$solver_times,info$original_positive_times))
    stop('Unencoded solver time metadata changed the original positive times')
  invisible(info)
}

solver_time_info <- function(fit, compact=FALSE) {
  info <- fit$solver_time
  if(is.null(info))return(list(type='none',applied=FALSE,
    provenance='legacy_fit_without_solver_time_metadata'))
  validate_solver_time(info,fit$nobs)
  if(compact)compact_solver_time(info)else info
}

training_contract <- function(labels, stratified, bic=FALSE, cfg=NULL) {
  if(any(!labels$event %in% c(0,1))||anyDuplicated(labels$sample_id))stop('Invalid outcomes/IDs')
  groups <- if(stratified)as.character(labels$dataset_id)else rep('pooled',nrow(labels))
  events <- tapply(labels$event,groups,sum)
  if(any(events<1))stop('Training stratum has no event')
  raw_weights <- 1/as.numeric(events[groups])
  factor <- length(events)/sum(raw_weights)
  weights <- if(bic)rep(1,nrow(labels))else raw_weights*nrow(labels)/sum(raw_weights)
  adjustment <- positive_times(labels$time,historical=bic)
  coordinate <- solver_time_transform(adjustment$time,cfg)
  y <- Surv(coordinate$time,labels$event)
  if(stratified)y <- stratifySurv(y,groups)
  list(y=y,groups=groups,weights=weights,lambda_factor=if(bic)1 else factor,
       events=events,time_adjustment=adjustment[c('zero_count','replacement','policy')],
       solver_time=coordinate$info,
       weight_policy=if(bic)'historical_unit_observation_weights'else'normalized_inverse_training_stratum_events_sum_N')
}

set_controls <- function(cfg, verification=FALSE) {
  glmnet.control(factory=TRUE)
  glmnet.control(epsnr=if(verification)cfg$verification_epsnr else cfg$epsnr,
                 mxitnr=cfg$mxitnr,fdev=cfg$fdev,devmax=cfg$devmax,mnlam=cfg$mnlam)
}

solver_centering_policy <- function(cfg) {
  policy <- if(is.null(cfg$solver_centering))'none'else cfg$solver_centering
  if(length(policy)!=1L||!is.character(policy)||is.na(policy)||
     !policy%in%c('none','weighted_training_mean',
       'within_risk_stratum_preserve_original_weighted_scale'))stop('Unsupported solver centering policy')
  policy
}

compact_solver_centering <- function(info) {
  info$training_features <- length(info$feature_order)
  if(!is.null(info$stratum_means))info$training_strata <- rownames(info$stratum_means)
  info$original_excluded_count <- length(info$original_excluded_indices_one_based)
  info$new_invariant_excluded_count <- length(info$new_invariant_excluded_indices_one_based)
  if(!is.null(info$coefficient_divisors))info$coefficient_divisor_range <- range(info$coefficient_divisors)
  info[c('training_means','original_weighted_sd','coefficient_divisors','stratum_means',
         'training_groups','feature_order','original_excluded_indices_one_based',
         'new_invariant_excluded_indices_one_based')] <- NULL
  if(isTRUE(info$applied))info$full_transform_storage <- 'associated glmnet fit RDS: $solver_centering'
  info
}

solver_centering_info <- function(fit, compact=FALSE) {
  info <- fit$solver_centering
  if(is.null(info))return(list(type='none',applied=FALSE,
    provenance='legacy_fit_without_solver_centering_metadata',
    prediction_coordinate='uncentered_prepared_expression'))
  if(!is.list(info)||length(info$type)!=1L||!is.character(info$type)||is.na(info$type)||
     !info$type%in%c('none','weighted_training_mean','within_risk_stratum_preserve_original_weighted_scale')||
     !identical(info$applied,info$type!='none'))
    stop('Invalid saved solver centering metadata')
  if(isTRUE(info$applied)&&(length(info$training_means)!=nrow(fit$beta)||
     any(!is.finite(info$training_means))))stop('Invalid saved solver centering means')
  if(isTRUE(info$applied)&&!is.null(info$feature_order)&&
     !identical(info$feature_order,rownames(fit$beta)))stop('Saved solver centering feature order changed')
  if(identical(info$type,'within_risk_stratum_preserve_original_weighted_scale')){
    if(length(info$original_weighted_sd)!=nrow(fit$beta)||any(!is.finite(info$original_weighted_sd))||
       any(info$original_weighted_sd<0)||length(info$coefficient_divisors)!=nrow(fit$beta)||
       any(!is.finite(info$coefficient_divisors))||any(info$coefficient_divisors<=0)||
       !is.matrix(info$stratum_means)||ncol(info$stratum_means)!=nrow(fit$beta)||
       any(!is.finite(info$stratum_means)))stop('Invalid saved within-risk-stratum transform')
  }
  if(compact)compact_solver_centering(info)else info
}

center_solver_features <- function(x, tr, cfg) {
  policy <- solver_centering_policy(cfg)
  # A linear-risk offset constant within each stratum cancels from its Cox
  # likelihood. Preserve the ORIGINAL weighted scale to preserve the penalty.
  apply <- policy!='none'&&inherits(tr$y,'stratifySurv')&&
           length(unique(tr$groups))>1L
  info <- list(type=if(apply)policy else'none',applied=apply,
    requested_policy=policy,scope='stratified_cox_with_multiple_risk_strata',
    provenance='prepared_training_matrix_and_training_weights_only',
    training_only=TRUE,held_out_data_used=FALSE,
    prediction_coordinate='uncentered_prepared_expression',
    statistical_standardization='glmnet_original_weighted_training_population_sd',
    solver_standardize=TRUE)
  if(!apply){
    info$reason <- if(policy=='none')'disabled'else'not_multiple_stratified_risk_sets'
    return(list(x=x,info=info,standardize=TRUE,exclude=integer(),beta_divisor=NULL))
  }
  if(length(tr$weights)!=nrow(x)||any(!is.finite(tr$weights))||any(tr$weights<=0)||
     any(!is.finite(x)))stop('Invalid prepared training matrix or centering weights')
  means <- drop(crossprod(tr$weights,x)/sum(tr$weights))
  if(any(!is.finite(means)))stop('Nonfinite solver centering means')
  info$training_means <- as.numeric(means)
  info$feature_order <- colnames(x)
  info$weight_policy <- tr$weight_policy
  if(policy=='weighted_training_mean')
    return(list(x=sweep(x,2,means),info=info,standardize=TRUE,exclude=integer(),beta_divisor=NULL))
  # Match the pinned glmnet implementation exactly, including its variance floor.
  weighted_mean_sd <- getFromNamespace('weighted_mean_sd','glmnet')
  original <- weighted_mean_sd(x,tr$weights)
  if(any(!is.finite(original$sd))||any(original$sd<0))stop('Invalid original weighted scales')
  original_excluded <- which(original$sd==0)
  divisors <- original$sd; divisors[original_excluded] <- 1
  groups <- unique(as.character(tr$groups))
  stratum_means <- matrix(NA_real_,length(groups),ncol(x),dimnames=list(groups,colnames(x)))
  work <- x
  for(group in groups){
    ix <- which(tr$groups==group)
    stratum_means[group,] <- drop(crossprod(tr$weights[ix],x[ix,,drop=FALSE])/sum(tr$weights[ix]))
    work[ix,] <- sweep(x[ix,,drop=FALSE],2,stratum_means[group,])
  }
  work <- sweep(work,2,divisors,'/')
  newly_excluded <- setdiff(which(weighted_mean_sd(work,tr$weights)$sd==0),original_excluded)
  invariant <- vapply(newly_excluded,function(j)all(vapply(groups,function(group){
    values <- x[tr$groups==group,j]
    all(values==values[1])
  },TRUE)),TRUE)
  if(any(!invariant))stop(paste('Within-risk solver transform would exclude genuinely varying features:',
    paste(head(newly_excluded[!invariant],20),collapse=',')))
  info$training_means <- as.numeric(original$mean)
  info$original_weighted_sd <- as.numeric(original$sd)
  info$coefficient_divisors <- as.numeric(divisors)
  info$stratum_means <- stratum_means
  info$training_groups <- as.character(tr$groups)
  info$original_excluded_indices_one_based <- as.integer(original_excluded)
  info$new_invariant_excluded_indices_one_based <- as.integer(newly_excluded)
  info$weighted_variance_floor <- 10*.Machine$double.eps
  info$scale_implementation <- paste0('glmnet ',packageVersion('glmnet'),' weighted_mean_sd')
  info$solver_standardize <- FALSE
  info$coefficient_rescaling <- 'all returned beta rows divided by original weighted SD; excluded SD=0 uses divisor 1'
  info$exact_refit_prediction <- 'prohibited; request saved lambda predictions or refit through fit_path'
  list(x=work,info=info,standardize=FALSE,
       exclude=sort(unique(c(original_excluded,newly_excluded))),beta_divisor=divisors)
}

# Automatic predict(..., exact=TRUE) refitting would bypass solver time encoding
# and/or coefficient rescaling.
# Production scoring uses original prepared X at stored lambda values.
predict.m1000_raw_coxnet <- function(object, ..., exact=FALSE) {
  if(!identical(exact,FALSE))stop('exact=TRUE is prohibited for a transformed solver fit; refit through fit_path')
  NextMethod('predict',exact=FALSE)
}

numerical_controls <- function(cfg, verification=FALSE, fit=NULL) {
  actual <- if(is.null(fit))NULL else solver_centering_info(fit)
  list(thresh=if(verification)cfg$verification_thresh else cfg$thresh,
       epsnr=if(verification)cfg$verification_epsnr else cfg$epsnr,
       mxitnr=cfg$mxitnr,maxit=cfg$maxit,fdev=cfg$fdev,devmax=cfg$devmax,
       mnlam=cfg$mnlam,nlambda=cfg$nlambda,
       lambda_min_ratio_high_dimensional=cfg$lambda_min_ratio_high_dimensional,
       lambda_min_ratio_low_dimensional=cfg$lambda_min_ratio_low_dimensional,
       solver_centering=if(is.null(fit))solver_centering_policy(cfg)else actual$type,
       solver_centering_requested=solver_centering_policy(cfg),
       solver_time_coordinate=if(is.null(fit))solver_time_policy(cfg)else solver_time_info(fit)$type,
       solver_time_coordinate_requested=solver_time_policy(cfg),
       statistical_standardize=cfg$standardize,
       solver_standardize=if(is.null(fit))NULL else if(is.null(actual$solver_standardize))cfg$standardize else actual$solver_standardize)
}

solver_frame_value <- function(en, name) {
  if(exists(name,envir=en,inherits=FALSE))get(name,envir=en,inherits=FALSE)else NULL
}

solver_warning_context <- function(w) {
  frames <- Filter(function(en)exists('lambda',en,inherits=FALSE)&&
                     exists('conv',en,inherits=FALSE),sys.frames())
  en <- if(length(frames))frames[[length(frames)]]else emptyenv()
  list(event='warning',message=conditionMessage(w),lambda=solver_frame_value(en,'lambda'),
       outer_iterations=solver_frame_value(en,'iter'),converged=solver_frame_value(en,'conv'),
       objective=solver_frame_value(en,'obj_val'),
       previous_objective=solver_frame_value(en,'obj_val_old'))
}

start_solver_diagnostics <- function(cfg, alpha, x, verification, lambda, centering, solver_time) {
  directory <- Sys.getenv('M1000_GLMNET_DIAGNOSTICS')
  if(!nzchar(directory))return(NULL)
  centering <- compact_solver_centering(centering)
  solver_time <- compact_solver_time(solver_time)
  root <- Sys.getenv('M1000_COMPLETE_ROOT')
  if(!nzchar(root))stop('Missing isolated run for solver diagnostics')
  root <- normalizePath(root,mustWork=TRUE)
  if(!startsWith(directory,paste0(root,'/'))||'..'%in%strsplit(directory,'/',fixed=TRUE)[[1]])
    stop('Solver diagnostics must be inside the isolated run')
  ancestor <- directory
  while(!dir.exists(ancestor))ancestor <- dirname(ancestor)
  ancestor <- normalizePath(ancestor,mustWork=TRUE)
  if(ancestor!=root&&!startsWith(ancestor,paste0(root,'/')))stop('Diagnostic ancestor escapes isolated run')
  dir.create(directory,recursive=TRUE,showWarnings=FALSE)
  directory <- normalizePath(directory,mustWork=TRUE)
  if(inherits(get('cox.fit',envir=asNamespace('glmnet')),'functionWithTrace'))
    stop('Unexpected existing cox.fit instrumentation')
  state <- new.env(parent=emptyenv())
  state$call <- 0L
  state$started <- Sys.time()
  state$id <- paste0(Sys.getpid(),'_',format(state$started,'%Y%m%dT%H%M%OS6'),
                     if(verification)'_strict'else'_path')
  state$write <- function(event) {
    event$fit_id <- state$id
    event$time <- format(Sys.time(),tz='UTC',usetz=TRUE)
    event$elapsed_seconds <- as.numeric(difftime(Sys.time(),state$started,units='secs'))
    cat(toJSON(event,auto_unbox=TRUE,digits=17,null='null',na='null'),'\n',
        file=file.path(directory,'solver_events.jsonl'),append=TRUE)
  }
  state$enter <- function(en) {
    state$call <- state$call+1L
    assign('.m1000_solver_call',state$call,envir=en)
    state$write(list(event='lambda_start',call=state$call,
                     lambda=solver_frame_value(en,'lambda'),alpha=solver_frame_value(en,'alpha')))
  }
  state$exit <- function(en,value) {
    fit <- if(is.list(value))value else solver_frame_value(en,'fit')
    if(!is.list(fit))fit <- list()
    state$write(list(event='lambda_end',call=solver_frame_value(en,'.m1000_solver_call'),
      lambda=solver_frame_value(en,'lambda'),outer_iterations=solver_frame_value(en,'iter'),
      converged=solver_frame_value(en,'conv'),jerr=fit$jerr,npasses=fit$npasses,
      objective=solver_frame_value(en,'obj_val'),
      previous_objective=solver_frame_value(en,'obj_val_old')))
  }
  previous <- getOption('m1000.glmnet.trace')
  options(m1000.glmnet.trace=state)
  suppressMessages(trace('cox.fit',where=asNamespace('glmnet'),
    tracer=quote(getOption('m1000.glmnet.trace')$enter(environment())),
    exit=quote(getOption('m1000.glmnet.trace')$exit(environment(),
               tryCatch(returnValue(),error=function(e)NULL))),print=FALSE))
  state$close <- function() {
    suppressMessages(untrace('cox.fit',where=asNamespace('glmnet')))
    options(m1000.glmnet.trace=previous)
  }
  state$failure <- function(message,warnings) {
    controls <- numerical_controls(cfg,verification)
    controls$solver_centering <- centering$type
    controls$solver_standardize <- centering$solver_standardize
    write_json_safe(list(status='failed',fit_id=state$id,message=message,warnings=warnings,
      alpha=alpha,verification=verification,controls=controls,
      solver_centering=centering,solver_time=solver_time),
      file.path(directory,paste0(state$id,'_failure.json')))
  }
  controls <- numerical_controls(cfg,verification)
  controls$solver_centering <- centering$type
  controls$solver_standardize <- centering$solver_standardize
  state$write(list(event='path_start',alpha=alpha,verification=verification,
    training_n=nrow(x),features=ncol(x),requested_lambda=lambda,
    controls=controls,solver_centering=centering,solver_time=solver_time))
  state
}

validate_glmnet_path <- function(fit, requested_lambda=NULL) {
  if(!is.null(fit$jerr)&&(!is.finite(fit$jerr)||fit$jerr!=0))
    stop(paste('glmnet warning/error: jerr',fit$jerr))
  if(!length(fit$lambda)||any(!is.finite(fit$lambda))||any(fit$lambda<=0))stop('Invalid penalty path')
  if(is.null(fit$beta)||ncol(fit$beta)!=length(fit$lambda))stop('Missing or incomplete path coefficients')
  coefficients <- if(inherits(fit$beta,'sparseMatrix'))fit$beta@x else as.numeric(fit$beta)
  if(any(!is.finite(coefficients))||length(fit$dev.ratio)!=length(fit$lambda)||
     any(!is.finite(fit$dev.ratio))||length(fit$nulldev)!=1||!is.finite(fit$nulldev))
    stop('Nonfinite coefficients or deviances in penalty path')
  if(!is.null(requested_lambda)&&(length(requested_lambda)!=length(fit$lambda)||
     max(abs(log(requested_lambda/fit$lambda)))>1e-10))stop('Requested penalty path was truncated or changed')
  invisible(fit)
}

fit_path <- function(x, tr, cfg, alpha, lambda=NULL, verification=FALSE) {
  set_controls(cfg,verification)
  time_info <- tr$solver_time
  if(is.null(time_info))time_info <- list(type='none',applied=FALSE,
    provenance='legacy_training_contract_without_solver_time_metadata')
  validate_solver_time(time_info,nrow(x))
  if(time_info$type!=solver_time_policy(cfg))
    stop('Training contract solver time policy differs from fit config; pass cfg to training_contract')
  if(!is.null(time_info$solver_times)&&
     !identical(as.numeric(tr$y[,'time']),time_info$solver_times))
    stop('Training response differs from its recorded solver time coordinate')
  solver <- center_solver_features(x,tr,cfg)
  diagnostics <- start_solver_diagnostics(cfg,alpha,x,verification,lambda,solver$info,time_info)
  if(!is.null(diagnostics))on.exit(diagnostics$close(),add=TRUE)
  warnings <- list()
  args <- list(x=solver$x,y=tr$y,family='cox',alpha=alpha,standardize=solver$standardize,weights=tr$weights,
               thresh=if(verification)cfg$verification_thresh else cfg$thresh,maxit=cfg$maxit)
  if(length(solver$exclude))args$exclude <- solver$exclude
  if(is.null(lambda)){
    args$nlambda <- cfg$nlambda
    args$lambda.min.ratio <- if(nrow(x)<ncol(x))cfg$lambda_min_ratio_high_dimensional else cfg$lambda_min_ratio_low_dimensional
  }else args$lambda <- lambda
  fit <- tryCatch({
    value <- withCallingHandlers(do.call(glmnet,args),warning=function(w){
      item <- solver_warning_context(w)
      warnings[[length(warnings)+1L]] <<- item
      if(!is.null(diagnostics))diagnostics$write(item)
      stop(paste('glmnet warning/error:',conditionMessage(w)),call.=FALSE)
    })
    if(!is.null(solver$beta_divisor)){
      feature_names <- dimnames(value$beta)
      value$beta <- Matrix::Diagonal(x=1/solver$beta_divisor)%*%value$beta
      dimnames(value$beta) <- feature_names
      if(!identical(as.integer(Matrix::colSums(value$beta!=0)),as.integer(value$df)))
        stop('Coefficient rescaling changed the number of nonzero coefficients')
    }
    if(!is.null(solver$beta_divisor)||isTRUE(time_info$applied))
      class(value) <- unique(c('m1000_raw_coxnet',class(value)))
    value$solver_centering <- solver$info
    value$solver_time <- time_info
    validate_glmnet_path(value,lambda)
    solver_centering_info(value)
    solver_time_info(value)
    value
  },error=function(e){
    if(!is.null(diagnostics)){
      diagnostics$write(list(event='path_error',message=conditionMessage(e)))
      diagnostics$failure(conditionMessage(e),warnings)
    }
    stop(e)
  })
  if(!is.null(diagnostics))diagnostics$write(list(event='path_end',status='passed',
    jerr=fit$jerr,npasses=fit$npasses,path_points=length(fit$lambda),lambda=fit$lambda))
  fit
}

logadd <- function(a,b) {m<-max(a,b);if(!is.finite(m))return(m);m+log(exp(a-m)+exp(b-m))}
logcumsum <- function(x){out<-numeric(length(x));s<--Inf;for(i in seq_along(x)){s<-logadd(s,x[i]);out[i]<-s};out}

# Independent Breslow calculation: censoring at an event time remains in the risk set.
stratum_terms <- function(time,event,eta) {
  o <- order(time,decreasing=TRUE,method='radix'); t<-time[o]; e<-event[o]; z<-eta[o]
  sizes <- rle(t)$lengths; ends<-cumsum(sizes); group<-rep(seq_along(sizes),sizes)
  logden <- logcumsum(z)[ends]; deaths<-as.numeric(rowsum(e,group,reorder=FALSE))
  loss <- -sum(e*z)+sum(deaths*logden)
  q <- ifelse(deaths>0,log(deaths)-logden,-Inf)
  logtail <- rev(logcumsum(rev(q)))
  g <- exp(z+logtail[group])-e; grad<-numeric(length(e));grad[o]<-g
  list(loss=loss,gradient=grad)
}

validation_deviance <- function(labels, risks, stratified) {
  groups <- if(stratified)as.character(labels$dataset_id)else rep('pooled',nrow(labels))
  result<-list()
  for(group in unique(groups)){
    i<-which(groups==group);E<-sum(labels$event[i]);if(E<1)stop('Validation stratum has no events')
    d<-vapply(seq_len(ncol(risks)),function(k)2*stratum_terms(labels$time[i],labels$event[i],risks[i,k])$loss/E,0.0)
    result[[group]]<-data.frame(dataset_id=group,grid_index=seq_along(d)-1L,deviance=d,n=length(i),events=E)
  }
  do.call(rbind,result)
}

stationarity <- function(x,labels,tr,beta,lambda,alpha) {
  eta<-drop(x%*%beta); gradient_eta<-numeric(nrow(x));loss<-0
  for(group in unique(tr$groups)){
    ix<-which(tr$groups==group);terms<-stratum_terms(labels$time[ix],labels$event[ix],eta[ix])
    w<-tr$weights[ix[1]];if(max(abs(tr$weights[ix]-w))>1e-12)stop('Weights vary inside risk stratum')
    gradient_eta[ix]<-w*terms$gradient/nrow(x);loss<-loss+w*terms$loss/nrow(x)
  }
  meansd<-getFromNamespace('weighted_mean_sd','glmnet')(x,tr$weights)
  mean<-meansd$mean;centered<-sweep(x,2,mean);scale<-meansd$sd
  if(any(!is.finite(scale))||any(scale<0))stop('Invalid standardization scale')
  excluded<-scale==0
  if(any(beta[excluded]!=0))stop('Original glmnet-excluded feature has a nonzero coefficient')
  divisor<-scale;divisor[excluded]<-1
  zbeta<-beta*scale;g<-drop(crossprod(centered,gradient_eta))/divisor;g[excluded]<-0
  residual<-pmax(abs(g)-lambda*alpha,0)
  nz<-beta!=0;residual[nz]<-abs(g[nz]+lambda*((1-alpha)*zbeta[nz]+alpha*sign(zbeta[nz])))
  norm<-max(1,max(abs(g)),lambda)
  list(relative_kkt=max(residual)/norm,max_absolute_kkt=max(residual),gradient_normalizer=norm,
       objective=loss+lambda*((1-alpha)/2*sum(zbeta^2)+alpha*sum(abs(zbeta))),
       weighted_means=mean,weighted_scales=scale,
       original_excluded_indices_one_based=as.integer(which(excluded)),
       coordinate='original_prepared_expression_with_original_glmnet_weighted_scales')
}

# Strict verification repeats the saved descending penalty prefix. This retains
# glmnet's ordinary warm starts while keeping the objective, exact penalties,
# strict tolerances, and fatal-warning policy unchanged. A checked coefficient
# is always a stored column: neither prediction interpolation nor exact=TRUE
# (which would bypass our solver coordinates) is used here.
strict_refit_hash <- function(value) {
  if(!requireNamespace('digest',quietly=TRUE))stop('Strict path authentication requires the digest package')
  digest::digest(value,algo='sha256',serialize=TRUE,serializeVersion=2)
}

strict_refit_fit_identity <- function(fit) {
  strict_refit_hash(list(lambda=as.numeric(fit$lambda),beta=fit$beta,
    df=as.integer(fit$df),dev.ratio=as.numeric(fit$dev.ratio),nulldev=fit$nulldev,
    npasses=fit$npasses,jerr=fit$jerr,dim=fit$dim,nobs=fit$nobs,
    solver_centering=solver_centering_info(fit),solver_time=solver_time_info(fit)))
}

strict_refit_source <- function(fit,index,x,tr,cfg,alpha) {
  validate_glmnet_path(fit)
  grid <- as.numeric(fit$lambda)
  if(length(index)!=1L||!is.numeric(index)||!is.finite(index)||index!=as.integer(index)||
     index<1L||index>length(grid))stop('Invalid strict-refit target index')
  index <- as.integer(index)
  if(length(grid)>1L&&any(diff(grid)>=0))stop('Strict-refit source penalties must be strictly descending')
  if(length(alpha)!=1L||!is.finite(alpha)||alpha<0||alpha>1)stop('Invalid strict-refit alpha')
  if(ncol(x)!=nrow(fit$beta)||nrow(x)!=length(tr$weights)||
     nrow(x)!=length(tr$groups)||any(!is.finite(x)))stop('Strict-refit training matrix differs in shape or validity')
  if(!is.null(rownames(fit$beta))&&!is.null(colnames(x))&&
     !identical(rownames(fit$beta),colnames(x)))stop('Strict-refit training feature order differs')
  recorded_alpha <- fit$call$alpha
  if(is.numeric(recorded_alpha)&&!identical(as.numeric(recorded_alpha),as.numeric(alpha)))
    stop('Strict-refit alpha differs from the source fit')
  time_info <- tr$solver_time
  if(is.null(time_info))time_info <- list(type='none',applied=FALSE,
    provenance='legacy_training_contract_without_solver_time_metadata')
  validate_solver_time(time_info,nrow(x))
  if(time_info$type!=solver_time_policy(cfg)||!identical(solver_time_info(fit),time_info))
    stop('Strict-refit source solver time differs from the training contract or config')
  list(index=index,grid=grid,prefix=grid[seq_len(index)],
    training_identity_sha256=strict_refit_hash(list(x=x,training_contract=tr)),
    source_fit_identity_sha256=strict_refit_fit_identity(fit))
}

fit_strict_path <- function(fit,index,x,tr,cfg,alpha) {
  source <- strict_refit_source(fit,index,x,tr,cfg,alpha)
  strict <- fit_path(x,tr,cfg,alpha,lambda=source$prefix,verification=TRUE)
  if(!identical(as.numeric(strict$lambda),source$prefix))
    stop('Strict refit did not retain the exact saved lambda prefix')
  if(!identical(solver_centering_info(strict),solver_centering_info(fit))||
     !identical(solver_time_info(strict),solver_time_info(fit)))
    stop('Strict refit changed solver coordinates from the source fit')
  strict$strict_refit <- list(strategy='descending_lambda_prefix',
    target_index=source$index,path_points=length(source$prefix),
    source_lambda_grid=source$grid,lambda_grid=source$prefix,alpha=as.numeric(alpha),
    controls=numerical_controls(cfg,TRUE,strict),
    training_identity_sha256=source$training_identity_sha256,
    source_fit_identity_sha256=source$source_fit_identity_sha256,
    fit_identity_sha256=strict_refit_fit_identity(strict),
    identity_algorithm='sha256_R_serialization_v2',
    identity_implementation=paste0('digest ',packageVersion('digest')),
    training_only=TRUE,outer_test_used_for_convergence=FALSE)
  strict
}

# Authenticate an existing strict path, including one fitted through a later
# index, before reusing any coefficient. This function never performs a fit.
validate_strict_path <- function(strict,fit,index,x,tr,cfg,alpha) {
  source <- strict_refit_source(fit,index,x,tr,cfg,alpha)
  validate_glmnet_path(strict)
  info <- strict$strict_refit
  if(!is.list(info)||!identical(info$strategy,'descending_lambda_prefix')||
     !identical(info$identity_algorithm,'sha256_R_serialization_v2')||
     !isTRUE(info$training_only)||!identical(info$outer_test_used_for_convergence,FALSE))
    stop('Missing or invalid strict-refit provenance')
  endpoint <- info$target_index
  if(length(endpoint)!=1L||!is.numeric(endpoint)||!is.finite(endpoint)||
     endpoint!=as.integer(endpoint)||endpoint<source$index||endpoint>length(source$grid))
    stop('Strict path does not cover the requested saved index')
  endpoint <- as.integer(endpoint)
  exact_prefix <- source$grid[seq_len(endpoint)]
  if(!identical(as.numeric(info$source_lambda_grid),source$grid)||
     !identical(as.numeric(info$lambda_grid),exact_prefix)||
     !identical(as.numeric(strict$lambda),exact_prefix)||
     !identical(as.integer(info$path_points),endpoint))
    stop('Strict-refit source or exact prefix grid differs')
  if(!identical(info$alpha,as.numeric(alpha))||
     !identical(info$controls,numerical_controls(cfg,TRUE,strict)))
    stop('Strict-refit alpha or numerical controls differ')
  if(!identical(info$training_identity_sha256,source$training_identity_sha256)||
     !identical(info$source_fit_identity_sha256,source$source_fit_identity_sha256)||
     !identical(info$fit_identity_sha256,strict_refit_fit_identity(strict)))
    stop('Strict-refit training, source, or fitted-coefficient identity differs')
  if(!identical(solver_centering_info(strict),solver_centering_info(fit))||
     !identical(solver_time_info(strict),solver_time_info(fit)))
    stop('Strict-refit solver coordinates differ from its source')
  invisible(source$index)
}

verified_selection <- function(fit,index,x,labels,tr,cfg,alpha,strict=NULL) {
  if(is.null(strict))strict <- fit_strict_path(fit,index,x,tr,cfg,alpha)
  index <- validate_strict_path(strict,fit,index,x,tr,cfg,alpha)
  lambda<-fit$lambda[index];beta<-as.numeric(fit$beta[,index])
  beta2<-as.numeric(strict$beta[,index])
  a<-drop(x%*%beta);b<-drop(x%*%beta2);a<-a-mean(a);b<-b-mean(b)
  drift<-max(abs(a-b));limit<-cfg$prediction_stability_atol+cfg$prediction_stability_rtol*max(1,max(abs(b)))
  audit<-stationarity(x,labels,tr,beta,lambda,alpha)
  check<-stationarity(x,labels,tr,beta2,lambda,alpha)
  failures <- character()
  if(!is.finite(audit$relative_kkt)||audit$relative_kkt>cfg$kkt_relative_tolerance)
    failures <- c(failures,sprintf('path KKT %.3g (limit %.3g)',audit$relative_kkt,cfg$kkt_relative_tolerance))
  if(!is.finite(check$relative_kkt)||check$relative_kkt>cfg$kkt_relative_tolerance)
    failures <- c(failures,sprintf('strict-refit KKT %.3g (limit %.3g)',check$relative_kkt,cfg$kkt_relative_tolerance))
  if(!is.finite(drift)||drift>limit)
    failures <- c(failures,sprintf('prediction drift %.3g (limit %.3g)',drift,limit))
  if(length(failures))stop(paste('Selected fit failed checks:',paste(failures,collapse='; ')))
  list(beta=beta,audit=c(audit,list(strict_refit_kkt=check$relative_kkt,centered_training_prediction_max_difference=drift,
    prediction_difference_limit=limit,strict_refit_nonzero=sum(beta2!=0),selected_nonzero=sum(beta!=0),
    strict_refit_strategy=strict$strict_refit$strategy,
    strict_refit_target_index=index,strict_refit_fitted_through_index=strict$strict_refit$target_index,
    strict_refit_path_points=length(strict$lambda),
    strict_refit_source_lambda_grid=strict$strict_refit$source_lambda_grid,
    strict_refit_lambda_grid=as.numeric(strict$lambda),
    strict_refit_training_identity_sha256=strict$strict_refit$training_identity_sha256,
    strict_refit_source_fit_identity_sha256=strict$strict_refit$source_fit_identity_sha256,
    strict_refit_fit_identity_sha256=strict$strict_refit$fit_identity_sha256,
    strict_refit_controls=numerical_controls(cfg,TRUE,strict),
    strict_refit_solver_centering=solver_centering_info(strict,compact=TRUE),
    strict_refit_solver_time=solver_time_info(strict,compact=TRUE),
    verified=TRUE,outer_test_used_for_convergence=FALSE)),strict=strict)
}
