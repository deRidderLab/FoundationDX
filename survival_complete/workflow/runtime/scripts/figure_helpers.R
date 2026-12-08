pick_horizon = function(time, event, at_risk_frac = 0.2, min_ev = 10, 
    min_at_risk = 10) {
    n = length(time)
    ts = sort(time)
    h_frac = ts[n - floor(n * at_risk_frac) + 1]
    ev = sort(time[event == 1])
    if (length(ev) < min_ev) 
        return(NA)
    lower = ev[min_ev]
    upper = ts[n - min_at_risk + 1]
    h = min(max(h_frac, lower), upper)
    if (!is.finite(h) || h <= lower) 
        return(NA)
    h
}
tdauc = function(time, event, risk, horizon) {
    out = timeROC(T = time, delta = event, marker = risk, cause = 1, 
        times = horizon, iid = TRUE)
    j = which.min(abs(out$times - horizon))
    auc = as.numeric(out$AUC[j])
    se = as.numeric(out$inference$vect_sd_1[j])
    c(auc = auc, se = se, lo = auc - 1.96 * se, hi = auc + 1.96 * 
        se)
    print(c(auc = auc, se = se, lo = auc - 1.96 * se, hi = auc + 
        1.96 * se))
}
weighted_pooled_auc_iv <- function(auc, se) {
    w <- 1/se^2
    pooled_auc <- sum(w * auc, na.rm = T)/sum(w, na.rm = T)
    pooled_se <- sqrt(1/sum(w, na.rm = T))
    data.frame(auc = pooled_auc, se = pooled_se, lo = pooled_auc - 
        1.96 * pooled_se, hi = pooled_auc + 1.96 * pooled_se)
}
