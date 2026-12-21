import numpy as np
from scipy.stats import pearsonr, spearmanr, gaussian_kde

def evaluate_shift_correlation(true_wt, true_pert, ensemble_wt, ensemble_pert, ko_idx):
    """
    Evaluates the correlation of the state shift (Delta X) caused by perturbation.
    
    true_wt: (N,) true wild-type steady state
    true_pert: (N,) true perturbed steady state
    ensemble_wt: (M, N) ensemble wild-type steady states
    ensemble_pert: (M, N) ensemble perturbed steady states
    ko_idx: index of the knocked-out node (excluded from correlation)
    """
    # True shift
    delta_true = true_pert - true_wt
    
    # Ensemble shift (properly paired)
    # Assuming ensemble_pert and ensemble_wt are ordered pairs from the same matrices
    delta_ensemble = ensemble_pert - ensemble_wt
    mean_delta_ensemble = delta_ensemble.mean(axis=0)
    
    # Mask out the knocked-out node
    mask = np.ones(len(delta_true), dtype=bool)
    mask[ko_idx] = False
    
    dt = delta_true[mask]
    de = mean_delta_ensemble[mask]
    
    if len(np.unique(dt)) > 1 and len(np.unique(de)) > 1:
        pearson_corr, _ = pearsonr(dt, de)
    else:
        pearson_corr = np.nan
        
    spearman_corr, _ = spearmanr(dt, de)
    
    return {
        "pearson_shift": pearson_corr,
        "spearman_shift": spearman_corr
    }

def evaluate_calibration(true_pert, ensemble_pert, ko_idx, alpha=0.05):
    """
    Evaluates if the true perturbed state falls within the ensemble's confidence intervals.
    """
    mask = np.ones(len(true_pert), dtype=bool)
    mask[ko_idx] = False
    
    # Calculate bounds over the ensemble distribution
    lower_bound = np.percentile(ensemble_pert, (alpha / 2) * 100, axis=0)
    upper_bound = np.percentile(ensemble_pert, (1 - alpha / 2) * 100, axis=0)
    
    within_bounds = (true_pert >= lower_bound) & (true_pert <= upper_bound)
    fraction_within = np.mean(within_bounds[mask])
    
    return {
        "fraction_within_ci": fraction_within
    }

def evaluate_multimodal_kde(true_pert, ensemble_pert, ko_idx):
    """
    Fits a KDE to each node's ensemble predictions and computes the log-likelihood 
    of the true state under this empirical distribution to handle multimodality.
    """
    N_nodes = len(true_pert)
    log_likelihoods = []
    
    for i in range(N_nodes):
        if i == ko_idx:
            continue
            
        data = ensemble_pert[:, i]
        
        # Check if the ensemble is completely certain (zero variance)
        if np.var(data) < 1e-10:
            if np.abs(true_pert[i] - data[0]) < 1e-5:
                # Perfect match, infinite log-likelihood conceptually, let's cap it
                log_likelihoods.append(10.0) 
            else:
                # Confident but wrong, low log-likelihood
                log_likelihoods.append(-10.0)
            continue
            
        try:
            kde = gaussian_kde(data)
            # Evaluate logpdf at the true state
            ll = kde.logpdf(true_pert[i])[0]
            log_likelihoods.append(ll)
        except Exception as e:
            # Fallback if KDE fails (e.g. singular matrix)
            log_likelihoods.append(np.nan)
            
    return {
        "mean_log_likelihood": np.nanmean(log_likelihoods)
    }


def evaluate_perturbation_response(Y_true, Y_pred, seen_targets=None, W_true=None, de_quantile=0.8):
    """
    Evaluate predicted off-diagonal perturbation responses Y[node_i, target_k].

    Parameters
    ----------
    Y_true, Y_pred : array_like, shape (N, P)
        True and predicted shift matrices over P target perturbations.
    seen_targets : array_like of int, optional
        Global node indices corresponding to the P columns of Y_true/Y_pred.
        Defaults to np.arange(P). Used to mask out diagonal on-target entries (i == k).
    W_true : array_like, shape (N, N), optional
        True adjacency matrix W[target, source] used to decompose skill into
        direct edges (W_true[i, k] != 0) and indirect paths (W_true[i, k] == 0).
    de_quantile : float, default 0.8
        Quantile of |Y_true| used to define strongly shifted ("DE") entries for
        nmae and direction_fidelity.
    """
    Yt = np.asarray(Y_true, dtype=np.float64)
    Yp = np.asarray(Y_pred, dtype=np.float64)
    if Yt.shape != Yp.shape or Yt.ndim != 2:
        raise ValueError(f"Expected matching 2D arrays, got {Yt.shape} vs {Yp.shape}")
    N, P = Yt.shape
    targets = np.arange(P) if seen_targets is None else np.asarray(seen_targets, dtype=int)
    if targets.shape != (P,):
        raise ValueError(f"Expected seen_targets of length {P}, got {targets.shape}")

    mask = np.arange(N)[:, None] != targets[None, :]
    yt = Yt[mask]
    yp = Yp[mask]

    sse = float(np.sum((yp - yt) ** 2))
    sst = float(np.sum(yt ** 2))
    skill = float(1.0 - sse / sst) if sst > 1e-18 else np.nan
    rmse = float(np.sqrt(np.mean((yp - yt) ** 2))) if yt.size > 0 else np.nan

    if yt.size > 1 and np.std(yt) > 1e-12 and np.std(yp) > 1e-12:
        pearson = float(pearsonr(yt, yp)[0])
        spearman = float(spearmanr(yt, yp)[0])
    else:
        pearson = np.nan
        spearman = np.nan

    # Per-target cosine discrimination score (PDS)
    pds_hits = []
    cos_sims = []
    col_true = []
    col_pred = []
    for c in range(P):
        m = np.arange(N) != targets[c]
        vt = Yt[m, c]
        vp = Yp[m, c]
        nt = np.linalg.norm(vt)
        np_ = np.linalg.norm(vp)
        cos_sims.append(float(np.dot(vt, vp) / (nt * np_)) if (nt > 1e-12 and np_ > 1e-12) else 0.0)
        col_true.append(Yt[:, c])
        col_pred.append(Yp[:, c])
    if P > 1:
        for c in range(P):
            # Compare predicted column c against all true columns j on common off-diagonal mask
            sims = []
            for j in range(P):
                m = (np.arange(N) != targets[c]) & (np.arange(N) != targets[j])
                vt = col_true[j][m]
                vp = col_pred[c][m]
                nt = np.linalg.norm(vt)
                np_ = np.linalg.norm(vp)
                sims.append(float(np.dot(vt, vp) / (nt * np_)) if (nt > 1e-12 and np_ > 1e-12) else -1.0)
            own = sims[c]
            # Fractional rank (1.0 = best match, 0.0 = worst)
            rank_better = sum(1.0 for s in sims if s > own + 1e-12)
            ties = sum(1.0 for s in sims if abs(s - own) <= 1e-12) - 1.0
            pds_hits.append(1.0 - (rank_better + 0.5 * ties) / (P - 1))
        pds = float(np.mean(pds_hits))
    else:
        pds = np.nan

    # Top shifted ("DE") entries for NMAE and Direction Fidelity
    abs_yt = np.abs(yt)
    if yt.size > 0 and np.max(abs_yt) > 1e-12:
        thr = max(1e-6, float(np.quantile(abs_yt, de_quantile)))
        de_mask = abs_yt >= thr
        if np.any(de_mask):
            denom = float(np.mean(abs_yt[de_mask]))
            nmae = float(np.mean(np.abs(yp[de_mask] - yt[de_mask])) / denom) if denom > 1e-12 else np.nan
            direction_fidelity = float(np.mean(np.sign(yp[de_mask]) == np.sign(yt[de_mask])))
        else:
            nmae = np.nan
            direction_fidelity = np.nan
    else:
        nmae = np.nan
        direction_fidelity = np.nan

    out = {
        "skill": skill,
        "sse": sse,
        "sst": sst,
        "rmse": rmse,
        "pearson": pearson,
        "spearman": spearman,
        "pds": pds,
        "mean_cosine": float(np.mean(cos_sims)) if cos_sims else np.nan,
        "nmae": nmae,
        "direction_fidelity": direction_fidelity,
    }

    if W_true is not None:
        Wt = np.asarray(W_true, dtype=np.float64)
        edge_sub = (Wt[:, targets] != 0)
        dmask = mask & edge_sub
        imask = mask & (~edge_sub)
        if np.any(dmask):
            den_d = float(np.sum(Yt[dmask] ** 2))
            out["direct_skill"] = float(1.0 - np.sum((Yp[dmask] - Yt[dmask]) ** 2) / den_d) if den_d > 1e-18 else np.nan
        else:
            out["direct_skill"] = np.nan
        if np.any(imask):
            den_i = float(np.sum(Yt[imask] ** 2))
            out["indirect_skill"] = float(1.0 - np.sum((Yp[imask] - Yt[imask]) ** 2) / den_i) if den_i > 1e-18 else np.nan
        else:
            out["indirect_skill"] = np.nan

    return out
