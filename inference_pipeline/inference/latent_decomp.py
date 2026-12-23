"""
Zero-leakage latent pathway + global stress decomposition for real multi-context
Perturb-seq data:

    Y^(c)_{i,k} = mu_i^(c) + u_i^(c)^T v_k + dx_mech_{i,k}(W; b^(c), g_c, eta_k^(c)) + eps_{i,k}^(c)

Separates:
  1. Per-context global stress response mu^(c) (e.g., cell-cycle arrest, ISR)
  2. Low-rank unobserved pathway modes L^(c) = U^(c) V_K^T (rank K)
  3. Context susceptibility gain g_c rescaling s_eff^(c) = g_c * s^(c)
  4. Mismatch-calibrated residual precision T_res^(c) (prevents ~30x technical
     overconfidence on pseudobulk data where biological mismatch dominates)

Strictly zero-leakage: held-out target columns in `tgt_idx` never enter mu, V_K,
U_tgt, g, or T_res.

Conventions: Y[target_gene_i, perturbed_target_k], W[target, source].
"""
import numpy as np


def fit_latent_pathway_decomposition(
    Y_list,
    T_list,
    s_list,
    dx_diag_list,
    src_idx=0,
    tgt_idx=1,
    held_out_targets=None,
    rank=3,
    ridge=0.05,
    mismatch_weight=0.5,
    var_floor=1e-4,
):
    """
    Fit the global-stress + rank-K latent pathway + susceptibility-gain decomposition.

    Parameters
    ----------
    Y_list, T_list : list of 2 arrays of shape (N, N)
        Context shift matrices and technical precision matrices (diag(T) == 0).
    s_list, dx_diag_list : list of 2 arrays of shape (N,)
        Susceptibility vectors s = b*(1-b) and on-target shift vectors.
    src_idx, tgt_idx : int
        Indices of source (fully observed) and target (partially held-out) contexts.
    held_out_targets : array_like of int, optional
        Target columns in `tgt_idx` strictly withheld from all fitting. When None,
        fits jointly on both contexts (full network discovery mode).
    rank : int, default 3
        Number of latent pathway modes K.
    ridge : float, default 0.05
        Ridge penalty for estimating U^(c) per gene.
    mismatch_weight : float, default 0.5
        Fraction of empirical residual variance added to technical variance for T_res.
    var_floor : float, default 1e-4
        Minimum variance floor preventing singular precision weights.
    """
    C = len(Y_list)
    N = Y_list[0].shape[0]
    all_idx = np.arange(N, dtype=np.int64)

    if held_out_targets is None:
        ho = np.array([], dtype=np.int64)
        tr_cols = [all_idx.copy() for _ in range(C)]
        joint_mode = True
    else:
        ho = np.sort(np.asarray(held_out_targets, dtype=np.int64))
        ho_set = set(ho.tolist())
        tr_tgt = np.array([i for i in range(N) if i not in ho_set], dtype=np.int64)
        tr_cols = [all_idx.copy() for _ in range(C)]
        tr_cols[tgt_idx] = tr_tgt
        joint_mode = False

    # 1. Per-context global stress mean mu_c[i] computed strictly on training columns (excluding i)
    mu_list = [np.zeros(N, dtype=np.float64) for _ in range(C)]
    Y_centered = [np.zeros((N, N), dtype=np.float64) for _ in range(C)]
    for c in range(C):
        cols = tr_cols[c]
        Yc = np.asarray(Y_list[c], dtype=np.float64)
        for i in range(N):
            valid = cols[cols != i]
            if valid.size > 0:
                mu_list[c][i] = float(np.mean(Yc[i, valid]))
        # Center only training columns (leave held-out columns strictly untouched/zeroed)
        Y_cent_c = np.zeros((N, N), dtype=np.float64)
        Y_cent_c[:, cols] = Yc[:, cols] - mu_list[c][:, None]
        np.fill_diagonal(Y_cent_c, 0.0)
        Y_centered[c] = Y_cent_c

    # 2. Extract rank-K perturbation loadings V_K (N, K) strictly from training data
    K = min(int(rank), max(1, N - 1))
    if K <= 0:
        V_K = np.zeros((N, 0), dtype=np.float64)
        U_list = [np.zeros((N, 0), dtype=np.float64) for _ in range(C)]
        L_list = [np.zeros((N, N), dtype=np.float64) for _ in range(C)]
    else:
        if joint_mode:
            stacked = np.vstack(Y_centered)
            _, _, Vt = np.linalg.svd(stacked, full_matrices=False)
        else:
            _, _, Vt = np.linalg.svd(Y_centered[src_idx], full_matrices=False)
        V_K = Vt[:K, :].T.copy()  # (N, K)

        U_list = []
        L_list = []
        reg_mat = float(ridge) * np.eye(K, dtype=np.float64)
        for c in range(C):
            cols = tr_cols[c]
            U_c = np.zeros((N, K), dtype=np.float64)
            for i in range(N):
                valid = cols[cols != i]
                if valid.size == 0:
                    continue
                Vi = V_K[valid]
                yi = Y_centered[c][i, valid]
                U_c[i] = np.linalg.solve(Vi.T @ Vi + reg_mat, Vi.T @ yi)
            L_c = U_c @ V_K.T
            U_list.append(U_c)
            L_list.append(L_c)

    # 3. Compute pathway-adjusted residuals R_list (diag set to dx_diag; held-out tgt zeroed)
    R_list = []
    explained_var_frac = []
    for c in range(C):
        cols = tr_cols[c]
        Yc = np.asarray(Y_list[c], dtype=np.float64)
        Rc = np.zeros((N, N), dtype=np.float64)
        Rc[:, cols] = Yc[:, cols] - mu_list[c][:, None] - L_list[c][:, cols]
        np.fill_diagonal(Rc, np.asarray(dx_diag_list[c], dtype=np.float64))
        R_list.append(Rc)

        # Explained variance fraction on training off-diagonal entries
        mask_tr = np.zeros((N, N), dtype=bool)
        mask_tr[:, cols] = True
        np.fill_diagonal(mask_tr, False)
        sst = float(np.sum(Yc[mask_tr] ** 2))
        sse = float(np.sum(Rc[mask_tr] ** 2))
        explained_var_frac.append(float(1.0 - sse / sst) if sst > 1e-18 else 0.0)

    # 4. Context susceptibility gain g_c (relative to src_idx on overlapping training targets)
    g_list = [1.0 for _ in range(C)]
    ov_cols = np.intersect1d(tr_cols[src_idx], tr_cols[tgt_idx])
    if ov_cols.size > 0:
        off_ov = np.arange(N)[:, None] != ov_cols[None, :]
        rms_src = float(np.sqrt(np.mean(R_list[src_idx][:, ov_cols][off_ov] ** 2)))
        rms_tgt = float(np.sqrt(np.mean(R_list[tgt_idx][:, ov_cols][off_ov] ** 2)))
        if rms_src > 1e-8 and np.isfinite(rms_tgt):
            g_list[tgt_idx] = float(np.clip(rms_tgt / rms_src, 0.25, 4.0))
    s_eff_list = [np.asarray(s_list[c], dtype=np.float64) * g_list[c] for c in range(C)]

    # 5. Mismatch-calibrated residual precision T_res_list (strictly zero on diag and held-out cols)
    T_res_list = []
    for c in range(C):
        cols = tr_cols[c]
        T_tech = np.asarray(T_list[c], dtype=np.float64)
        var_tech = np.where(T_tech > 0.0, 1.0 / np.maximum(T_tech, 1e-12), np.inf)
        var_emp = np.zeros(N, dtype=np.float64)
        for i in range(N):
            valid = cols[cols != i]
            if valid.size > 1:
                var_emp[i] = float(np.mean(R_list[c][i, valid] ** 2))
        Tr = np.zeros((N, N), dtype=np.float64)
        for k in cols:
            vt_col = var_tech[:, k]
            fin = np.isfinite(vt_col)
            denom = np.maximum(vt_col[fin] + float(mismatch_weight) * var_emp[fin], float(var_floor))
            Tr[fin, k] = 1.0 / denom
        np.fill_diagonal(Tr, 0.0)
        if not joint_mode and c == tgt_idx and ho.size > 0:
            Tr[:, ho] = 0.0
        T_res_list.append(Tr)

    return {
        "mu_list": mu_list,
        "L_list": L_list,
        "R_list": R_list,
        "T_res_list": T_res_list,
        "g_list": g_list,
        "s_eff_list": s_eff_list,
        "V_K": V_K,
        "U_list": U_list,
        "explained_var_frac": explained_var_frac,
        "tr_cols": tr_cols,
        "held_out": ho,
    }
