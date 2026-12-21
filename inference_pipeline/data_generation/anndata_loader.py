"""
Multi-context Perturb-seq AnnData adapter for Engine II (Virtual Cell v3).

Extracts per-context control baselines b_ctx, susceptibility factors s_ctx,
empirical perturbation shift matrices Y_ctx, heteroscedastic empirical precision
weights T_ctx = 1 / max(SE^2, var_floor) with exact diagonal masking T_ctx[k, p] = 0,
and on-target shifts dx_diag from dense or sparse AnnData objects.

Conventions:
  - W[target, source] encodes edge source -> target, diag(W) = 0.
  - Y_ctx[i, p] is the mean shift of gene i under perturbation of target seen[p].
"""
import numpy as np
from scipy import sparse
import anndata as ad

from inference_pipeline.prediction.sde_rollout import simulate_cir_sde_steady_state


def _to_dense_float(X):
    if sparse.issparse(X):
        return np.asarray(X.toarray(), dtype=np.float64)
    return np.asarray(X, dtype=np.float64)


def load_multicontext_perturb_anndata(
    adata,
    context_col,
    target_col,
    control_label="non-targeting",
    gene_subset=None,
    layer=None,
    min_cells=10,
    eps_b=0.05,
    var_floor=1e-4,
    apply_log1p="auto",
    normalize_to_unit=True,
    seen_targets=None,
):
    """
    Convert a multi-context Perturb-seq AnnData object into Engine II inputs.

    Parameters
    ----------
    adata : anndata.AnnData
        Single-cell perturbation dataset with `context_col` and `target_col` in `adata.obs`.
    context_col : str
        Column in `adata.obs` identifying biological contexts / cell lines.
    target_col : str
        Column in `adata.obs` identifying the perturbed gene name or `control_label`.
    control_label : str, default "non-targeting"
        Label in `adata.obs[target_col]` denoting unperturbed control cells.
    gene_subset : list[str], optional
        Ordered gene names to keep (must exist in `adata.var_names`). Defaults to all genes.
    layer : str, optional
        Layer key to read expression from; defaults to `adata.X`.
    min_cells : int, default 10
        Minimum cell count required for a (context, target) group to be retained.
    eps_b : float, default 0.05
        Floor/ceiling clipping used for susceptibility s = b_eff * (1 - b_eff).
    var_floor : float, default 1e-4
        Minimum squared standard error floor preventing singular precision weights.
    apply_log1p : {"auto", True, False}, default "auto"
        If "auto", applies `log1p` when values appear to be raw non-negative counts
        (max > 25 and nearly integer-valued).
    normalize_to_unit : bool, default True
        If True and values exceed 1.0, divides by global max control+pert scale so
        expression lives in [0, 1] matching the sigmoid CIR-SDE parameterization.
    seen_targets : array_like of int, optional
        Explicit indices (into `gene_names`) of targets to treat as observed. When None,
        uses targets observed with >= `min_cells` in ALL contexts.

    Returns
    -------
    dict with keys:
      N, C, gene_names, contexts, seen_targets, unseen_targets,
      b_list, s_list, Y_list, T_list, dx_diag_list, eta_list, ctrl_counts, pert_counts, eps_b
    """
    if context_col not in adata.obs.columns:
        raise KeyError(f"Missing context_col='{context_col}' in adata.obs")
    if target_col not in adata.obs.columns:
        raise KeyError(f"Missing target_col='{target_col}' in adata.obs")

    if gene_subset is not None:
        missing = [g for g in gene_subset if g not in adata.var_names]
        if missing:
            raise KeyError(f"Genes missing from adata.var_names: {missing[:5]}")
        sub = adata[:, list(gene_subset)]
    else:
        sub = adata

    gene_names = list(sub.var_names)
    N = len(gene_names)
    gene_to_idx = {g: i for i, g in enumerate(gene_names)}

    X_raw = sub.layers[layer] if layer is not None else sub.X
    X = _to_dense_float(X_raw)
    if np.any(X < 0):
        raise ValueError("Expression matrix contains negative values; expected non-negative counts or normalized expression.")

    do_log = False
    if apply_log1p is True:
        do_log = True
    elif apply_log1p == "auto":
        xmax = float(np.max(X)) if X.size else 0.0
        sample = X.ravel()[:min(X.size, 5000)]
        is_int_like = bool(np.allclose(sample, np.round(sample), atol=1e-6)) if sample.size else False
        if xmax > 25.0 and is_int_like:
            do_log = True
    if do_log:
        X = np.log1p(X)

    if normalize_to_unit and X.size:
        xmax = float(np.max(X))
        if xmax > 1.0 + 1e-6:
            X = X / xmax

    ctx_series = sub.obs[context_col].astype(str).to_numpy()
    tgt_series = sub.obs[target_col].astype(str).to_numpy()
    contexts = sorted(np.unique(ctx_series).tolist())
    C = len(contexts)

    # Identify targets with >= min_cells in every context (and present in gene_names)
    if seen_targets is None:
        valid_targets = []
        for g_idx, g_name in enumerate(gene_names):
            ok_all = True
            for ctx in contexts:
                cnt = int(np.sum((ctx_series == ctx) & (tgt_series == g_name)))
                if cnt < min_cells:
                    ok_all = False
                    break
            if ok_all:
                valid_targets.append(g_idx)
        seen = np.asarray(sorted(valid_targets), dtype=np.int64)
    else:
        seen = np.asarray(seen_targets, dtype=np.int64)

    if seen.size == 0:
        raise ValueError("No valid targets passed min_cells across all contexts.")
    seen_set = set(seen.tolist())
    unseen = np.asarray([i for i in range(N) if i not in seen_set], dtype=np.int64)
    P = len(seen)

    b_list = []
    s_list = []
    Y_list = []
    T_list = []
    dx_diag_list = []
    eta_list = []
    ctrl_counts = []
    pert_counts = []

    for ctx in contexts:
        m_ctx = (ctx_series == ctx)
        m_ctrl = m_ctx & (tgt_series == str(control_label))
        n_ctrl = int(m_ctrl.sum())
        if n_ctrl < min_cells:
            raise ValueError(f"Context '{ctx}' has only {n_ctrl} control cells (< min_cells={min_cells}).")
        X0 = X[m_ctrl]
        x0_bar = X0.mean(axis=0)
        var0 = X0.var(axis=0, ddof=1) / max(1, n_ctrl)

        b_eff = np.clip(x0_bar, eps_b, 1.0 - eps_b)
        s_c = b_eff * (1.0 - b_eff)

        Y_c = np.zeros((N, P), dtype=np.float64)
        T_c = np.zeros((N, P), dtype=np.float64)
        dx_c = np.zeros(P, dtype=np.float64)
        eta_c = np.zeros(P, dtype=np.float64)
        p_cnts = []

        for p, k in enumerate(seen):
            g_name = gene_names[int(k)]
            m_p = m_ctx & (tgt_series == g_name)
            n_p = int(m_p.sum())
            p_cnts.append(n_p)
            if n_p < min_cells:
                # Zero precision if target missing in this context
                T_c[:, p] = 0.0
                continue
            Xp = X[m_p]
            xp_bar = Xp.mean(axis=0)
            varp = Xp.var(axis=0, ddof=1) / max(1, n_p)
            diff = xp_bar - x0_bar
            Y_c[:, p] = diff
            dx_c[p] = float(diff[k])
            eta_c[p] = float(np.clip(-diff[k] / max(b_eff[k], eps_b), 0.0, 1.0))
            se2 = np.maximum(var0 + varp, var_floor)
            T_c[:, p] = 1.0 / se2
            # Exact diagonal masking (on-target gene k is clamped, not an inferred response)
            T_c[k, p] = 0.0

        b_list.append(x0_bar)
        s_list.append(s_c)
        Y_list.append(Y_c)
        T_list.append(T_c)
        dx_diag_list.append(dx_c)
        eta_list.append(eta_c)
        ctrl_counts.append(n_ctrl)
        pert_counts.append(p_cnts)

    return {
        "N": N,
        "C": C,
        "gene_names": gene_names,
        "contexts": contexts,
        "seen_targets": seen,
        "unseen_targets": unseen,
        "b_list": b_list,
        "s_list": s_list,
        "Y_list": Y_list,
        "T_list": T_list,
        "dx_diag_list": dx_diag_list,
        "eta_list": eta_list,
        "ctrl_counts": ctrl_counts,
        "pert_counts": pert_counts,
        "eps_b": float(eps_b),
    }


def make_synthetic_perturb_anndata(
    ds,
    n_cells_per_pert=80,
    D_state=0.005,
    T_sim=8.0,
    dt=0.02,
    control_label="non-targeting",
    sparse_format=True,
    seed=42,
):
    """
    Simulate a multi-context CIR-SDE Perturb-seq AnnData object matching `ds` from
    `generate_asymmetric_perturb_dataset`, for end-to-end testing of the loader.
    """
    N = ds["N"]
    W_true = ds["W_true"]
    seen = ds["seen_targets"]
    gene_names = [f"G{i}" for i in range(N)]
    eps_b = float(ds.get("eps_b", 0.05))

    blocks = []
    ctx_labels = []
    tgt_labels = []

    for c in range(ds["C_train"]):
        ctx_name = f"ctx_{c}"
        b_c = np.clip(ds["b_train"][c], eps_b, 1.0 - eps_b)
        eta_c = ds["eta_train"][c]

        X0 = simulate_cir_sde_steady_state(
            W_true, b_c, ko_idx=-1, D_state=D_state, T=T_sim, dt=dt,
            n_cells=n_cells_per_pert, eps_b=eps_b, seed=seed + 1000 * c,
        )
        blocks.append(X0)
        ctx_labels.extend([ctx_name] * n_cells_per_pert)
        tgt_labels.extend([control_label] * n_cells_per_pert)

        for p, k in enumerate(seen):
            Xp = simulate_cir_sde_steady_state(
                W_true, b_c, ko_idx=int(k), eta=float(eta_c[p]), D_state=D_state,
                T=T_sim, dt=dt, n_cells=n_cells_per_pert, eps_b=eps_b,
                seed=seed + 1000 * c + 17 * (p + 1),
            )
            blocks.append(Xp)
            ctx_labels.extend([ctx_name] * n_cells_per_pert)
            tgt_labels.extend([gene_names[int(k)]] * n_cells_per_pert)

    X = np.vstack(blocks).astype(np.float32)
    if sparse_format:
        X = sparse.csr_matrix(X)
    obs = {"context": ctx_labels, "target": tgt_labels}
    adata = ad.AnnData(X=X, obs=obs)
    adata.var_names = gene_names
    return adata
