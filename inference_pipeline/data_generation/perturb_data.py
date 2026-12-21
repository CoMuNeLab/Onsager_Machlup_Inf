"""
Asymmetric multi-context static perturbation benchmark generator and
reference-standardized additive-shift preprocessing.

Deliberately avoids PREI's synthetic assumptions:
  - NO 100% edge reciprocity
  - NO gauge sign-balance (g_i * g_j)
  - NO structural assays leaked onto held-out unseen targets (unless explicitly requested)
  - Supports partial/heterogeneous knockdown efficiencies eta_k^(c) and silent genes.

Conventions: W[target, source] encodes edge source -> target, diag(W) = 0.
"""
import numpy as np
from inference_pipeline.prediction.sde_rollout import simulate_cir_sde_steady_state


def solve_nonlinear_fixed_point(
    W,
    b,
    ko_idx=None,
    eta=0.8,
    tol=1e-10,
    max_iter=100,
    eps_b=0.05,
    return_status=False,
):
    """
    Solve the exact coupled nonlinear steady state:
        F_i(x*, W) = -x_i* + sigma(logit(b_i) + sum_j W[i, j] (x_j* - b_j)) = 0
    for free nodes i != ko_idx, with x_{ko_idx}* = (1 - eta) * b_{ko_idx} clamped.
    """
    N = W.shape[0]
    b_c = np.clip(np.asarray(b, dtype=np.float64), eps_b, 1.0 - eps_b)
    logit_b = np.log(b_c / (1.0 - b_c))
    x = b_c.copy()
    if ko_idx is None:
        return (x, True) if return_status else x

    free = np.ones(N, dtype=bool)
    free[ko_idx] = False
    fidx = np.flatnonzero(free)
    x[ko_idx] = (1.0 - eta) * b_c[ko_idx]

    converged = False
    for _ in range(max_iter):
        m = np.clip(logit_b + W @ (x - b_c), -40.0, 40.0)
        sig = 1.0 / (1.0 + np.exp(-m))
        F = -x[fidx] + sig[fidx]
        err = float(np.max(np.abs(F)))
        if err < tol:
            converged = True
            break
        s = sig[fidx] * (1.0 - sig[fidx])
        J = s[:, None] * W[np.ix_(fidx, fidx)]
        J[np.arange(len(fidx)), np.arange(len(fidx))] -= 1.0
        try:
            step = np.linalg.solve(J, -F)
        except np.linalg.LinAlgError:
            step = np.linalg.lstsq(J, -F, rcond=1e-8)[0]

        alpha = 1.0
        accepted = False
        for _ in range(16):
            x_try = x.copy()
            x_try[fidx] = np.clip(x[fidx] + alpha * step, 0.0, 1.0)
            mt = np.clip(logit_b + W @ (x_try - b_c), -40.0, 40.0)
            Ft = -x_try[fidx] + 1.0 / (1.0 + np.exp(-mt[fidx]))
            if float(np.max(np.abs(Ft))) < err:
                x = x_try
                accepted = True
                break
            alpha *= 0.5
        if not accepted:
            break

    return (x, converged) if return_status else x


def generate_asymmetric_network(
    N=20,
    topology="scale_free",
    avg_deg=2.2,
    weight_values=(1.0, 1.5, 2.0),
    weight_scale=1.0,
    feedback_prob=0.10,
    seed=42,
):
    """
    Generate an asymmetric, non-reciprocal, non-sign-balanced directed GRN W[target, source].
    Enforces uniform Hurwitz stability across basal states b in [0.1, 0.9].
    """
    rng = np.random.default_rng(seed)
    W = np.zeros((N, N), dtype=np.float64)
    wv = np.asarray(weight_values, dtype=np.float64) * weight_scale

    if topology == "scale_free":
        # Directed TF-hub -> target hierarchy with rare feedback loops
        n_hubs = max(2, N // 5)
        hubs = np.arange(n_hubs)
        non_hubs = np.arange(n_hubs, N)
        # Sparse backbone among hubs (mostly asymmetric)
        for h in hubs:
            other_hubs = hubs[hubs != h]
            n_out = min(len(other_hubs), rng.integers(1, max(2, min(3, len(other_hubs) + 1))))
            targets = rng.choice(other_hubs, size=n_out, replace=False)
            for t in targets:
                if W[h, t] == 0 or rng.random() < feedback_prob:
                    W[t, h] = rng.choice([-1.0, 1.0]) * rng.choice(wv)
        # Each non-hub regulated by 1-2 hubs (and occasional non-hub)
        for t in non_hubs:
            k_in = min(len(hubs), max(1, int(rng.poisson(max(1.0, avg_deg * 0.7)))))
            k_in = min(k_in, len(hubs))
            parents = rng.choice(hubs, size=k_in, replace=False)
            for p in parents:
                W[t, p] = rng.choice([-1.0, 1.0]) * rng.choice(wv)
            if rng.random() < feedback_prob:
                h = rng.choice(hubs)
                if W[h, t] == 0:
                    W[h, t] = rng.choice([-1.0, 1.0]) * rng.choice(wv)
        # Occasional non-hub -> non-hub cascade edges
        extra = max(1, int(0.3 * N))
        for _ in range(extra):
            u, v = rng.choice(non_hubs, size=2, replace=False)
            if W[u, v] == 0 and W[v, u] == 0:
                W[v, u] = rng.choice([-1.0, 1.0]) * rng.choice(wv)

    elif topology == "modular":
        n_mod = max(2, min(4, N // 6))
        groups = np.array_split(np.arange(N), n_mod)
        p_in = min(0.5, avg_deg / max(2, N / n_mod))
        p_out = min(0.15, 0.25 * avg_deg / max(2, N))
        for gi, g1 in enumerate(groups):
            # Within-module directed edges (allow rare reciprocal pairs)
            for u in g1:
                for v in g1:
                    if u == v:
                        continue
                    if W[u, v] != 0 and rng.random() >= feedback_prob:
                        continue
                    if rng.random() < p_in:
                        W[v, u] = rng.choice([-1.0, 1.0]) * rng.choice(wv)
            # Sparse cross-module directed edges
            for gj, g2 in enumerate(groups):
                if gj <= gi:
                    continue
                for u in g1:
                    for v in g2:
                        if rng.random() < p_out:
                            src, tgt = (u, v) if rng.random() < 0.7 else (v, u)
                            W[tgt, src] = rng.choice([-1.0, 1.0]) * rng.choice(wv)

    elif topology == "erdos_renyi":
        p = min(0.8, avg_deg / max(1, N - 1))
        for u in range(N):
            for v in range(u + 1, N):
                if rng.random() < p:
                    if rng.random() < 0.5:
                        W[v, u] = rng.choice([-1.0, 1.0]) * rng.choice(wv)
                        if rng.random() < feedback_prob:
                            W[u, v] = rng.choice([-1.0, 1.0]) * rng.choice(wv)
                    else:
                        W[u, v] = rng.choice([-1.0, 1.0]) * rng.choice(wv)
                        if rng.random() < feedback_prob:
                            W[v, u] = rng.choice([-1.0, 1.0]) * rng.choice(wv)
    else:
        raise ValueError(f"Unknown topology: {topology}")

    np.fill_diagonal(W, 0.0)

    # Ensure Hurwitz stability across arbitrary b in [0.1, 0.9] (max s = 0.25)
    max_re = float(np.max(np.real(np.linalg.eigvals(0.25 * W))))
    if max_re > 0.75:
        W *= 0.75 / max_re
    # Also check several random contexts
    for _ in range(5):
        b_tmp = rng.uniform(0.1, 0.9, size=N)
        s_tmp = b_tmp * (1.0 - b_tmp)
        mr = float(np.max(np.real(np.linalg.eigvals(s_tmp[:, None] * W))))
        if mr > 0.80:
            W *= 0.80 / mr

    return W


def generate_asymmetric_perturb_dataset(
    N=20,
    C_train=4,
    n_seen=14,
    topology="scale_free",
    avg_deg=2.2,
    weight_values=(1.0, 1.5, 2.0),
    weight_scale=1.0,
    feedback_prob=0.10,
    n_cells=80,
    D_state=0.005,
    obs_noise=0.01,
    eta_range=(0.65, 0.90),
    use_sde_cells=False,
    include_silent_genes=False,
    eps_b=0.05,
    seed=42,
):
    """
    Generate a multi-context static perturbation benchmark with:
      - C_train training contexts (perturbed on seen_targets)
      - 1 held-out test context (unperturbed control + true shifts on ALL targets)
    Returns a dictionary containing ground-truth W, contexts, empirical means/precisions,
    and true noiseless shifts for clean evaluation.
    """
    rng = np.random.default_rng(seed)
    W_true = generate_asymmetric_network(
        N=N,
        topology=topology,
        avg_deg=avg_deg,
        weight_values=weight_values,
        weight_scale=weight_scale,
        feedback_prob=feedback_prob,
        seed=seed,
    )

    out_deg = (W_true != 0).sum(axis=0)
    # Mix hubs and non-hubs in both seen and unseen targets so unseen is genuinely hard
    perm = rng.permutation(N)
    seen_targets = np.sort(perm[:n_seen])
    unseen_targets = np.sort(perm[n_seen:])

    C_total = C_train + 1
    b_all = rng.uniform(0.15, 0.85, size=(C_total, N))
    if include_silent_genes and N >= 8:
        silent_idx = rng.choice(N, size=max(1, N // 10), replace=False)
        for c in range(C_total):
            b_all[c, silent_idx] = 0.0

    b_train = []
    Y_train_true = []
    Y_train_obs = []
    T_train = []
    eta_train = []
    dx_diag_train = []

    for c in range(C_train):
        b_c = b_all[c]
        b_eff = np.clip(b_c, eps_b, 1.0 - eps_b)
        eta_c = rng.uniform(eta_range[0], eta_range[1], size=n_seen)
        Y_true_c = np.zeros((N, n_seen), dtype=np.float64)
        Y_obs_c = np.zeros((N, n_seen), dtype=np.float64)
        T_c = np.zeros((N, n_seen), dtype=np.float64)
        dx_diag_c = np.zeros(n_seen, dtype=np.float64)

        if use_sde_cells:
            ctrl_cells = simulate_cir_sde_steady_state(
                W_true, b_eff, ko_idx=-1, D_state=D_state, T=8.0, dt=0.02,
                n_cells=n_cells, eps_b=eps_b, seed=seed + 1000 * c,
            )
            x0_bar = ctrl_cells.mean(axis=0)
            var0 = ctrl_cells.var(axis=0, ddof=1) / max(1, n_cells)
        else:
            x0_bar = b_eff + rng.normal(0.0, obs_noise / np.sqrt(max(1, n_cells)), size=N)
            var0 = np.full(N, (obs_noise ** 2) / max(1, n_cells))

        for p, k in enumerate(seen_targets):
            x_star = solve_nonlinear_fixed_point(W_true, b_eff, ko_idx=int(k), eta=float(eta_c[p]), eps_b=eps_b)
            Y_true_c[:, p] = x_star - b_eff
            if use_sde_cells:
                pert_cells = simulate_cir_sde_steady_state(
                    W_true, b_eff, ko_idx=int(k), eta=float(eta_c[p]), D_state=D_state,
                    T=8.0, dt=0.02, n_cells=n_cells, eps_b=eps_b, seed=seed + 1000 * c + p + 1,
                )
                xk_bar = pert_cells.mean(axis=0)
                vark = pert_cells.var(axis=0, ddof=1) / max(1, n_cells)
                Y_obs_c[:, p] = xk_bar - x0_bar
                var_shift = var0 + vark + 1e-6
            else:
                noise = rng.normal(0.0, obs_noise, size=N)
                Y_obs_c[:, p] = Y_true_c[:, p] + noise
                var_shift = np.full(N, obs_noise ** 2)

            T_c[:, p] = 1.0 / np.maximum(var_shift, 1e-6)
            T_c[k, p] = 0.0  # mask on-target diagonal entry
            dx_diag_c[p] = -eta_c[p] * b_eff[k]

        b_train.append(b_c)
        Y_train_true.append(Y_true_c)
        Y_train_obs.append(Y_obs_c)
        T_train.append(T_c)
        eta_train.append(eta_c)
        dx_diag_train.append(dx_diag_c)

    # Held-out test context (unperturbed control given; evaluate on seen & unseen targets)
    b_test = b_all[C_train]
    b_test_eff = np.clip(b_test, eps_b, 1.0 - eps_b)
    eta_test_all = rng.uniform(eta_range[0], eta_range[1], size=N)
    Y_test_true_all = np.zeros((N, N), dtype=np.float64)
    for k in range(N):
        x_star = solve_nonlinear_fixed_point(W_true, b_test_eff, ko_idx=k, eta=float(eta_test_all[k]), eps_b=eps_b)
        Y_test_true_all[:, k] = x_star - b_test_eff

    s_train = [np.maximum(eps_b * (1.0 - eps_b), np.clip(bc, eps_b, 1.0 - eps_b) * (1.0 - np.clip(bc, eps_b, 1.0 - eps_b))) for bc in b_train]
    s_test = np.maximum(eps_b * (1.0 - eps_b), b_test_eff * (1.0 - b_test_eff))

    # Report structural stats to verify asymmetry / non-reciprocity
    A_bin = (W_true != 0)
    n_edges = int(A_bin.sum())
    n_recip = int((A_bin & A_bin.T).sum())
    reciprocity = (n_recip / n_edges) if n_edges > 0 else 0.0

    return {
        "N": N,
        "C_train": C_train,
        "W_true": W_true,
        "out_deg": out_deg,
        "reciprocity": reciprocity,
        "n_edges": n_edges,
        "seen_targets": seen_targets,
        "unseen_targets": unseen_targets,
        "b_train": b_train,
        "s_train": s_train,
        "Y_train_true": Y_train_true,
        "Y_train_obs": Y_train_obs,
        "T_train": T_train,
        "eta_train": eta_train,
        "dx_diag_train": dx_diag_train,
        "b_test": b_test,
        "b_test_eff": b_test_eff,
        "s_test": s_test,
        "eta_test_all": eta_test_all,
        "dx_diag_test_all": -eta_test_all * b_test_eff,
        "Y_test_true_all": Y_test_true_all,
        "eps_b": eps_b,
    }


def standardize_contexts(
    Z_ctrl_list,
    Z_pert_list,
    seen_targets,
    eta_list=None,
    Z_test_ctrl=None,
    eps_b=0.05,
    z_min=0.5,
    inductive_headroom=1.2,
):
    """
    Reference-standardized log1p preprocessing (Section 3.2 of Virtual_Cell_Implementation_Plan.tex):
      - Transductive (Z_test_ctrl provided): z_max = max(z_min, p99.5 across train + test NTC)
      - Inductive (Z_test_ctrl is None):     z_max = 1.2 * max(z_min, p99.5 across train)
      - x = z / z_max in [0, 1], b = clip(x_ctrl, eps_b, 1 - eps_b)
      - s = max(eps_b*(1-eps_b), b*(1-b))
    """
    pooled = [np.asarray(z, dtype=np.float64) for z in Z_ctrl_list]
    if Z_test_ctrl is not None:
        pooled.append(np.asarray(Z_test_ctrl, dtype=np.float64))
    stack = np.concatenate([p.reshape(-1, p.shape[-1]) for p in pooled], axis=0)
    z_max = np.maximum(z_min, np.quantile(stack, 0.995, axis=0))
    if Z_test_ctrl is None:
        z_max = inductive_headroom * z_max

    seen = np.asarray(seen_targets, dtype=int)
    s_min = eps_b * (1.0 - eps_b)
    b_list, s_list, Y_list, T_list, dx_diag_list = [], [], [], [], []
    for c, (Zc, Zp_list) in enumerate(zip(Z_ctrl_list, Z_pert_list)):
        xc = np.asarray(Zc, dtype=np.float64) / z_max[None, :]
        x0 = xc.mean(axis=0)
        v0 = xc.var(axis=0, ddof=1) / max(1, xc.shape[0]) if xc.shape[0] > 1 else np.full(x0.shape, 1e-4)
        bc = np.clip(x0, eps_b, 1.0 - eps_b)
        sc = np.maximum(s_min, bc * (1.0 - bc))

        N = x0.shape[0]
        P = len(seen)
        Y_c = np.zeros((N, P), dtype=np.float64)
        T_c = np.zeros((N, P), dtype=np.float64)
        dx_d = np.zeros(P, dtype=np.float64)
        for p, (k, Zp) in enumerate(zip(seen, Zp_list)):
            xp = np.asarray(Zp, dtype=np.float64) / z_max[None, :]
            xk = xp.mean(axis=0)
            vk = xp.var(axis=0, ddof=1) / max(1, xp.shape[0]) if xp.shape[0] > 1 else np.full(x0.shape, 1e-4)
            Y_c[:, p] = xk - x0
            T_c[:, p] = 1.0 / np.maximum(v0 + vk, 1e-6)
            T_c[k, p] = 0.0
            dx_d[p] = -eta_list[c][p] * bc[k] if eta_list is not None else Y_c[k, p]
        b_list.append(bc)
        s_list.append(sc)
        Y_list.append(Y_c)
        T_list.append(T_c)
        dx_diag_list.append(dx_d)

    out = {
        "z_max": z_max,
        "b_train": b_list,
        "s_train": s_list,
        "Y_train": Y_list,
        "T_train": T_list,
        "dx_diag_train": dx_diag_list,
    }
    if Z_test_ctrl is not None:
        xt = (np.asarray(Z_test_ctrl, dtype=np.float64) / z_max[None, :]).mean(axis=0)
        bt = np.clip(xt, eps_b, 1.0 - eps_b)
        out["b_test"] = bt
        out["s_test"] = np.maximum(s_min, bt * (1.0 - bt))
    return out
