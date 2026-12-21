"""
Engine II (v2) — Global Closed-Loop Linear-Response MCMC with:
  1. Reference-standardized additive-shift operator:
       A_tilde^(c) = S^(c) W,   G_tilde^(c) = (I - A_tilde^(c))^{-1}
       dx_hat_{ik}^(c) = dx_{kk}^(c) * G_tilde_{ik}^(c) / G_tilde_{kk}^(c)
  2. Exact Numba-JIT 3-GEMV heteroscedastic line evaluation (zero factorizability
     assumption, exact T_{kk}^(c) = 0 diagonal masking)
  3. Exact hierarchical quantized-weight MDL prior (multinomial reuse + quantized
     Laplace on active categories) coupled directly to graph-tool's directed
     NestedBlockState C++ fast path (bs._state.modify_edge_dS)
  4. Signed (N, N, 3) external biological priors (H0, H1 presence, H2 signed)
  5. Global Empirical Bayes residual precision scaling (absorbs unmodeled nonlinear
     curvature and stabilizes PT energy scale; strictly frozen before sampling)
  6. Adaptive Non-Reversible Parallel Tempering (NRPT) beta-ladder equalizing
     communication barriers during early burn-in, then strictly frozen
  7. Exact rank-2 edge-swap moves (edge reversal + parent swap) preserving E and counts
  8. Exact incremental energy tracking + Freivalds O(C N^2) drift-triggered LU resync
  9. Post-hoc Hurwitz stability filter + nonlinear Delayed-Acceptance MH refinement.

Conventions: W[target, source] encodes directed edge source -> target, diag(W) = 0.
"""
import math
import numpy as np
from numba import njit
from scipy.special import gammaln
import graph_tool.all as gt

from inference_pipeline.inference.baselines import (
    linear_adjoint_loss_and_grad,
    nonlinear_ift_loss_and_grad,
)
from inference_pipeline.data_generation.perturb_data import solve_nonlinear_fixed_point


# ---------------------------------------------------------------------------
# Exact quantized-weight MDL energy and O(1) incremental delta
# ---------------------------------------------------------------------------

@njit
def _weight_mdl_energy(E, counts, grid_abs, lam_w, lam_edge, eps_prior, n_dir):
    en = math.lgamma(E + 1.0)
    k_act = 0
    lap = 0.0
    B = counts.shape[0]
    for b in range(B):
        mb = counts[b]
        if mb > 0:
            en -= math.lgamma(mb + 1.0)
            k_act += 1
            lap += grid_abs[b]
    if B > 0:
        en += math.lgamma(B + 1.0) - math.lgamma(k_act + 1.0) - math.lgamma(B - k_act + 1.0)
    en += lam_w * lap + lam_edge * E
    if eps_prior > 0.0 and E >= 0 and E <= n_dir:
        en += eps_prior * k_act
    return en


@njit
def _weight_mdl_delta(E, counts, grid_abs, old_idx, new_idx, zero_idx, lam_w, lam_edge, eps_prior):
    if old_idx == new_idx:
        return 0.0
    B = counts.shape[0]
    d_en = 0.0
    old_is_nz = old_idx != zero_idx
    new_is_nz = new_idx != zero_idx

    if old_is_nz and new_is_nz:
        mo = counts[old_idx]
        mn = counts[new_idx]
        d_en += math.log(mo) - math.log(mn + 1.0)
        dk = 0
        if mo == 1:
            dk -= 1
            d_en -= lam_w * grid_abs[old_idx]
        if mn == 0:
            dk += 1
            d_en += lam_w * grid_abs[new_idx]
        if dk != 0:
            k_act = 0
            for b in range(B):
                if counts[b] > 0:
                    k_act += 1
            k_new = k_act + dk
            d_en += (
                math.lgamma(k_act + 1.0) + math.lgamma(B - k_act + 1.0)
                - math.lgamma(k_new + 1.0) - math.lgamma(B - k_new + 1.0)
                + eps_prior * dk
            )
    elif new_is_nz:
        mn = counts[new_idx]
        d_en += math.log(E + 1.0) - math.log(mn + 1.0) + lam_edge
        if mn == 0:
            k_act = 0
            for b in range(B):
                if counts[b] > 0:
                    k_act += 1
            k_new = k_act + 1
            d_en += (
                math.lgamma(k_act + 1.0) + math.lgamma(B - k_act + 1.0)
                - math.lgamma(k_new + 1.0) - math.lgamma(B - k_new + 1.0)
                + lam_w * grid_abs[new_idx] + eps_prior
            )
    else:
        mo = counts[old_idx]
        d_en += math.log(mo) - math.log(E) - lam_edge
        if mo == 1:
            k_act = 0
            for b in range(B):
                if counts[b] > 0:
                    k_act += 1
            k_new = k_act - 1
            d_en += (
                math.lgamma(k_act + 1.0) + math.lgamma(B - k_act + 1.0)
                - math.lgamma(k_new + 1.0) - math.lgamma(B - k_new + 1.0)
                - lam_w * grid_abs[old_idx] - eps_prior
            )
    return d_en


@njit
def _sign_idx_from_val(w):
    if w < 0.0:
        return 0
    if w > 0.0:
        return 2
    return 1


# ---------------------------------------------------------------------------
# Exact 3-GEMV heteroscedastic Sherman-Morrison kernels
# ---------------------------------------------------------------------------

@njit
def _eval_3gemv_line_numba(
    u, v, w_old, w_grid, S_ctx, G_ctx, G_tilde_S, Y_tilde, T_ctx,
    seen, dx_diag, A_cache, D_cache, F_static, eps_det,
):
    C = S_ctx.shape[0]
    N = S_ctx.shape[1]
    P = seen.shape[0]
    Ts = w_grid.shape[0]

    B_arr = np.zeros((C, P), dtype=np.float64)
    C_arr = np.zeros((C, P), dtype=np.float64)
    E_arr = np.zeros((C, P), dtype=np.float64)
    base_wss = 0.0

    for c in range(C):
        for p in range(P):
            k = seen[p]
            gkk = G_ctx[c, k, k]
            gam1_0 = dx_diag[c, p] / gkk
            base_wss += gam1_0 * gam1_0 * A_cache[c, p] + F_static[c, p] - 2.0 * gam1_0 * D_cache[c, p]
            bk = 0.0
            ck = 0.0
            ek = 0.0
            for l in range(N):
                gv_l = G_ctx[c, l, v]
                bk += T_ctx[c, l, p] * gv_l * gv_l
                ck += G_tilde_S[c, l, p] * gv_l
                ek += Y_tilde[c, l, p] * gv_l
            B_arr[c, p] = bk
            C_arr[c, p] = ck
            E_arr[c, p] = ek

    d_lik = np.full(Ts, np.inf, dtype=np.float64)
    alphas = np.zeros((Ts, C), dtype=np.float64)
    dens = np.ones((Ts, C), dtype=np.float64)

    for t in range(Ts):
        dW = w_grid[t] - w_old
        if dW == 0.0:
            d_lik[t] = 0.0
            continue
        valid = True
        wss = 0.0
        for c in range(C):
            dA = S_ctx[c, v] * dW
            den = 1.0 - dA * G_ctx[c, u, v]
            if den <= eps_det:
                valid = False
                break
            alpha = dA / den
            alphas[t, c] = alpha
            dens[t, c] = den
            for p in range(P):
                k = seen[p]
                ak = G_ctx[c, u, k]
                gkk_new = G_ctx[c, k, k] + alpha * ak * G_ctx[c, k, v]
                if abs(gkk_new) < 1e-10:
                    valid = False
                    break
                gam1 = dx_diag[c, p] / gkk_new
                gam2 = alpha * ak * gam1
                wss += (
                    gam1 * gam1 * A_cache[c, p]
                    + gam2 * gam2 * B_arr[c, p]
                    + F_static[c, p]
                    + 2.0 * gam1 * gam2 * C_arr[c, p]
                    - 2.0 * gam1 * D_cache[c, p]
                    - 2.0 * gam2 * E_arr[c, p]
                )
            if not valid:
                break
        if valid:
            d_lik[t] = 0.5 * (wss - base_wss)

    return d_lik, alphas, dens


@njit
def _apply_rank1_update_numba(
    u, v, alpha_vec, S_ctx, G_ctx, G_tilde_S, Y_tilde, T_ctx, seen, A_cache, D_cache,
):
    C = S_ctx.shape[0]
    N = S_ctx.shape[1]
    P = seen.shape[0]
    col_v = np.empty(N, dtype=np.float64)
    row_u = np.empty(N, dtype=np.float64)

    for c in range(C):
        alpha = alpha_vec[c]
        if alpha == 0.0:
            continue
        for l in range(N):
            col_v[l] = G_ctx[c, l, v]
            row_u[l] = G_ctx[c, u, l]
        for l in range(N):
            ac = alpha * col_v[l]
            for m in range(N):
                G_ctx[c, l, m] += ac * row_u[m]
        for p in range(P):
            k = seen[p]
            ak = 0.0
            dk = 0.0
            for l in range(N):
                g_lk = G_ctx[c, l, k]
                gt_lp = T_ctx[c, l, p] * g_lk
                G_tilde_S[c, l, p] = gt_lp
                ak += gt_lp * g_lk
                dk += Y_tilde[c, l, p] * g_lk
            A_cache[c, p] = ak
            D_cache[c, p] = dk


@njit
def _eval_cached_lik_numba(G_ctx, A_cache, D_cache, F_static, seen, dx_diag):
    C = G_ctx.shape[0]
    P = seen.shape[0]
    wss = 0.0
    for c in range(C):
        for p in range(P):
            k = seen[p]
            gam1 = dx_diag[c, p] / G_ctx[c, k, k]
            wss += gam1 * gam1 * A_cache[c, p] + F_static[c, p] - 2.0 * gam1 * D_cache[c, p]
    return 0.5 * wss


@njit
def _sample_categorical_log_weights(energies, beta):
    n = energies.shape[0]
    emin = np.inf
    for i in range(n):
        if energies[i] < emin:
            emin = energies[i]
    if not np.isfinite(emin):
        return -1
    probs = np.empty(n, dtype=np.float64)
    s = 0.0
    for i in range(n):
        if np.isfinite(energies[i]):
            v = math.exp(-beta * (energies[i] - emin))
            probs[i] = v
            s += v
        else:
            probs[i] = 0.0
    if s <= 0.0:
        return -1
    r = np.random.random() * s
    acc = 0.0
    for i in range(n):
        acc += probs[i]
        if acc >= r:
            return i
    return n - 1


@njit
def _run_sub_sweep_no_sbm(
    W, W_idx, counts, E_arr, w_grid, grid_abs, grid_sidx, zero_idx,
    S_ctx, G_ctx, G_tilde_S, Y_tilde, T_ctx, seen, dx_diag,
    A_cache, D_cache, F_static, beta, lam_w, lam_edge, eps_prior, eps_det,
    n_moves, edge_pairs, prior_unary, E_track, seed,
):
    """Fast Numba-only Gibbs line-sweep tracking exact incremental energies."""
    np.random.seed(seed)
    n_pairs = edge_pairs.shape[0]
    Ts = w_grid.shape[0]
    C = S_ctx.shape[0]
    n_dir = n_pairs
    E = E_arr[0]
    n_acc = 0
    max_amp = 1.0

    for _ in range(n_moves):
        pi = np.random.randint(0, n_pairs)
        u = edge_pairs[pi, 0]
        v = edge_pairs[pi, 1]
        old_i = W_idx[v, u]
        w_old = W[v, u]
        old_s = grid_sidx[old_i]
        p_old = prior_unary[v, u, old_s]

        d_lik, alphas, dens = _eval_3gemv_line_numba(
            u, v, w_old, w_grid, S_ctx, G_ctx, G_tilde_S, Y_tilde, T_ctx,
            seen, dx_diag, A_cache, D_cache, F_static, eps_det,
        )
        enes = np.empty(Ts, dtype=np.float64)
        d_mdls = np.empty(Ts, dtype=np.float64)
        d_topos = np.empty(Ts, dtype=np.float64)
        d_exts = np.empty(Ts, dtype=np.float64)

        for t in range(Ts):
            if not np.isfinite(d_lik[t]):
                enes[t] = np.inf
                d_mdls[t] = 0.0
                d_topos[t] = 0.0
                d_exts[t] = 0.0
                continue
            dm = _weight_mdl_delta(E, counts, grid_abs, old_i, t, zero_idx, lam_w, lam_edge, eps_prior)
            dt = 0.0
            if old_i == zero_idx and t != zero_idx:
                dt = math.log(n_dir - E) - math.log(E + 1.0)
            elif old_i != zero_idx and t == zero_idx:
                dt = math.log(E) - math.log(n_dir - E + 1.0)
            de = prior_unary[v, u, grid_sidx[t]] - p_old
            d_mdls[t] = dm
            d_topos[t] = dt
            d_exts[t] = de
            enes[t] = beta * d_lik[t] + dm + dt + de

        choice = _sample_categorical_log_weights(enes, 1.0)
        if choice >= 0 and choice != old_i:
            _apply_rank1_update_numba(
                u, v, alphas[choice], S_ctx, G_ctx, G_tilde_S, Y_tilde, T_ctx,
                seen, A_cache, D_cache,
            )
            if old_i != zero_idx:
                counts[old_i] -= 1
                E -= 1
            if choice != zero_idx:
                counts[choice] += 1
                E += 1
            W_idx[v, u] = choice
            W[v, u] = w_grid[choice]
            E_track[0] += d_lik[choice]
            E_track[1] += d_mdls[choice]
            E_track[2] += d_topos[choice]
            E_track[3] += d_exts[choice]
            n_acc += 1
            amp_step = 1.0
            for c in range(C):
                inv_d = 1.0 / abs(dens[choice, c])
                if inv_d > amp_step:
                    amp_step = inv_d
            max_amp *= amp_step

    E_arr[0] = E
    return n_acc, max_amp


# ---------------------------------------------------------------------------
# Helpers: normalization, caches, Freivalds drift check, NestedBlockState
# ---------------------------------------------------------------------------

def _normalize_prior_unary(prior_unary, N):
    if prior_unary is None:
        return np.zeros((N, N, 3), dtype=np.float64)
    p = np.asarray(prior_unary, dtype=np.float64)
    if p.ndim == 2:
        out = np.zeros((N, N, 3), dtype=np.float64)
        out[:, :, 0] = p
        out[:, :, 2] = p
        return out
    if p.shape == (N, N, 3):
        return np.ascontiguousarray(p, dtype=np.float64)
    raise ValueError(f"Expected prior_unary of shape {(N, N)} or {(N, N, 3)}, got {p.shape}")


def _init_caches(W, S_ctx, Y_ctx, T_ctx, seen):
    C, N = S_ctx.shape
    P = seen.shape[0]
    I_N = np.eye(N, dtype=np.float64)
    G_ctx = np.empty((C, N, N), dtype=np.float64)
    G_tilde_S = np.empty((C, N, P), dtype=np.float64)
    Y_tilde = np.empty((C, N, P), dtype=np.float64)
    A_cache = np.empty((C, P), dtype=np.float64)
    D_cache = np.empty((C, P), dtype=np.float64)
    F_static = np.empty((C, P), dtype=np.float64)

    for c in range(C):
        A_mat = S_ctx[c, :, None] * W
        G_ctx[c] = np.linalg.inv(I_N - A_mat)
        for p in range(P):
            k = seen[p]
            yt = T_ctx[c, :, p] * Y_ctx[c, :, p]
            Y_tilde[c, :, p] = yt
            F_static[c, p] = float(np.sum(yt * Y_ctx[c, :, p]))
            g_col = G_ctx[c, :, k]
            gt_col = T_ctx[c, :, p] * g_col
            G_tilde_S[c, :, p] = gt_col
            A_cache[c, p] = float(np.sum(gt_col * g_col))
            D_cache[c, p] = float(np.sum(yt * g_col))
    return G_ctx, G_tilde_S, Y_tilde, A_cache, D_cache, F_static


def _exact_resync_caches(W, S_ctx, G_ctx, G_tilde_S, Y_tilde, T_ctx, seen, A_cache, D_cache):
    C, N = S_ctx.shape
    P = seen.shape[0]
    I_N = np.eye(N, dtype=np.float64)
    for c in range(C):
        G_ctx[c] = np.linalg.inv(I_N - S_ctx[c, :, None] * W)
        for p in range(P):
            k = seen[p]
            g_col = G_ctx[c, :, k]
            gt_col = T_ctx[c, :, p] * g_col
            G_tilde_S[c, :, p] = gt_col
            A_cache[c, p] = float(np.sum(gt_col * g_col))
            D_cache[c, p] = float(np.sum(Y_tilde[c, :, p] * g_col))


def _freivalds_check_and_resync(W, S_ctx, G_ctx, G_tilde_S, Y_tilde, T_ctx, seen, A_cache, D_cache, rng, tol=1e-8):
    C, N = S_ctx.shape
    z = rng.choice(np.array([-1.0, 1.0]), size=N)
    max_res = 0.0
    for c in range(C):
        Gz = G_ctx[c] @ z
        res = float(np.max(np.abs(Gz - S_ctx[c] * (W @ Gz) - z)))
        if res > max_res:
            max_res = res
    if max_res > tol or not np.isfinite(max_res):
        _exact_resync_caches(W, S_ctx, G_ctx, G_tilde_S, Y_tilde, T_ctx, seen, A_cache, D_cache)
        return True, max_res
    return False, max_res


def _build_nested_block_state(W, use_deg_corr=True):
    N = W.shape[0]
    g = gt.Graph(directed=True)
    g.add_vertex(N)
    rows, cols = np.nonzero(W)
    for tgt, src in zip(rows, cols):
        g.add_edge(int(src), int(tgt))
    ew = g.new_ep("int", val=1)
    ns = gt.NestedBlockState(g, state_args=dict(deg_corr=use_deg_corr, eweight=ew))
    bs0 = ns.levels[0]
    ea = bs0._get_entropy_args(dict())
    return g, ns, bs0, ea


def _attempt_rank2_swap(
    rep, w_grid, zero_idx, S_ctx, T_ctx, seen, dx_diag, F_static,
    p_unary, beta_r, use_sbm, n_dir, eps_det, rng,
):
    """
    Exact symmetric rank-2 edge-swap move (preserving E and weight counts, so d_mdl = 0):
      - With prob 0.5: edge reversal (u -> v) => (v -> u) keeping weight w
      - With prob 0.5: parent swap   (u1 -> v) => (u2 -> v) keeping weight w
    Uses sequential exact two-step Sherman-Morrison on a scratch copy of G only when
    an active edge exists; exact C++ NestedBlockState two-step delta.
    """
    W = rep["W"]
    N = W.shape[0]
    nz_v, nz_u = np.nonzero(W)
    if len(nz_v) == 0:
        return False
    pick = int(rng.integers(0, len(nz_v)))
    u1, v1 = int(nz_u[pick]), int(nz_v[pick])
    w_val = float(W[v1, u1])
    w_idx = int(rep["W_idx"][v1, u1])
    s_idx = _sign_idx_from_val(w_val)

    if rng.random() < 0.5:
        # Edge reversal: (u1 -> v1) => (v1 -> u1)
        u2, v2 = v1, u1
        if W[v2, u2] != 0.0:
            return False
    else:
        # Parent swap: (u1 -> v1) => (u2 -> v1)
        u2, v2 = int(rng.integers(0, N)), v1
        if u2 == v1 or u2 == u1 or W[v2, u2] != 0.0:
            return False

    C = S_ctx.shape[0]
    # Check first Sherman-Morrison pole (remove u1 -> v1)
    alphas1 = np.empty(C, dtype=np.float64)
    dens1 = np.empty(C, dtype=np.float64)
    for c in range(C):
        dA1 = S_ctx[c, v1] * (-w_val)
        den1 = 1.0 - dA1 * rep["G"][c, u1, v1]
        if den1 <= eps_det:
            return False
        alphas1[c] = dA1 / den1
        dens1[c] = den1

    # Compute intermediate G_tmp after step 1 (remove u1 -> v1)
    G_tmp = rep["G"].copy()
    for c in range(C):
        col_v = G_tmp[c, :, v1].copy()
        row_u = G_tmp[c, u1, :].copy()
        G_tmp[c] += alphas1[c] * np.outer(col_v, row_u)

    # Check second Sherman-Morrison pole (add u2 -> v2)
    alphas2 = np.empty(C, dtype=np.float64)
    dens2 = np.empty(C, dtype=np.float64)
    for c in range(C):
        dA2 = S_ctx[c, v2] * w_val
        den2 = 1.0 - dA2 * G_tmp[c, u2, v2]
        if den2 <= eps_det:
            return False
        alphas2[c] = dA2 / den2
        dens2[c] = den2

    # Apply step 2 to G_tmp
    for c in range(C):
        col_v = G_tmp[c, :, v2].copy()
        row_u = G_tmp[c, u2, :].copy()
        G_tmp[c] += alphas2[c] * np.outer(col_v, row_u)

    # Compute exact new likelihood energy from G_tmp
    P = seen.shape[0]
    wss_new = 0.0
    A_new = np.empty((C, P), dtype=np.float64)
    D_new = np.empty((C, P), dtype=np.float64)
    for c in range(C):
        for p in range(P):
            k = seen[p]
            gkk = G_tmp[c, k, k]
            if abs(gkk) < 1e-10:
                return False
            g_col = G_tmp[c, :, k]
            ak = float(np.sum(T_ctx[c, :, p] * g_col * g_col))
            dk = float(np.sum(rep["Yt"][c, :, p] * g_col))
            gam1 = dx_diag[c, p] / gkk
            wss_new += gam1 * gam1 * ak + F_static[c, p] - 2.0 * gam1 * dk
            A_new[c, p] = ak
            D_new[c, p] = dk
    E_lik_new = 0.5 * wss_new
    d_lik = E_lik_new - rep["E_track"][0]

    # Exact external prior delta (zero_idx -> s_idx at (v2,u2), s_idx -> zero_idx at (v1,u1))
    d_ext = (p_unary[v2, u2, s_idx] - p_unary[v2, u2, 1]) + (p_unary[v1, u1, 1] - p_unary[v1, u1, s_idx])

    # Exact SBM delta (two-step sequential modification; revert if rejected)
    d_sbm = 0.0
    if use_sbm:
        bs0 = rep["bs0"]
        ea = rep["ea"]
        d1 = float(bs0._state.modify_edge_dS(u1, v1, -1, ea))
        bs0.modify_edge(u1, v1, -1)
        d2 = float(bs0._state.modify_edge_dS(u2, v2, 1, ea))
        d_sbm = d1 + d2
        # Decide acceptance before touching step 2 (likelihood tempering: beta_r * d_lik + d_prior)
        dE = beta_r * d_lik + d_sbm + d_ext
        accept = (dE <= 0.0) or (math.log(rng.random()) < -dE)
        if not accept:
            bs0.modify_edge(u1, v1, 1)  # exact revert
            return False
        bs0.modify_edge(u2, v2, 1)
    else:
        dE = beta_r * d_lik + d_ext
        accept = (dE <= 0.0) or (math.log(rng.random()) < -dE)
        if not accept:
            return False

    # Commit accepted rank-2 swap
    rep["G"] = G_tmp
    rep["A"] = A_new
    rep["D"] = D_new
    for c in range(C):
        for p in range(P):
            k = seen[p]
            rep["GtS"][c, :, p] = T_ctx[c, :, p] * G_tmp[c, :, k]
    W[v1, u1] = 0.0
    W[v2, u2] = w_val
    rep["W_idx"][v1, u1] = zero_idx
    rep["W_idx"][v2, u2] = w_idx
    rep["E_track"][0] = E_lik_new
    rep["E_track"][2] += d_sbm
    rep["E_track"][3] += d_ext
    rep["acc_since_sync"] += 2
    rep["amp"] *= max(1.0, float(np.max(1.0 / np.abs(dens1)))) * max(1.0, float(np.max(1.0 / np.abs(dens2))))
    return True


def _adapt_nrpt_betas(betas, swap_acc, swap_att, beta_min):
    """
    Equalize the NRPT communication barrier Lambda(beta) across adjacent replicas
    using smoothed empirical rejection rates r_l = clip(1 - a_l, 0.02, 0.98).
    Keeps betas[0] = 1.0 and betas[-1] = beta_min fixed.
    """
    R = len(betas)
    if R <= 2:
        return betas
    # Compute cumulative barrier at current (monotone decreasing) betas
    rates = np.array([
        (swap_acc[l] + 0.5) / (swap_att[l] + 1.0)
        for l in range(R - 1)
    ], dtype=np.float64)
    rej = np.clip(1.0 - rates, 0.02, 0.98)
    lam = np.concatenate([[0.0], np.cumsum(rej)])
    lam_tot = lam[-1]
    if lam_tot <= 1e-8:
        return betas
    # Interpolate in log(beta) space so temperatures remain strictly geometric locally
    log_b = np.log(betas)
    targets = np.linspace(0.0, lam_tot, R)
    new_log_b = np.interp(targets, lam, log_b)
    new_betas = np.exp(new_log_b)
    new_betas[0] = 1.0
    new_betas[-1] = beta_min
    # Enforce strict decreasing order
    for i in range(1, R - 1):
        new_betas[i] = min(new_betas[i], new_betas[i - 1] * 0.999)
        new_betas[i] = max(new_betas[i], beta_min * 1.001)
    return new_betas


# ---------------------------------------------------------------------------
# Public Exact Energy, Diagnostics, Post-hoc Filters, DA Refinement, PT
# ---------------------------------------------------------------------------

def compute_exact_energy(
    W, w_grid, zero_idx, S_ctx, Y_ctx, T_ctx, seen, dx_diag,
    lam_w=0.25, lam_edge=0.0, eps_prior=0.5, use_sbm=False, ns=None, prior_unary=None,
):
    N = W.shape[0]
    C = S_ctx.shape[0]
    P = seen.shape[0]
    I_N = np.eye(N, dtype=np.float64)

    lik = 0.0
    for c in range(C):
        try:
            G = np.linalg.inv(I_N - S_ctx[c, :, None] * W)
        except np.linalg.LinAlgError:
            return np.inf
        for p in range(P):
            k = int(seen[p])
            gkk = G[k, k]
            if abs(gkk) < 1e-10:
                return np.inf
            y_hat = dx_diag[c, p] * (G[:, k] / gkk)
            diff = y_hat - Y_ctx[c, :, p]
            lik += 0.5 * float(np.sum(T_ctx[c, :, p] * diff * diff))

    grid_abs = np.abs(w_grid)
    counts = np.zeros(len(w_grid), dtype=np.int64)
    E = 0
    for tgt in range(N):
        for src in range(N):
            if tgt == src:
                continue
            idx = int(np.argmin(np.abs(w_grid - W[tgt, src])))
            if idx != zero_idx:
                counts[idx] += 1
                E += 1
    n_dir = N * (N - 1)
    mdl = float(_weight_mdl_energy(E, counts, grid_abs, lam_w, lam_edge, eps_prior, n_dir))

    if use_sbm and ns is not None:
        topo = float(ns.entropy())
    else:
        topo = float(gammaln(n_dir + 1.0) - gammaln(E + 1.0) - gammaln(n_dir - E + 1.0))

    p_u = _normalize_prior_unary(prior_unary, N)
    ext = 0.0
    for tgt in range(N):
        for src in range(N):
            if tgt != src:
                ext += p_u[tgt, src, _sign_idx_from_val(W[tgt, src])]

    return lik + mdl + topo + ext


def _project_to_grid(W, w_grid, S_ctx):
    N = W.shape[0]
    zero_idx = int(np.argmin(np.abs(w_grid)))
    Wp = np.zeros_like(W)
    idx_mat = np.full((N, N), zero_idx, dtype=np.int64)
    for i in range(N):
        for j in range(N):
            if i == j or W[i, j] == 0.0:
                continue
            idx = int(np.argmin(np.abs(w_grid - W[i, j])))
            Wp[i, j] = w_grid[idx]
            idx_mat[i, j] = idx
    for _ in range(10):
        ok = True
        for c in range(S_ctx.shape[0]):
            mr = float(np.max(np.real(np.linalg.eigvals(S_ctx[c, :, None] * Wp))))
            if mr >= 0.90:
                ok = False
                break
        if ok:
            break
        Wp *= 0.8
        for i in range(N):
            for j in range(N):
                if i == j:
                    continue
                idx = int(np.argmin(np.abs(w_grid - Wp[i, j])))
                Wp[i, j] = w_grid[idx]
                idx_mat[i, j] = idx
    counts = np.zeros(len(w_grid), dtype=np.int64)
    E = 0
    for i in range(N):
        for j in range(N):
            if i != j and idx_mat[i, j] != zero_idx:
                counts[idx_mat[i, j]] += 1
                E += 1
    return Wp, idx_mat, counts, E


def compute_split_rhat_and_ess(chains):
    X = np.asarray(chains, dtype=np.float64)
    if X.ndim == 2:
        X = X[:, :, None]
    M, T, D = X.shape
    half = T // 2
    if half < 4 or M < 2:
        return {"max_rhat": np.nan, "median_rhat": np.nan, "min_bulk_ess": np.nan, "median_bulk_ess": np.nan, "min_tail_ess": np.nan}
    Xs = np.concatenate([X[:, :half, :], X[:, half:2 * half, :]], axis=0)
    Ms, Ts, _ = Xs.shape

    rhats, bulks, tails = [], [], []
    for d in range(D):
        Y = Xs[:, :, d]
        if np.std(Y) < 1e-12:
            continue
        c_means = Y.mean(axis=1)
        c_vars = Y.var(axis=1, ddof=1)
        W_var = float(np.mean(c_vars))
        B_var = float(Ts * np.var(c_means, ddof=1))
        var_hat = ((Ts - 1.0) / Ts) * W_var + (1.0 / Ts) * B_var
        if W_var <= 1e-15:
            continue
        rhats.append(float(np.sqrt(max(1.0, var_hat / W_var))))

        def _ess_1d(arr):
            arr_c = arr - arr.mean(axis=1, keepdims=True)
            v = float(np.mean(arr_c * arr_c))
            if v <= 1e-15:
                return float(Ms * Ts)
            max_lag = min(Ts // 2, 100)
            rho_sum = 0.0
            for lag in range(1, max_lag):
                rho = float(np.mean(arr_c[:, :-lag] * arr_c[:, lag:])) / v
                if lag % 2 == 1 and rho < 0.0:
                    break
                rho_sum += rho
            tau = max(1.0, 1.0 + 2.0 * rho_sum)
            return float((Ms * Ts) / tau)

        bulks.append(_ess_1d(Y))
        q05 = np.quantile(Y, 0.05)
        q95 = np.quantile(Y, 0.95)
        tails.append(min(_ess_1d((Y <= q05).astype(np.float64)), _ess_1d((Y >= q95).astype(np.float64))))

    if not rhats:
        return {"max_rhat": 1.0, "median_rhat": 1.0, "min_bulk_ess": float(Ms * Ts), "median_bulk_ess": float(Ms * Ts), "min_tail_ess": float(Ms * Ts)}
    return {
        "max_rhat": float(np.max(rhats)),
        "median_rhat": float(np.median(rhats)),
        "min_bulk_ess": float(np.min(bulks)),
        "median_bulk_ess": float(np.median(bulks)),
        "min_tail_ess": float(np.min(tails)),
    }


def filter_hurwitz_stable(W_ensemble, S_list, max_real_eig=0.95):
    keep = []
    for W in W_ensemble:
        stable = True
        for s in S_list:
            mr = float(np.max(np.real(np.linalg.eigvals(s[:, None] * W))))
            if mr > max_real_eig or not np.isfinite(mr):
                stable = False
                break
        if stable:
            keep.append(W)
    return np.array(keep, dtype=np.float64) if keep else np.asarray(W_ensemble, dtype=np.float64)


def reweight_ensemble_nonlinear_ift(W_ensemble, b_list, Y_list, T_list, seen_targets, eta_list, S_list, dx_diag_list, eps_b=0.05, temper=1.0):
    log_w = np.full(len(W_ensemble), -np.inf, dtype=np.float64)
    for i, W in enumerate(W_ensemble):
        l_lin, _ = linear_adjoint_loss_and_grad(W, S_list, Y_list, T_list, seen_targets, dx_diag_list)
        l_nl, _ = nonlinear_ift_loss_and_grad(W, b_list, Y_list, T_list, seen_targets, eta_list, eps_b=eps_b)
        if np.isfinite(l_lin) and np.isfinite(l_nl):
            log_w[i] = -temper * (l_nl - l_lin)
    finite = np.isfinite(log_w)
    if not np.any(finite):
        return np.full(len(W_ensemble), 1.0 / len(W_ensemble))
    lw = log_w - np.max(log_w[finite])
    w = np.zeros_like(log_w)
    w[finite] = np.exp(lw[finite])
    w /= np.sum(w)
    return w


def run_nonlinear_da_refinement(
    W_ensemble,
    b_list,
    Y_list,
    T_list,
    seen_targets,
    eta_list,
    S_list,
    dx_diag_list,
    w_grid,
    lam_w=0.4,
    lam_edge=0.0,
    eps_prior=1.0,
    prior_unary=None,
    n_steps=40,
    eps_b=0.05,
    eps_det=1e-4,
    noise_scale=1.0,
    seed=42,
):
    """
    Delayed-Acceptance Metropolis-Hastings (DA-MH) refinement targeting the exact
    nonlinear steady-state likelihood + quantized-weight MDL prior (zero importance-
    weight degeneracy).

    Stage 1 proposes a single-edge change on w_grid using exact fast linear-response
    delta energy; Stage 2 accepts/rejects with the exact nonlinear-minus-linear ratio:
        log alpha_2 = -(E_nl(W') - E_nl(W)) + (E_lin(W') - E_lin(W)).
    """
    rng = np.random.default_rng(seed)
    N = W_ensemble.shape[1]
    seen = np.asarray(seen_targets, dtype=int)
    w_grid = np.asarray(w_grid, dtype=np.float64)
    grid_abs = np.abs(w_grid)
    zero_idx = int(np.argmin(grid_abs))
    p_u = _normalize_prior_unary(prior_unary, N)
    S_ctx = np.asarray(S_list, dtype=np.float64)
    Y_ctx = np.asarray(Y_list, dtype=np.float64)
    T_ctx = np.asarray(T_list, dtype=np.float64) * float(noise_scale)
    dx_diag = np.asarray(dx_diag_list, dtype=np.float64)
    T_scaled_list = [T * float(noise_scale) for T in T_list]

    def _nl_lik(W_mat):
        val = 0.0
        for b, Y, T, eta_v in zip(b_list, Y_list, T_scaled_list, eta_list):
            bc = np.clip(b, eps_b, 1.0 - eps_b)
            for p, k in enumerate(seen):
                xs, ok = solve_nonlinear_fixed_point(W_mat, bc, ko_idx=int(k), eta=float(eta_v[p]), eps_b=eps_b, return_status=True)
                if not ok:
                    return np.inf
                r = (xs - bc) - Y[:, p]
                val += 0.5 * float(np.sum(T[:, p] * r * r))
        return val

    refined = []
    n_stage1_acc = 0
    n_stage2_acc = 0

    for W_init in W_ensemble:
        W = W_init.copy()
        Wp, W_idx, counts, E_val = _project_to_grid(W, w_grid, S_ctx)
        W = Wp
        G_ctx, GtS, Yt, A_c, D_c, F_s = _init_caches(W, S_ctx, Y_ctx, T_ctx, seen)
        e_nl = _nl_lik(W)
        if not np.isfinite(e_nl):
            refined.append(W)
            continue

        # Propose from active edges + random inactive pairs
        for _ in range(n_steps):
            if rng.random() < 0.5 and E_val > 0:
                nz_v, nz_u = np.nonzero(W)
                pick = int(rng.integers(0, len(nz_v)))
                u, v = int(nz_u[pick]), int(nz_v[pick])
            else:
                v = int(rng.integers(0, N))
                u = int(rng.integers(0, N - 1))
                if u >= v:
                    u += 1
            old_i = int(W_idx[v, u])
            # Pick a local neighbor index on the grid (fast symmetric random walk)
            delta_i = int(rng.choice([-2, -1, 1, 2]))
            new_i = old_i + delta_i
            if new_i < 0 or new_i >= len(w_grid) or new_i == old_i:
                continue

            dW = w_grid[new_i] - w_grid[old_i]
            # Stage 1: fast linear energy delta + MDL + ext
            d_lik_vec, alphas, dens = _eval_3gemv_line_numba(
                u, v, W[v, u], np.array([w_grid[old_i], w_grid[new_i]]),
                S_ctx, G_ctx, GtS, Yt, T_ctx, seen, dx_diag, A_c, D_c, F_s, eps_det,
            )
            d_lin = float(d_lik_vec[1])
            if not np.isfinite(d_lin):
                continue
            d_mdl = float(_weight_mdl_delta(E_val, counts, grid_abs, old_i, new_i, zero_idx, lam_w, lam_edge, eps_prior))
            d_ext = float(p_u[v, u, _sign_idx_from_val(w_grid[new_i])] - p_u[v, u, _sign_idx_from_val(w_grid[old_i])])
            d_s1 = d_lin + d_mdl + d_ext
            if d_s1 > 0.0 and math.log(rng.random()) >= -d_s1:
                continue
            n_stage1_acc += 1

            # Stage 2: exact nonlinear correction
            W_try = W.copy()
            W_try[v, u] = w_grid[new_i]
            e_nl_try = _nl_lik(W_try)
            if not np.isfinite(e_nl_try):
                continue
            log_acc2 = -(e_nl_try - e_nl) + d_lin
            if log_acc2 >= 0.0 or math.log(rng.random()) < log_acc2:
                _apply_rank1_update_numba(
                    u, v, alphas[1], S_ctx, G_ctx, GtS, Yt, T_ctx, seen, A_c, D_c,
                )
                if old_i != zero_idx:
                    counts[old_i] -= 1
                    E_val -= 1
                if new_i != zero_idx:
                    counts[new_i] += 1
                    E_val += 1
                W_idx[v, u] = new_i
                W[v, u] = w_grid[new_i]
                e_nl = e_nl_try
                n_stage2_acc += 1

        refined.append(W)

    return np.array(refined, dtype=np.float64), {
        "stage1_accepts": int(n_stage1_acc),
        "stage2_accepts": int(n_stage2_acc),
        "stage2_cond_rate": float(n_stage2_acc / max(1, n_stage1_acc)),
    }


def _estimate_eb_noise_scale(W_ref, S_ctx, Y_ctx, T_ctx, seen, dx_diag, floor=1e-4):
    """
    Global Empirical Bayes residual precision multiplier:
        kappa = min(1.0, M_obs / (2 * E_lik(W_ref) + eps))
    Absorbs unmodeled nonlinear sigmoid-curvature error and calibrates PT energy scale.
    """
    M_obs = float(np.sum(T_ctx > 0.0))
    if M_obs <= 0.0 or W_ref is None:
        return 1.0
    C, N = S_ctx.shape
    P = seen.shape[0]
    I_N = np.eye(N, dtype=np.float64)
    lik = 0.0
    for c in range(C):
        try:
            G = np.linalg.inv(I_N - S_ctx[c, :, None] * W_ref)
        except np.linalg.LinAlgError:
            return 1.0
        for p in range(P):
            k = int(seen[p])
            gkk = G[k, k]
            if abs(gkk) < 1e-10:
                return 1.0
            r = dx_diag[c, p] * (G[:, k] / gkk) - Y_ctx[c, :, p]
            lik += 0.5 * float(np.sum(T_ctx[c, :, p] * r * r))
    if not np.isfinite(lik) or lik <= 0.0:
        return 1.0
    kappa = min(1.0, M_obs / (2.0 * lik + 1e-8))
    return float(max(floor, kappa))


def run_pt_sherman_morrison(
    S_list,
    Y_list,
    T_list,
    seen_targets,
    dx_diag_list,
    w_grid=None,
    n_replicas=12,
    beta_min=0.01,
    adapt_betas=True,
    adapt_interval=10,
    n_sweeps=80,
    burn_in=40,
    moves_per_sweep=None,
    rank2_swaps_per_sweep=10,
    lam_w=0.3,
    lam_edge=0.0,
    eps_prior=0.5,
    use_sbm=True,
    sbm_interval=5,
    eps_det=1e-4,
    W_inits=None,
    prior_unary=None,
    noise_scale_mode="empirical_bayes",
    noise_scale_fixed=1.0,
    n_chains=2,
    seed=42,
):
    """
    Run v2 Adaptive Non-Reversible Parallel Tempering (NRPT) with exact 3-GEMV
    Sherman-Morrison line sweeps, rank-2 edge swaps, signed H1/H2 priors, and
    fast C++ NestedBlockState DC-SBM coupling.
    """
    S_ctx = np.ascontiguousarray(np.stack(S_list, axis=0), dtype=np.float64)
    Y_ctx = np.ascontiguousarray(np.stack(Y_list, axis=0), dtype=np.float64)
    T_raw = np.ascontiguousarray(np.stack(T_list, axis=0), dtype=np.float64)
    seen = np.ascontiguousarray(seen_targets, dtype=np.int64)
    dx_diag = np.ascontiguousarray(np.stack(dx_diag_list, axis=0), dtype=np.float64)

    C, N = S_ctx.shape
    P = seen.shape[0]
    if w_grid is None:
        w_grid = np.linspace(-3.0, 3.0, 25, dtype=np.float64)  # step 0.25
    else:
        w_grid = np.ascontiguousarray(w_grid, dtype=np.float64)
    grid_abs = np.abs(w_grid)
    grid_sidx = np.array([_sign_idx_from_val(w) for w in w_grid], dtype=np.int64)
    zero_idx = int(np.argmin(grid_abs))

    # Empirical Bayes noise calibration (computed once from W_inits[0] & strictly frozen!)
    if noise_scale_mode == "empirical_bayes" and W_inits is not None and len(W_inits) > 0:
        noise_scale = _estimate_eb_noise_scale(W_inits[0], S_ctx, Y_ctx, T_raw, seen, dx_diag)
    elif noise_scale_mode == "fixed":
        noise_scale = float(noise_scale_fixed)
    else:
        noise_scale = 1.0
    T_ctx = np.ascontiguousarray(T_raw * noise_scale, dtype=np.float64)

    if moves_per_sweep is None:
        moves_per_sweep = max(40, min(500, N * (N - 1) // 2))

    pairs = [(u, v) for v in range(N) for u in range(N) if u != v]
    edge_pairs = np.ascontiguousarray(pairs, dtype=np.int64)
    n_dir = len(pairs)
    p_unary = _normalize_prior_unary(prior_unary, N)

    all_chain_draws = []
    all_chain_energies = []
    final_betas = None
    post_swap_att = np.zeros(max(1, n_replicas - 1), dtype=np.int64)
    post_swap_acc = np.zeros(max(1, n_replicas - 1), dtype=np.int64)
    total_resyncs = 0
    total_r2_acc = 0

    adapt_end = burn_in // 2 if (adapt_betas and n_replicas > 2 and burn_in >= 10) else 0

    for ch in range(n_chains):
        rng = np.random.default_rng(seed + 10000 * ch)
        betas = np.geomspace(1.0, beta_min, n_replicas) if n_replicas > 1 else np.array([1.0])
        win_att = np.zeros(max(1, n_replicas - 1), dtype=np.int64)
        win_acc = np.zeros(max(1, n_replicas - 1), dtype=np.int64)

        replicas = []
        for r in range(n_replicas):
            if W_inits is not None and len(W_inits) > 0:
                W0 = W_inits[(ch * n_replicas + r) % len(W_inits)].copy()
            else:
                W0 = np.zeros((N, N), dtype=np.float64)
            if ch > 0 and r == 0 and np.any(W0 != 0):
                noise_mask = rng.random((N, N)) < 0.03
                np.fill_diagonal(noise_mask, False)
                W0[noise_mask] = rng.choice(w_grid, size=int(noise_mask.sum()))
            Wp, W_idx, counts, E = _project_to_grid(W0, w_grid, S_ctx)
            G_ctx, G_tilde_S, Y_tilde, A_c, D_c, F_s = _init_caches(Wp, S_ctx, Y_ctx, T_ctx, seen)
            if use_sbm:
                g_sbm, ns, bs0, ea = _build_nested_block_state(Wp)
                e_topo = float(ns.entropy())
            else:
                g_sbm = ns = bs0 = ea = None
                e_topo = float(gammaln(n_dir + 1.0) - gammaln(E + 1.0) - gammaln(n_dir - E + 1.0))

            e_lik = float(_eval_cached_lik_numba(G_ctx, A_c, D_c, F_s, seen, dx_diag))
            e_mdl = float(_weight_mdl_energy(E, counts, grid_abs, lam_w, lam_edge, eps_prior, n_dir))
            e_ext = 0.0
            for tgt in range(N):
                for src in range(N):
                    if tgt != src:
                        e_ext += p_unary[tgt, src, _sign_idx_from_val(Wp[tgt, src])]

            replicas.append({
                "W": Wp, "W_idx": W_idx, "counts": counts, "E": np.array([E], dtype=np.int64),
                "G": G_ctx, "GtS": G_tilde_S, "Yt": Y_tilde, "A": A_c, "D": D_c, "F": F_s,
                "g": g_sbm, "ns": ns, "bs0": bs0, "ea": ea,
                "E_track": np.array([e_lik, e_mdl, e_topo, e_ext], dtype=np.float64),
                "acc_since_sync": 0, "amp": 1.0,
            })

        perm = np.arange(n_replicas, dtype=np.int64)
        chain_draws = []
        chain_ene = []

        for sw in range(n_sweeps):
            for lvl in range(n_replicas):
                rid = perm[lvl]
                rep = replicas[rid]
                beta_r = float(betas[lvl])

                if not use_sbm:
                    n_acc, step_amp = _run_sub_sweep_no_sbm(
                        rep["W"], rep["W_idx"], rep["counts"], rep["E"],
                        w_grid, grid_abs, grid_sidx, zero_idx,
                        S_ctx, rep["G"], rep["GtS"], rep["Yt"], T_ctx,
                        seen, dx_diag, rep["A"], rep["D"], rep["F"],
                        beta_r, lam_w, lam_edge, eps_prior, eps_det,
                        moves_per_sweep, edge_pairs, p_unary, rep["E_track"],
                        int(rng.integers(0, 2**31 - 1)),
                    )
                    rep["acc_since_sync"] += n_acc
                    rep["amp"] *= step_amp
                else:
                    bs0 = rep["bs0"]
                    ea = rep["ea"]
                    for _ in range(moves_per_sweep):
                        pi = int(rng.integers(0, n_dir))
                        u = int(edge_pairs[pi, 0])
                        v = int(edge_pairs[pi, 1])
                        old_i = int(rep["W_idx"][v, u])
                        w_old = float(rep["W"][v, u])
                        old_nz = (old_i != zero_idx)
                        p_old = float(p_unary[v, u, grid_sidx[old_i]])

                        d_lik, alphas, dens = _eval_3gemv_line_numba(
                            u, v, w_old, w_grid, S_ctx, rep["G"], rep["GtS"],
                            rep["Yt"], T_ctx, seen, dx_diag, rep["A"], rep["D"],
                            rep["F"], eps_det,
                        )
                        # 12x faster direct C++ NestedBlockState delta (exact match)
                        d_sbm_add = 0.0
                        d_sbm_rem = 0.0
                        if old_nz:
                            d_sbm_rem = float(bs0._state.modify_edge_dS(u, v, -1, ea))
                        else:
                            d_sbm_add = float(bs0._state.modify_edge_dS(u, v, 1, ea))

                        Ts = len(w_grid)
                        enes = np.empty(Ts, dtype=np.float64)
                        d_mdls = np.empty(Ts, dtype=np.float64)
                        d_sbms = np.empty(Ts, dtype=np.float64)
                        d_exts = np.empty(Ts, dtype=np.float64)
                        E_cur = int(rep["E"][0])
                        for t in range(Ts):
                            if not np.isfinite(d_lik[t]):
                                enes[t] = np.inf
                                continue
                            dm = float(_weight_mdl_delta(
                                E_cur, rep["counts"], grid_abs, old_i, t,
                                zero_idx, lam_w, lam_edge, eps_prior,
                            ))
                            new_nz = (t != zero_idx)
                            ds = d_sbm_add if (not old_nz and new_nz) else (d_sbm_rem if (old_nz and not new_nz) else 0.0)
                            de = float(p_unary[v, u, grid_sidx[t]]) - p_old
                            d_mdls[t] = dm
                            d_sbms[t] = ds
                            d_exts[t] = de
                            enes[t] = beta_r * d_lik[t] + dm + ds + de

                        finite = np.isfinite(enes)
                        if not np.any(finite):
                            continue
                        emin = float(np.min(enes[finite]))
                        pr = np.zeros_like(enes)
                        pr[finite] = np.exp(-(enes[finite] - emin))
                        pr /= np.sum(pr)
                        choice = int(rng.choice(Ts, p=pr))

                        if choice != old_i:
                            _apply_rank1_update_numba(
                                u, v, alphas[choice], S_ctx, rep["G"], rep["GtS"],
                                rep["Yt"], T_ctx, seen, rep["A"], rep["D"],
                            )
                            new_nz = (choice != zero_idx)
                            if not old_nz and new_nz:
                                bs0.modify_edge(u, v, 1)
                                rep["E"][0] += 1
                                rep["counts"][choice] += 1
                            elif old_nz and not new_nz:
                                bs0.modify_edge(u, v, -1)
                                rep["E"][0] -= 1
                                rep["counts"][old_i] -= 1
                            else:
                                rep["counts"][old_i] -= 1
                                rep["counts"][choice] += 1
                            rep["W_idx"][v, u] = choice
                            rep["W"][v, u] = w_grid[choice]
                            rep["E_track"][0] += float(d_lik[choice])
                            rep["E_track"][1] += d_mdls[choice]
                            rep["E_track"][2] += d_sbms[choice]
                            rep["E_track"][3] += d_exts[choice]
                            rep["acc_since_sync"] += 1
                            rep["amp"] *= max(1.0, float(np.max(1.0 / np.abs(dens[choice]))))

                    if (sw + 1) % sbm_interval == 0:
                        rep["ns"]._clear_egroups()
                        # Power-posterior likelihood tempering: SBM prior stays at beta = 1.0
                        rep["ns"].multiflip_mcmc_sweep(beta=1.0, niter=2)
                        rep["E_track"][2] = float(rep["ns"].entropy())

                # Exact rank-2 edge-swap moves (reversal + parent swap)
                if rank2_swaps_per_sweep > 0:
                    for _ in range(rank2_swaps_per_sweep):
                        if _attempt_rank2_swap(
                            rep, w_grid, zero_idx, S_ctx, T_ctx, seen, dx_diag,
                            rep["F"], p_unary, beta_r, use_sbm, n_dir, eps_det, rng,
                        ):
                            total_r2_acc += 1

                # Drift-free Freivalds check & exact LU resync (also refreshes E_lik)
                if rep["acc_since_sync"] >= 50 or rep["amp"] > 1e4:
                    did_sync, _ = _freivalds_check_and_resync(
                        rep["W"], S_ctx, rep["G"], rep["GtS"], rep["Yt"],
                        T_ctx, seen, rep["A"], rep["D"], rng,
                    )
                    if did_sync or rep["acc_since_sync"] >= 250 or rep["amp"] > 1e4:
                        if not did_sync:
                            _exact_resync_caches(
                                rep["W"], S_ctx, rep["G"], rep["GtS"], rep["Yt"],
                                T_ctx, seen, rep["A"], rep["D"],
                            )
                        rep["E_track"][0] = float(_eval_cached_lik_numba(
                            rep["G"], rep["A"], rep["D"], rep["F"], seen, dx_diag
                        ))
                        total_resyncs += 1
                        rep["acc_since_sync"] = 0
                        rep["amp"] = 1.0

            # O(R) DEO replica exchange for power posterior p_beta(W) propto exp(-beta*E_lik - E_prior):
            # log_acc = (beta_l - beta_{l+1}) * (E_lik_l - E_lik_{l+1})
            if n_replicas > 1:
                e_lvl = np.array([float(replicas[perm[l]]["E_track"][0]) for l in range(n_replicas)])
                for lvl in range(sw % 2, n_replicas - 1, 2):
                    win_att[lvl] += 1
                    if sw >= burn_in:
                        post_swap_att[lvl] += 1
                    log_acc = (betas[lvl] - betas[lvl + 1]) * (e_lvl[lvl] - e_lvl[lvl + 1])
                    if np.log(rng.random()) < log_acc:
                        perm[lvl], perm[lvl + 1] = perm[lvl + 1], perm[lvl]
                        e_lvl[lvl], e_lvl[lvl + 1] = e_lvl[lvl + 1], e_lvl[lvl]
                        win_acc[lvl] += 1
                        if sw >= burn_in:
                            post_swap_acc[lvl] += 1

                # Adapt NRPT ladder only during first half of burn-in, then freeze!
                if sw < adapt_end and (sw + 1) % adapt_interval == 0:
                    betas = _adapt_nrpt_betas(betas, win_acc, win_att, beta_min)
                    win_att.fill(0)
                    win_acc.fill(0)

            if sw >= burn_in:
                cold = replicas[perm[0]]
                chain_draws.append(cold["W"].copy())
                chain_ene.append(float(np.sum(cold["E_track"])))

        final_betas = betas.copy()
        all_chain_draws.append(np.array(chain_draws, dtype=np.float64))
        all_chain_energies.append(np.array(chain_ene, dtype=np.float64))

    chains_arr = np.stack(all_chain_draws, axis=0)
    W_ensemble = chains_arr.reshape(-1, N, N)
    edge_prob = (W_ensemble != 0).mean(axis=0)
    nz_count = (W_ensemble != 0).sum(axis=0)
    W_mean = np.divide(W_ensemble.sum(axis=0), nz_count, out=np.zeros((N, N)), where=nz_count > 0)

    ene_arr = np.stack(all_chain_energies, axis=0)
    ene_diag = compute_split_rhat_and_ess(ene_arr)
    mask_off = ~np.eye(N, dtype=bool)
    w_diag = compute_split_rhat_and_ess(chains_arr[:, :, mask_off])
    swap_rates = [
        float(post_swap_acc[i] / post_swap_att[i]) if post_swap_att[i] > 0 else np.nan
        for i in range(len(post_swap_att))
    ] if n_replicas > 1 else []

    return {
        "W_ensemble": W_ensemble,
        "chains": chains_arr,
        "energies": ene_arr,
        "edge_prob": edge_prob,
        "W_mean": W_mean,
        "noise_scale": float(noise_scale),
        "betas": final_betas.tolist() if final_betas is not None else [1.0],
        "diagnostics": {
            "energy": ene_diag,
            "weights": w_diag,
            "swap_rates": swap_rates,
            "min_swap_rate": float(np.nanmin(swap_rates)) if swap_rates else np.nan,
            "mean_swap_rate": float(np.nanmean(swap_rates)) if swap_rates else np.nan,
            "median_swap_rate": float(np.nanmedian(swap_rates)) if swap_rates else np.nan,
            "total_resyncs": int(total_resyncs),
            "rank2_accepts": int(total_r2_acc),
        },
    }
