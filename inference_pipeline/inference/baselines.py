"""
Static multi-context perturbation baselines & exact adjoint gradients
in reference-standardized additive-shift coordinates:

    A_tilde^(c) = S^(c) W,   G_tilde^(c) = (I - A_tilde^(c))^{-1}
    dx_hat_{ik}^(c) = dx_{kk}^(c) * G_tilde_{ik}^(c) / G_tilde_{kk}^(c)

Conventions: W[target, source] encodes edge source -> target, diag(W) = 0.
"""
import numpy as np
from scipy.special import expit
from inference_pipeline.data_generation.perturb_data import solve_nonlinear_fixed_point


def predict_zero(N, P):
    return np.zeros((N, P), dtype=np.float64)


def predict_context_mean_shift(Y_train_list):
    """Mean shift across training contexts (zero for unseen targets)."""
    return np.mean(np.stack(Y_train_list, axis=0), axis=0)


def predict_linear_additive(W, b, targets, dx_diag, eps_b=0.05):
    """
    Additive-shift linear response prediction for targets in context b.
    dx_diag: array of length len(targets) giving on-target shift dx_{kk} = -eta_k * b_k.
    """
    N = W.shape[0]
    b_c = np.clip(np.asarray(b, dtype=np.float64), eps_b, 1.0 - eps_b)
    s_min = eps_b * (1.0 - eps_b)
    s = np.maximum(s_min, b_c * (1.0 - b_c))
    targets = np.asarray(targets, dtype=int)
    dx_diag = np.asarray(dx_diag, dtype=np.float64)

    A = s[:, None] * W
    G = np.linalg.inv(np.eye(N) - A)
    Y_hat = np.zeros((N, len(targets)), dtype=np.float64)
    for col, k in enumerate(targets):
        Y_hat[:, col] = dx_diag[col] * (G[:, k] / G[k, k])
    return Y_hat


def linear_adjoint_loss_and_grad(W, S_list, Y_list, T_list, seen_targets, dx_diag_list):
    """
    Exact closed-loop additive-shift energy E_lik(W) and adjoint gradient dE_lik/dW:
        dE_lik/dW = sum_c S^(c) G_tilde^(c)^T Lambda_tilde^(c) G_tilde^(c)^T

    Parameters
    ----------
    W : (N, N) ndarray, zero diagonal
    S_list : list of C arrays, each (N,) susceptibility s^(c)
    Y_list : list of C arrays, each (N, P) observed additive shifts Y^{add,(c)}
    T_list : list of C arrays, each (N, P) precision weights with T[k, p] = 0
    seen_targets : (P,) int array
    dx_diag_list : list of C arrays, each (P,) on-target shifts dx_{kk}^(c)
    """
    N = W.shape[0]
    seen = np.asarray(seen_targets, dtype=int)
    P = len(seen)
    I_N = np.eye(N, dtype=np.float64)
    loss = 0.0
    grad = np.zeros((N, N), dtype=np.float64)

    for s, Y, T, dx_diag in zip(S_list, Y_list, T_list, dx_diag_list):
        A = s[:, None] * W
        M = I_N - A
        try:
            G = np.linalg.inv(M)
        except np.linalg.LinAlgError:
            return np.inf, np.zeros_like(W)
        if not np.all(np.isfinite(G)):
            return np.inf, np.zeros_like(W)

        Lam = np.zeros((N, N), dtype=np.float64)
        for p in range(P):
            k = seen[p]
            g_kk = G[k, k]
            if abs(g_kk) < 1e-10:
                return np.inf, np.zeros_like(W)
            scale_k = dx_diag[p] / g_kk
            y_hat = scale_k * G[:, k]
            resid = y_hat - Y[:, p]
            t_col = T[:, p]
            loss += 0.5 * float(np.sum(t_col * resid * resid))

            w_resid = t_col * resid
            Lam[:, k] = scale_k * w_resid
            Lam[k, k] = -(dx_diag[p] / (g_kk * g_kk)) * float(np.sum(w_resid * G[:, k]))

        # Note: for diagonal S, dE/dW[i, j] = s[i] * (G^T @ Lam @ G^T)[i, j]
        GT = G.T
        grad += s[:, None] * (GT @ Lam @ GT)

    np.fill_diagonal(grad, 0.0)
    return float(loss), grad


def _soft_threshold(X, tau):
    return np.sign(X) * np.maximum(np.abs(X) - tau, 0.0)


def fit_adjoint_linear_l1(
    S_list,
    Y_list,
    T_list,
    seen_targets,
    dx_diag_list,
    l1_reg=0.5,
    l2_reg=0.05,
    W_max=4.0,
    max_iter=250,
    step_init=0.5,
    W_init=None,
    tol=1e-6,
):
    """
    Continuous Adjoint-L1 (Elastic-Net) linear-response solver using FISTA with
    backtracking line search. Provides both a strong continuous baseline and a
    warm-start for discrete MDL/DC-SBM MCMC.
    """
    N = S_list[0].shape[0]
    W = np.zeros((N, N), dtype=np.float64) if W_init is None else W_init.copy()
    np.fill_diagonal(W, 0.0)
    Z = W.copy()
    t_fista = 1.0
    step = step_init

    def smooth_obj_and_grad(W_cur):
        loss, grad = linear_adjoint_loss_and_grad(W_cur, S_list, Y_list, T_list, seen_targets, dx_diag_list)
        if not np.isfinite(loss):
            return np.inf, np.zeros_like(W_cur)
        return loss + 0.5 * l2_reg * float(np.sum(W_cur * W_cur)), grad + l2_reg * W_cur

    def total_obj(W_cur):
        loss, _ = linear_adjoint_loss_and_grad(W_cur, S_list, Y_list, T_list, seen_targets, dx_diag_list)
        return loss + 0.5 * l2_reg * float(np.sum(W_cur * W_cur)) + l1_reg * float(np.sum(np.abs(W_cur)))

    best_W = W.copy()
    best_obj = total_obj(W)

    for _ in range(max_iter):
        f_z, g_z = smooth_obj_and_grad(Z)
        if not np.isfinite(f_z):
            Z = W.copy()
            t_fista = 1.0
            step *= 0.5
            if step < 1e-8:
                break
            continue

        accepted = False
        cur_step = step
        for _ in range(20):
            W_cand = _soft_threshold(Z - cur_step * g_z, cur_step * l1_reg)
            W_cand = np.clip(W_cand, -W_max, W_max)
            np.fill_diagonal(W_cand, 0.0)
            f_c, _ = smooth_obj_and_grad(W_cand)
            if np.isfinite(f_c):
                diff = W_cand - Z
                quad = f_z + float(np.sum(g_z * diff)) + (0.5 / cur_step) * float(np.sum(diff * diff))
                if f_c <= quad + 1e-10:
                    accepted = True
                    break
            cur_step *= 0.5

        if not accepted:
            break

        diff_norm = float(np.linalg.norm(W_cand - W))
        t_next = 0.5 * (1.0 + np.sqrt(1.0 + 4.0 * t_fista * t_fista))
        Z = W_cand + ((t_fista - 1.0) / t_next) * (W_cand - W)
        W = W_cand
        t_fista = t_next
        step = min(step_init, cur_step * 1.15)

        obj_cur = f_c + l1_reg * float(np.sum(np.abs(W)))
        if obj_cur < best_obj:
            best_obj = obj_cur
            best_W = W.copy()
        if diff_norm < tol * (1.0 + float(np.linalg.norm(W))):
            break

    return best_W, {"objective": float(best_obj)}


def nonlinear_ift_loss_and_grad(W, b_list, Y_list, T_list, seen_targets, eta_list, eps_b=0.05):
    """
    Exact nonlinear steady-state energy and Implicit Function Theorem (IFT)
    adjoint gradient restricted to the (N-1) x (N-1) free submatrix:
        (J_{-k,-k}^{(c,k)})^T v_{-k}^{(c,k)} = -dE / dx_{-k}^{*(c,k)},  v_k = 0
        dE / dW_{ij} = + sum_{c,k} s_i^{*(c,k)} v_i^{(c,k)} (x_j^{*(c,k)} - b_j^{(c)})
    """
    N = W.shape[0]
    seen = np.asarray(seen_targets, dtype=int)
    P = len(seen)
    loss = 0.0
    grad = np.zeros((N, N), dtype=np.float64)

    for b, Y, T, eta_vec in zip(b_list, Y_list, T_list, eta_list):
        b_c = np.clip(np.asarray(b, dtype=np.float64), eps_b, 1.0 - eps_b)
        for p in range(P):
            k = int(seen[p])
            x_star, ok = solve_nonlinear_fixed_point(
                W, b_c, ko_idx=k, eta=float(eta_vec[p]), eps_b=eps_b, return_status=True
            )
            if not ok or not np.all(np.isfinite(x_star)):
                return np.inf, np.zeros_like(W)
            dx_pred = x_star - b_c
            resid = dx_pred - Y[:, p]
            t_col = T[:, p]
            loss += 0.5 * float(np.sum(t_col * resid * resid))

            free = np.ones(N, dtype=bool)
            free[k] = False
            fidx = np.flatnonzero(free)
            s_star = x_star * (1.0 - x_star)
            J_free = s_star[fidx, None] * W[np.ix_(fidx, fidx)]
            J_free[np.arange(len(fidx)), np.arange(len(fidx))] -= 1.0

            rhs = -(t_col[fidx] * resid[fidx])
            try:
                v_free = np.linalg.solve(J_free.T, rhs)
            except np.linalg.LinAlgError:
                return np.inf, np.zeros_like(W)
            v = np.zeros(N, dtype=np.float64)
            v[fidx] = v_free
            grad += np.outer(s_star * v, dx_pred)

    np.fill_diagonal(grad, 0.0)
    return float(loss), grad


def fit_nonlinear_ift_map(
    b_list,
    Y_list,
    T_list,
    seen_targets,
    eta_list,
    W_init=None,
    l1_reg=0.5,
    l2_reg=0.05,
    W_max=4.0,
    max_iter=120,
    eps_b=0.05,
    step_init=0.5,
    tol=1e-6,
):
    """Proximal gradient (FISTA) MAP solver using exact IFT nonlinear adjoints."""
    N = b_list[0].shape[0]
    W = np.zeros((N, N), dtype=np.float64) if W_init is None else W_init.copy()
    np.fill_diagonal(W, 0.0)
    Z = W.copy()
    t_fista = 1.0
    step = step_init

    def smooth(W_cur):
        l, g = nonlinear_ift_loss_and_grad(W_cur, b_list, Y_list, T_list, seen_targets, eta_list, eps_b=eps_b)
        if not np.isfinite(l):
            return np.inf, np.zeros_like(W_cur)
        return l + 0.5 * l2_reg * float(np.sum(W_cur * W_cur)), g + l2_reg * W_cur

    f_best, _ = smooth(W)
    best_obj = f_best + l1_reg * float(np.sum(np.abs(W)))
    best_W = W.copy()

    for _ in range(max_iter):
        f_z, g_z = smooth(Z)
        if not np.isfinite(f_z):
            Z = W.copy()
            t_fista = 1.0
            step *= 0.5
            if step < 1e-8:
                break
            continue
        cur_step = step
        accepted = False
        for _ in range(16):
            Wc = _soft_threshold(Z - cur_step * g_z, cur_step * l1_reg)
            Wc = np.clip(Wc, -W_max, W_max)
            np.fill_diagonal(Wc, 0.0)
            f_c, _ = smooth(Wc)
            if np.isfinite(f_c):
                d = Wc - Z
                if f_c <= f_z + float(np.sum(g_z * d)) + (0.5 / cur_step) * float(np.sum(d * d)) + 1e-10:
                    accepted = True
                    break
            cur_step *= 0.5
        if not accepted:
            break
        diff_norm = float(np.linalg.norm(Wc - W))
        t_next = 0.5 * (1.0 + np.sqrt(1.0 + 4.0 * t_fista * t_fista))
        Z = Wc + ((t_fista - 1.0) / t_next) * (Wc - W)
        W = Wc
        t_fista = t_next
        step = min(step_init, cur_step * 1.15)
        obj = f_c + l1_reg * float(np.sum(np.abs(W)))
        if obj < best_obj:
            best_obj = obj
            best_W = W.copy()
        if diff_norm < tol * (1.0 + float(np.linalg.norm(W))):
            break

    return best_W, {"objective": float(best_obj)}
