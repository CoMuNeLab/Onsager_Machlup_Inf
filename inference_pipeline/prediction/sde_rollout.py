"""
Numba-JIT sparse/dense multi-context CIR-SDE steady-state rollout and
single-cell synthesis backends.

Conventions
-----------
- W[i, j] encodes the directed edge j -> i.
- D_state follows gene_expr/gene_expr_ext.hh:
      dx_i = (-gamma * x_i + V * sigma(m_i)) dt + sqrt(2 * D_state * max(x_i, 0.01)) dW_i
  so D_base = 2 * D_state.
"""
import numpy as np
from numba import njit


@njit
def _sigmoid(x):
    if x > 40.0:
        return 1.0
    if x < -40.0:
        return 0.0
    return 1.0 / (1.0 + np.exp(-x))


@njit
def _simulate_cir_sde_batch(
    W,
    I_drive,
    x_init,
    ko_idx,
    ko_val,
    gamma,
    V,
    D_state,
    n_steps,
    dt,
    n_cells,
    seed,
):
    np.random.seed(seed)
    N = W.shape[0]
    out = np.empty((n_cells, N), dtype=np.float64)
    D_base = 2.0 * D_state
    sqrt_dt = np.sqrt(dt)
    x = np.empty(N, dtype=np.float64)
    x_next = np.empty(N, dtype=np.float64)

    for c in range(n_cells):
        for i in range(N):
            x[i] = x_init[c, i]
        if ko_idx >= 0:
            x[ko_idx] = ko_val

        for _ in range(n_steps):
            for i in range(N):
                if i == ko_idx:
                    x_next[i] = ko_val
                    continue
                m = I_drive[i]
                for j in range(N):
                    m += W[i, j] * x[j]
                drift = -gamma * x[i] + V * _sigmoid(m)
                x_safe = x[i] if x[i] > 0.01 else 0.01
                noise = np.sqrt(D_base * x_safe) * sqrt_dt * np.random.randn()
                val = x[i] + dt * drift + noise
                if val < 0.01:
                    val = 0.01
                elif val > V / gamma:
                    val = V / gamma
                x_next[i] = val
            for i in range(N):
                x[i] = x_next[i]

        for i in range(N):
            out[c, i] = x[i]

    return out


def simulate_cir_sde_steady_state(
    W,
    b,
    ko_idx=-1,
    eta=0.8,
    gamma=1.0,
    V=1.0,
    D_state=0.01,
    T=10.0,
    dt=0.02,
    n_cells=100,
    eps_b=0.05,
    seed=42,
    x_init=None,
):
    """
    Integrate the multi-context CIR-SDE to steady state with zero-shot basal drive
        I_i = logit(b_i) - sum_j W[i, j] * x_star_j
    where x_star_i = (V / gamma) * b_i.

    When ko_idx >= 0, node ko_idx is clamped to (1 - eta) * x_star[ko_idx].
    Uses D_base = 2 * D_state to match gene_expr/gene_expr_ext.hh exactly.
    """
    W_arr = np.ascontiguousarray(W, dtype=np.float64)
    b_arr = np.clip(np.asarray(b, dtype=np.float64), eps_b, 1.0 - eps_b)
    N = W_arr.shape[0]
    x_star = (V / gamma) * b_arr
    logit_b = np.log(b_arr / (1.0 - b_arr))
    I_drive = np.ascontiguousarray(logit_b - W_arr @ x_star, dtype=np.float64)

    if x_init is None:
        rng = np.random.default_rng(seed)
        x0 = np.clip(
            x_star[None, :] + rng.normal(
                0.0,
                np.sqrt(max(D_state, 1e-6) * np.maximum(x_star, 0.01) / gamma),
                size=(n_cells, N),
            ),
            0.01,
            V / gamma,
        )
    else:
        x0 = np.ascontiguousarray(x_init, dtype=np.float64)
        n_cells = x0.shape[0]

    ko_val = (1.0 - eta) * x_star[ko_idx] if ko_idx >= 0 else 0.0
    n_steps = max(1, int(np.round(T / dt)))
    return _simulate_cir_sde_batch(
        W_arr,
        I_drive,
        np.ascontiguousarray(x0, dtype=np.float64),
        int(ko_idx),
        float(ko_val),
        float(gamma),
        float(V),
        float(D_state),
        n_steps,
        float(dt),
        int(n_cells),
        int(seed),
    )


def _solve_fp_internal(W, b, ko_idx=None, eta=0.8, tol=1e-10, max_iter=80, eps_b=0.05):
    N = W.shape[0]
    b_c = np.clip(np.asarray(b, dtype=np.float64), eps_b, 1.0 - eps_b)
    logit_b = np.log(b_c / (1.0 - b_c))
    x = b_c.copy()
    if ko_idx is None:
        return x
    free = np.ones(N, dtype=bool)
    free[ko_idx] = False
    x[ko_idx] = (1.0 - eta) * b_c[ko_idx]
    fidx = np.flatnonzero(free)

    for _ in range(max_iter):
        m = np.clip(logit_b + W @ (x - b_c), -40.0, 40.0)
        sig = 1.0 / (1.0 + np.exp(-m))
        F = -x[fidx] + sig[fidx]
        err = float(np.max(np.abs(F)))
        if err < tol:
            break
        s = sig[fidx] * (1.0 - sig[fidx])
        J = s[:, None] * W[np.ix_(fidx, fidx)]
        J[np.arange(len(fidx)), np.arange(len(fidx))] -= 1.0
        try:
            step = np.linalg.solve(J, -F)
        except np.linalg.LinAlgError:
            step = np.linalg.lstsq(J, -F, rcond=1e-8)[0]
        alpha = 1.0
        x_try = x.copy()
        for _ in range(12):
            x_try[fidx] = np.clip(x[fidx] + alpha * step, 0.0, 1.0)
            mt = np.clip(logit_b + W @ (x_try - b_c), -40.0, 40.0)
            Ft = -x_try[fidx] + 1.0 / (1.0 + np.exp(-mt[fidx]))
            if float(np.max(np.abs(Ft))) < err:
                break
            alpha *= 0.5
        x = x_try
    return x


def predict_ensemble_shifts(
    W_ensemble,
    b_test,
    targets,
    eta_test,
    mode="nonlinear_fp",
    eps_b=0.05,
    gamma=1.0,
    V=1.0,
    D_state=0.01,
    T=8.0,
    dt=0.02,
    n_cells_per_draw=10,
    seed=42,
):
    """
    Predict ensemble perturbation shifts Delta X of shape (S, N, P) across S
    posterior matrices W_ensemble[s] for P targets in unseen context b_test.
    """
    W_ens = np.asarray(W_ensemble, dtype=np.float64)
    if W_ens.ndim == 2:
        W_ens = W_ens[None, :, :]
    S, N, _ = W_ens.shape
    targets = np.asarray(targets, dtype=int)
    P = len(targets)
    eta_arr = np.broadcast_to(np.asarray(eta_test, dtype=np.float64), (P,))
    b_c = np.clip(np.asarray(b_test, dtype=np.float64), eps_b, 1.0 - eps_b)
    s_vec = np.maximum(eps_b * (1.0 - eps_b), b_c * (1.0 - b_c))

    shifts = np.zeros((S, N, P), dtype=np.float64)
    for si in range(S):
        W = W_ens[si]
        if mode == "linear":
            A = s_vec[:, None] * W
            G = np.linalg.inv(np.eye(N) - A)
            for c, k in enumerate(targets):
                dx_k = -eta_arr[c] * b_c[k]
                denom = G[k, k]
                if abs(denom) > 1e-10:
                    shifts[si, :, c] = dx_k * (G[:, k] / denom)
        elif mode == "nonlinear_fp":
            for c, k in enumerate(targets):
                x_star = _solve_fp_internal(W, b_c, ko_idx=int(k), eta=float(eta_arr[c]), eps_b=eps_b)
                shifts[si, :, c] = x_star - b_c
        elif mode == "cir_sde":
            ctrl = simulate_cir_sde_steady_state(
                W, b_c, ko_idx=-1, gamma=gamma, V=V, D_state=D_state,
                T=T, dt=dt, n_cells=n_cells_per_draw, eps_b=eps_b,
                seed=seed + si * 1000,
            ).mean(axis=0)
            for c, k in enumerate(targets):
                pert = simulate_cir_sde_steady_state(
                    W, b_c, ko_idx=int(k), eta=float(eta_arr[c]), gamma=gamma, V=V,
                    D_state=D_state, T=T, dt=dt, n_cells=n_cells_per_draw,
                    eps_b=eps_b, seed=seed + si * 1000 + c + 1,
                ).mean(axis=0)
                shifts[si, :, c] = pert - ctrl
        else:
            raise ValueError(f"Unknown rollout mode: {mode}")
    return shifts


def synthesize_perturbed_cells(
    X_ctrl,
    delta_ensemble,
    mode="empirical_residual_transport",
    W_ensemble=None,
    b_test=None,
    ko_idx=None,
    eta=0.8,
    D_state=0.01,
    T=8.0,
    dt=0.02,
    seed=42,
):
    """
    Generate post-perturbation single-cell profiles for DE calibration.
    - empirical_residual_transport: shifts empirical control cells X_ctrl (R, N)
      by draws from delta_ensemble (S, N), preserving empirical noise and zeros.
    - cir_sde: integrates stochastic CIR-SDE trajectories across W_ensemble.
    """
    rng = np.random.default_rng(seed)
    X_c = np.asarray(X_ctrl, dtype=np.float64)
    R, N = X_c.shape
    if mode == "empirical_residual_transport":
        de = np.asarray(delta_ensemble, dtype=np.float64)
        if de.ndim == 1:
            return np.maximum(0.0, X_c + de[None, :])
        S = de.shape[0]
        idx = rng.integers(0, S, size=R)
        return np.maximum(0.0, X_c + de[idx])
    elif mode == "cir_sde":
        if W_ensemble is None or b_test is None or ko_idx is None:
            raise ValueError("cir_sde mode requires W_ensemble, b_test, and ko_idx")
        W_ens = np.asarray(W_ensemble, dtype=np.float64)
        if W_ens.ndim == 2:
            W_ens = W_ens[None, :, :]
        S = W_ens.shape[0]
        out = np.empty((R, N), dtype=np.float64)
        per_s = max(1, R // S)
        pos = 0
        for si in range(S):
            cnt = min(per_s, R - pos) if si < S - 1 else (R - pos)
            if cnt <= 0:
                break
            sim = simulate_cir_sde_steady_state(
                W_ens[si], b_test, ko_idx=int(ko_idx), eta=float(eta),
                D_state=D_state, T=T, dt=dt, n_cells=cnt, seed=seed + si,
            )
            out[pos:pos + cnt] = sim
            pos += cnt
        return out
    else:
        raise ValueError(f"Unknown cell synthesis mode: {mode}")
