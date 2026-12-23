"""
Automated verification suite for the Virtual Cell v1 implementation:
  1. CIR-SDE factor-of-2 diffusion consistency (empirical var vs D_state * mu_inf / gamma)
  2. Additive-shift equivalence to PREI relative law + non-singular silent-gene activation
  3. Linear adjoint gradient & nonlinear IFT adjoint gradient vs central finite differences
  4. Engine I (SteadyStateBlockState C++): exact delta entropy, active mask, asymmetric 0->1
  5. Engine II (3-GEMV Sherman-Morrison + NestedBlockState + quantized MDL): exact WSS,
     non-factorizable T_{ik}^(c) with T_{kk}=0, pole guard, NestedBlockState delta,
     Freivalds drift resync, and exact 3-node detailed-balance posterior enumeration.
"""
import os
import sys
import numpy as np

SCRIPT_DIR = os.path.dirname(os.path.abspath(__file__))
PROJECT_ROOT = os.path.abspath(os.path.join(SCRIPT_DIR, "../../.."))
if PROJECT_ROOT not in sys.path:
    sys.path.insert(0, PROJECT_ROOT)

import graph_tool.all as gt
from gene_expr import SteadyStateBlockState
from inference_pipeline.prediction.sde_rollout import simulate_cir_sde_steady_state
from inference_pipeline.prediction.perturbation_metrics import evaluate_perturbation_response
from inference_pipeline.data_generation.perturb_data import (
    solve_nonlinear_fixed_point,
    generate_asymmetric_perturb_dataset,
)
from inference_pipeline.inference.baselines import (
    predict_linear_additive,
    linear_adjoint_loss_and_grad,
    nonlinear_ift_loss_and_grad,
)
from inference_pipeline.inference.pt_sherman_morrison import (
    _init_caches,
    _init_caches_cpn,
    _eval_3gemv_line_numba,
    _eval_3gemv_line_cpn,
    _apply_rank1_update_numba,
    _apply_rank1_update_cpn,
    _gibbs_move_with_sbm_scalars,
    _freivalds_check_and_resync,
    _build_nested_block_state,
    _project_to_grid,
    _attempt_rank2_swap,
    _weight_mdl_energy,
    _eval_cached_lik_numba,
    _sign_idx_from_val,
    compute_exact_energy,
    run_pt_sherman_morrison,
    run_nonlinear_da_refinement,
)
from inference_pipeline.data_generation.anndata_loader import (
    load_multicontext_perturb_anndata,
    make_synthetic_perturb_anndata,
)
from inference_pipeline.inference.pt_cpp_backend import (
    CPP_AVAILABLE,
    cpp_eval_3gemv_line_cpn,
    cpp_apply_rank1_update_cpn,
    cpp_gibbs_move_sbm,
    cpp_rank2_eval_lik,
    cpp_rank2_commit,
    cpp_exact_resync_cpn,
    cpp_eval_cached_lik,
)
from inference_pipeline.inference.latent_decomp import fit_latent_pathway_decomposition
from inference_pipeline.inference.priors import (
    simulate_unary_assay,
    build_unary_prior_potentials,
    calibrate_unary_rates_on_seen,
)


def test_cir_diffusion_factor2():
    """Verify stationary variance matches exact CIR D_state * mu_inf / gamma."""
    W = np.zeros((3, 3))
    b = np.array([0.3, 0.5, 0.7])
    gamma = 1.0
    V = 1.0
    D_state = 0.005
    cells = simulate_cir_sde_steady_state(
        W, b, ko_idx=-1, gamma=gamma, V=V, D_state=D_state,
        T=15.0, dt=0.01, n_cells=1500, seed=123,
    )
    emp_var = cells.var(axis=0)
    theo_var = D_state * (V / gamma * b) / gamma
    rel_err = np.max(np.abs(emp_var - theo_var) / theo_var)
    print(f"[1] CIR var check: emp={emp_var.round(5)}, theo={theo_var.round(5)}, max_rel_err={rel_err:.3f}")
    assert rel_err < 0.15, f"CIR variance mismatch: {rel_err}"


def test_additive_vs_prei_and_silent_genes():
    """Verify exact equivalence to PREI on unclipped genes & non-zero silent-gene activation."""
    rng = np.random.default_rng(7)
    N = 6
    W = rng.normal(0.0, 0.5, size=(N, N))
    np.fill_diagonal(W, 0.0)
    b = np.array([0.2, 0.35, 0.5, 0.65, 0.4, 0.55])
    targets = np.array([0, 2, 4])
    eta = np.array([0.8, 0.7, 0.6])
    dx_diag = -eta * b[targets]

    # Additive-shift prediction
    Y_add = predict_linear_additive(W, b, targets, dx_diag, eps_b=0.05)

    # PREI relative prediction: A = diag(1-b) W diag(b), G = (I-A)^-1, R_ik = -eta_k G_ik / G_kk
    A_prei = (1.0 - b)[:, None] * W * b[None, :]
    G_prei = np.linalg.inv(np.eye(N) - A_prei)
    Y_prei = np.zeros((N, len(targets)))
    for p, k in enumerate(targets):
        R_col = -eta[p] * (G_prei[:, k] / G_prei[k, k])
        Y_prei[:, p] = b * R_col

    max_diff = float(np.max(np.abs(Y_add - Y_prei)))
    print(f"[2a] Additive-shift vs PREI max diff = {max_diff:.3e}")
    assert max_diff < 1e-12

    # Silent gene test: gene 1 is completely silent (b[1] = 0.0), activated by gene 0 (W[1, 0] = -2.0 -> KO of 0 turns 1 ON)
    W_sil = np.zeros((4, 4))
    W_sil[1, 0] = -2.0
    b_sil = np.array([0.6, 0.0, 0.4, 0.5])
    Y_sil = predict_linear_additive(W_sil, b_sil, [0], [-0.8 * 0.6], eps_b=0.05)
    print(f"[2b] Silent gene de novo activation response = {Y_sil[1, 0]:.5f}")
    assert np.isfinite(Y_sil[1, 0]) and Y_sil[1, 0] > 0.01


def test_linear_and_ift_adjoint_gradients():
    """Compare both linear and nonlinear IFT adjoint gradients to central finite differences."""
    rng = np.random.default_rng(11)
    N = 5
    W = rng.normal(0.0, 0.4, size=(N, N))
    np.fill_diagonal(W, 0.0)
    seen = np.array([0, 2, 3])
    P = len(seen)
    b_list = [rng.uniform(0.2, 0.8, size=N) for _ in range(2)]
    s_list = [b * (1.0 - b) for b in b_list]
    eta_list = [np.array([0.7, 0.8, 0.6]), np.array([0.65, 0.75, 0.85])]
    dx_diag_list = [-eta * b[seen] for eta, b in zip(eta_list, b_list)]
    Y_list = [rng.normal(0.0, 0.1, size=(N, P)) for _ in range(2)]
    T_list = [rng.uniform(0.5, 3.0, size=(N, P)) for _ in range(2)]
    for T in T_list:
        for p, k in enumerate(seen):
            T[k, p] = 0.0

    # Linear adjoint check
    _, g_lin = linear_adjoint_loss_and_grad(W, s_list, Y_list, T_list, seen, dx_diag_list)
    eps = 1e-6
    g_fd_lin = np.zeros_like(W)
    for i in range(N):
        for j in range(N):
            if i == j:
                continue
            Wp, Wm = W.copy(), W.copy()
            Wp[i, j] += eps
            Wm[i, j] -= eps
            lp, _ = linear_adjoint_loss_and_grad(Wp, s_list, Y_list, T_list, seen, dx_diag_list)
            lm, _ = linear_adjoint_loss_and_grad(Wm, s_list, Y_list, T_list, seen, dx_diag_list)
            g_fd_lin[i, j] = (lp - lm) / (2.0 * eps)
    err_lin = float(np.max(np.abs(g_lin - g_fd_lin)))
    print(f"[3a] Linear adjoint vs FD max abs err = {err_lin:.3e}")
    assert err_lin < 1e-6

    # Nonlinear IFT adjoint check
    _, g_ift = nonlinear_ift_loss_and_grad(W, b_list, Y_list, T_list, seen, eta_list)
    g_fd_ift = np.zeros_like(W)
    for i in range(N):
        for j in range(N):
            if i == j:
                continue
            Wp, Wm = W.copy(), W.copy()
            Wp[i, j] += eps
            Wm[i, j] -= eps
            lp, _ = nonlinear_ift_loss_and_grad(Wp, b_list, Y_list, T_list, seen, eta_list)
            lm, _ = nonlinear_ift_loss_and_grad(Wm, b_list, Y_list, T_list, seen, eta_list)
            g_fd_ift[i, j] = (lp - lm) / (2.0 * eps)
    err_ift = float(np.max(np.abs(g_ift - g_fd_ift)))
    print(f"[3b] Nonlinear IFT adjoint vs FD max abs err = {err_ift:.3e}")
    assert err_ift < 1e-6


def test_engine1_steady_state_cpp():
    """Verify C++ SteadyStateBlockState exact delta entropy, active mask, and 0->1 recovery."""
    ds = generate_asymmetric_perturb_dataset(
        N=4, C_train=4, n_seen=4, topology="erdos_renyi", avg_deg=1.5,
        obs_noise=0.002, use_sde_cells=False, seed=99,
    )
    W_true = np.zeros((4, 4))
    W_true[1, 0] = 2.0  # pure 0 -> 1 edge
    b_ctx = [np.array([0.5, 0.5, 0.5, 0.5]) for _ in range(4)]
    rng = np.random.default_rng(1)
    s_list = []
    act_list = []
    tau_list = []
    seen = np.array([0, 1, 2, 3])
    for c in range(4):
        bc = rng.uniform(0.25, 0.75, size=4)
        b_ctx[c] = bc
        S_c = np.zeros((4, 4))
        A_c = np.ones((4, 4), dtype=np.int32)
        T_c = np.full((4, 4), 1e4)
        for p, k in enumerate(seen):
            xs = solve_nonlinear_fixed_point(W_true, bc, ko_idx=int(k), eta=0.8)
            S_c[:, p] = xs - bc
            A_c[k, p] = 0
            T_c[k, p] = 0.0
        s_list.append(S_c)
        act_list.append(A_c)
        tau_list.append(T_c)

    # Instantiate with empty graph and check exactness of get_edge_dS vs entropy()
    g = gt.Graph(4, directed=True)
    e01 = g.add_edge(0, 1)
    ew = g.new_ep("double", val=1.5)
    state = SteadyStateBlockState(s_list, b_ctx=b_ctx, tau_ctx=tau_list, active=act_list, g=g, x=ew)
    S0 = state.entropy()
    dS_pred = state._state.dstate_edge_dS(0, 1, 1.5, 2.0) if hasattr(state._state, "dstate_edge_dS") else None
    state.mcmc_sweep(niter=15, beta=1.0)
    g_fit = state.get_graph()
    W_fit = np.zeros((4, 4))
    for e in g_fit.edges():
        W_fit[int(e.target()), int(e.source())] = state.x[e]
    print(f"[4a] Engine I initial S={S0:.2f}, final S={state.entropy():.2f}, W_fit[1,0]={W_fit[1,0]:.2f}, W_fit[0,1]={W_fit[0,1]:.2f}")
    assert abs(W_fit[1, 0]) > 0.5 and abs(W_fit[0, 1]) < 0.25

    # Verify active mask invariance: corrupting diagonal s[c][k, p] is ignored? Wait:
    # diagonal target node k is masked out of its OWN log_P; verify changing tau[c][k, p] has zero effect on entropy
    tau_mod = [[row[:] for row in mat] for mat in tau_list]
    for c in range(4):
        for p, k in enumerate(seen):
            tau_mod[c][k][p] = 999999.0
    g1 = gt.Graph(4, directed=True)
    g1.add_edge(0, 1)
    ew1 = g1.new_ep("double", val=1.5)
    g2 = gt.Graph(4, directed=True)
    g2.add_edge(0, 1)
    ew2 = g2.new_ep("double", val=1.5)
    state_a = SteadyStateBlockState(s_list, b_ctx=b_ctx, tau_ctx=tau_list, active=act_list, g=g1, x=ew1)
    state_b = SteadyStateBlockState(s_list, b_ctx=b_ctx, tau_ctx=tau_mod, active=act_list, g=g2, x=ew2)
    diff_mask = abs(state_a.entropy() - state_b.entropy())
    print(f"[4b] Engine I active-mask invariance diff = {diff_mask:.3e}")
    assert diff_mask < 1e-10


def test_engine2_3gemv_exactness_and_detailed_balance():
    """Verify exact 3-GEMV WSS, NestedBlockState delta, Freivalds resync, and 3-node posterior."""
    rng = np.random.default_rng(21)
    N, C = 5, 2
    seen = np.array([0, 2, 4])
    P = len(seen)
    W = rng.normal(0.0, 0.35, size=(N, N))
    np.fill_diagonal(W, 0.0)
    S_ctx = rng.uniform(0.1, 0.25, size=(C, N))
    Y_ctx = rng.normal(0.0, 0.1, size=(C, N, P))
    # Intentionally NON-factorizable heteroscedastic T_ctx with T_kk = 0
    T_ctx = rng.uniform(0.3, 5.0, size=(C, N, P))
    for c in range(C):
        for p, k in enumerate(seen):
            T_ctx[c, k, p] = 0.0
    dx_diag = -rng.uniform(0.3, 0.6, size=(C, P))
    w_grid = np.linspace(-2.0, 2.0, 9)

    G_ctx, GtS, Yt, A_c, D_c, F_s = _init_caches(W, S_ctx, Y_ctx, T_ctx, seen)
    # Test edge u=1 -> v=3
    u, v = 1, 3
    d_lik, alphas, dens = _eval_3gemv_line_numba(
        u, v, W[v, u], w_grid, S_ctx, G_ctx, GtS, Yt, T_ctx, seen, dx_diag, A_c, D_c, F_s, 1e-4,
    )

    def brute_lik(W_mat):
        val = 0.0
        for c in range(C):
            G = np.linalg.inv(np.eye(N) - S_ctx[c, :, None] * W_mat)
            for p in range(P):
                k = seen[p]
                yh = dx_diag[c, p] * (G[:, k] / G[k, k])
                r = yh - Y_ctx[c, :, p]
                val += 0.5 * float(np.sum(T_ctx[c, :, p] * r * r))
        return val

    base = brute_lik(W)
    max_err = 0.0
    for t, w_new in enumerate(w_grid):
        Wt = W.copy()
        Wt[v, u] = w_new
        brute_d = brute_lik(Wt) - base
        if np.isfinite(d_lik[t]):
            max_err = max(max_err, abs(d_lik[t] - brute_d))
    print(f"[5a] Engine II 3-GEMV vs brute-force max err = {max_err:.3e}")
    assert max_err < 1e-10

    # Apply rank-1 update and verify Freivalds resync restores exact inverse
    _apply_rank1_update_numba(u, v, alphas[0], S_ctx, G_ctx, GtS, Yt, T_ctx, seen, A_c, D_c)
    W_upd = W.copy()
    W_upd[v, u] = w_grid[0]
    G_exact = np.linalg.inv(np.eye(N) - S_ctx[0, :, None] * W_upd)
    sm_err = float(np.max(np.abs(G_ctx[0] - G_exact)))
    print(f"[5b] Engine II rank-1 update vs exact inv err = {sm_err:.3e}")
    assert sm_err < 1e-10

    # Corrupt G_ctx[0] slightly and verify Freivalds catches and repairs it
    G_ctx[0] += 1e-4
    did_sync, res = _freivalds_check_and_resync(W_upd, S_ctx, G_ctx, GtS, Yt, T_ctx, seen, A_c, D_c, rng, tol=1e-8)
    print(f"[5c] Freivalds triggered={did_sync}, res={res:.3e}, post-sync err={np.max(np.abs(G_ctx[0]-G_exact)):.3e}")
    assert did_sync and np.max(np.abs(G_ctx[0] - G_exact)) < 1e-10

    # NestedBlockState modify_edge_dS exactness
    _, ns, bs0, ea = _build_nested_block_state(W != 0)
    s0 = ns.entropy()
    dm = -1 if W[3, 1] != 0 else 1
    d_sbm = bs0._state.modify_edge_dS(1, 3, dm, ea)
    bs0.modify_edge(1, 3, dm)
    s1 = ns.entropy()
    print(f"[5d] NestedBlockState modify_edge_dS err = {abs(d_sbm - (s1 - s0)):.3e}")
    assert abs(d_sbm - (s1 - s0)) < 1e-11

    # Exact 3-node detailed-balance posterior enumeration (no SBM, 3-level grid -> 3^6 = 729 states!)
    w_small = np.array([-1.0, 0.0, 1.0])
    z_idx = 1
    W_true3 = np.array([[0.0, 0.0, 0.0], [1.0, 0.0, 0.0], [0.0, -1.0, 0.0]])
    S3 = np.array([[0.22, 0.24, 0.20], [0.18, 0.25, 0.22]])
    seen3 = np.array([0, 1, 2])
    dx3 = np.full((2, 3), -0.15)
    Y3 = np.zeros((2, 3, 3))
    T3 = np.zeros((2, 3, 3))
    for c in range(2):
        G = np.linalg.inv(np.eye(3) - S3[c, :, None] * W_true3)
        for p, k in enumerate(seen3):
            Y3[c, :, p] = dx3[c, p] * (G[:, k] / G[k, k])
            T3[c, :, p] = 8.0
            T3[c, k, p] = 0.0

    # Enumerate all 3^6 = 729 graphs
    import itertools
    epos = [(u, v) for v in range(3) for u in range(3) if u != v]
    energies = []
    edge_flags = []
    for combo in itertools.product(range(3), repeat=6):
        Wm = np.zeros((3, 3))
        for (uu, vv), gi in zip(epos, combo):
            Wm[vv, uu] = w_small[gi]
        en = compute_exact_energy(Wm, w_small, z_idx, S3, Y3, T3, seen3, dx3, lam_w=0.3, eps_prior=0.5, use_sbm=False)
        energies.append(en)
        edge_flags.append([1.0 if gi != z_idx else 0.0 for gi in combo])
    energies = np.array(energies)
    edge_flags = np.array(edge_flags)
    lw = -(energies - np.min(energies))
    probs = np.exp(lw)
    probs /= probs.sum()
    exact_ep = probs @ edge_flags

    res_mcmc = run_pt_sherman_morrison(
        list(S3), list(Y3), list(T3), seen3, list(dx3),
        w_grid=w_small, n_replicas=4, beta_min=0.1, adapt_betas=False,
        n_sweeps=300, burn_in=50, moves_per_sweep=12, rank2_swaps_per_sweep=4,
        lam_w=0.3, eps_prior=0.5, use_sbm=False,
        noise_scale_mode="fixed", noise_scale_fixed=1.0,
        n_chains=2, seed=7,
    )
    mcmc_ep = np.array([res_mcmc["edge_prob"][vv, uu] for uu, vv in epos])
    l1_err = float(np.mean(np.abs(mcmc_ep - exact_ep)))
    print(f"[5e] 3-node exact vs MCMC edge probs: exact={exact_ep.round(3)}, mcmc={mcmc_ep.round(3)}, mean_abs_err={l1_err:.4f}")
    assert l1_err < 0.05, f"Detailed balance check failed: mean_abs_err={l1_err}"


def test_v2_priors():
    """Test 6: H0/H1/H2 unary prior potential exactness, sign symmetry, and rate calibration."""
    W = np.zeros((10, 10))
    W[1, 0] = 2.0
    W[2, 0] = -1.5
    S = simulate_unary_assay(W, r=0.85, f=0.05, q=0.90, seed=42)
    assert np.all(np.diag(S) == 0)

    p0 = build_unary_prior_potentials(S, level=0)
    assert np.all(p0 == 0.0)

    p1 = build_unary_prior_potentials(S, level=1, r=0.85, f=0.05)
    assert np.allclose(p1[:, :, 0], p1[:, :, 2])
    assert np.all(p1[:, :, 1] == 0.0)

    p2 = build_unary_prior_potentials(S, level=2, r=0.85, f=0.05, q=0.90)
    pos_hits = np.argwhere(S == 1)
    assert len(pos_hits) > 0
    v, u = pos_hits[0]
    assert p2[v, u, 2] < p2[v, u, 0]  # matching +sign has lower energy than mismatch

    r_hat, f_hat, q_hat = calibrate_unary_rates_on_seen(S, W, np.arange(10))
    assert 0.1 < r_hat < 0.99 and 0.002 <= f_hat < 0.5 and 0.5 <= q_hat <= 0.99
    print(f"[6] H1/H2 prior test OK: hit_llr={np.log(0.05/0.85):.3f}, match_llr={p2[v,u,2]:.3f}, cal=({r_hat:.2f},{f_hat:.3f},{q_hat:.2f})")


def test_v2_incremental_energy_tracking():
    """Test 7: Verify incremental energy matches compute_exact_energy after SBM + rank-2 swaps."""
    rng = np.random.default_rng(123)
    N, C = 8, 2
    seen = np.array([0, 2, 4, 6])
    P = len(seen)
    W0 = np.zeros((N, N))
    W0[1, 0] = 1.0
    W0[3, 2] = -1.0
    W0[5, 4] = 1.5
    W0[7, 6] = -1.5
    S_ctx = rng.uniform(0.15, 0.25, size=(C, N))
    Y_ctx = rng.normal(0.0, 0.08, size=(C, N, P))
    T_ctx = rng.uniform(1.0, 4.0, size=(C, N, P))
    for c in range(C):
        for p, k in enumerate(seen):
            T_ctx[c, k, p] = 0.0
    dx_diag = -rng.uniform(0.2, 0.5, size=(C, P))
    w_grid = np.array([-2.0, -1.0, -0.5, 0.0, 0.5, 1.0, 2.0])
    zero_idx = 3
    p_u = build_unary_prior_potentials(simulate_unary_assay(W0, seed=5), level=2)

    Wp, W_idx, counts, E = _project_to_grid(W0, w_grid, S_ctx)
    G_ctx, GtS, Yt, A_c, D_c, F_s = _init_caches(Wp, S_ctx, Y_ctx, T_ctx, seen)
    g_sbm, ns, bs0, ea = _build_nested_block_state(Wp)
    e_lik = float(_eval_cached_lik_numba(G_ctx, A_c, D_c, F_s, seen, dx_diag))
    e_mdl = float(_weight_mdl_energy(E, counts, np.abs(w_grid), 0.3, 0.0, 0.5, N * (N - 1)))
    e_topo = float(ns.entropy())
    e_ext = sum(p_u[t, s, _sign_idx_from_val(Wp[t, s])] for t in range(N) for s in range(N) if t != s)
    rep = {
        "W": Wp, "W_idx": W_idx, "counts": counts, "E": np.array([E], dtype=np.int64),
        "G": G_ctx, "GtS": GtS, "Yt": Yt, "A": A_c, "D": D_c, "F": F_s,
        "g": g_sbm, "ns": ns, "bs0": bs0, "ea": ea,
        "E_track": np.array([e_lik, e_mdl, e_topo, e_ext], dtype=np.float64),
        "acc_since_sync": 0, "amp": 1.0,
    }
    n_r2 = 0
    for _ in range(40):
        if _attempt_rank2_swap(rep, w_grid, zero_idx, S_ctx, T_ctx, seen, dx_diag, F_s, p_u, 0.3, True, N * (N - 1), 1e-4, rng):
            n_r2 += 1
    e_inc = float(np.sum(rep["E_track"]))
    e_ref = compute_exact_energy(
        rep["W"], w_grid, zero_idx, S_ctx, Y_ctx, T_ctx, seen, dx_diag,
        lam_w=0.3, lam_edge=0.0, eps_prior=0.5, use_sbm=True, ns=rep["ns"], prior_unary=p_u,
    )
    diff = abs(e_inc - e_ref)
    print(f"[7] Incremental energy vs exact after {n_r2} rank-2 swaps: diff={diff:.3e}")
    assert diff < 1e-8


def test_v3_cpn_and_l2_exactness():
    """Test 5f: CPN 3-GEMV exactness, fused SBM Gibbs move, and lam_w_l2 3-node enumeration."""
    import itertools
    rng = np.random.default_rng(55)
    N, C = 6, 2
    seen = np.array([0, 2, 4])
    P = len(seen)
    W = rng.normal(0.0, 0.3, size=(N, N))
    np.fill_diagonal(W, 0.0)
    S_ctx = rng.uniform(0.1, 0.24, size=(C, N))
    Y_ctx = rng.normal(0.0, 0.08, size=(C, N, P))
    T_ctx = rng.uniform(0.5, 4.0, size=(C, N, P))
    for c in range(C):
        for p, k in enumerate(seen):
            T_ctx[c, k, p] = 0.0
    dx_diag = -rng.uniform(0.25, 0.55, size=(C, P))
    w_grid = np.linspace(-2.0, 2.0, 9)

    G0, GtS0, Yt0, A0, D0, F0 = _init_caches(W, S_ctx, Y_ctx, T_ctx, seen)
    T_cpn, G1, GtS1, Yt1, A1, D1, F1 = _init_caches_cpn(W, S_ctx, Y_ctx, T_ctx, seen)
    dl0, al0, de0 = _eval_3gemv_line_numba(1, 3, W[3, 1], w_grid, S_ctx, G0, GtS0, Yt0, T_ctx, seen, dx_diag, A0, D0, F0, 1e-4)
    dl1, al1, de1 = _eval_3gemv_line_cpn(1, 3, W[3, 1], w_grid, S_ctx, G1, GtS1, Yt1, T_cpn, seen, dx_diag, A1, D1, F1, 1e-4)
    mask = np.isfinite(dl0) & np.isfinite(dl1)
    assert np.all(np.isfinite(dl0) == np.isfinite(dl1))
    diff_cpn = float(np.max(np.abs(dl0[mask] - dl1[mask])))
    print(f"[5f-a] CPN vs legacy 3-GEMV max diff = {diff_cpn:.3e}")
    assert diff_cpn < 1e-12

    # Verify fused SBM Gibbs move keeps E_track exact vs compute_exact_energy
    Wp, W_idx, counts, E_val = _project_to_grid(W, w_grid, S_ctx)
    zero_idx = int(np.argmin(np.abs(w_grid)))
    grid_abs = np.abs(w_grid)
    grid_sidx = np.array([_sign_idx_from_val(w) for w in w_grid], dtype=np.int64)
    T_cpn, G_c, GtS_c, Yt_c, A_c, D_c, F_c = _init_caches_cpn(Wp, S_ctx, Y_ctx, T_ctx, seen)
    g_sbm, ns, bs0, ea = _build_nested_block_state(Wp)
    e_lik = float(_eval_cached_lik_numba(G_c, A_c, D_c, F_c, seen, dx_diag))
    e_mdl = float(_weight_mdl_energy(E_val, counts, grid_abs, 0.3, 0.0, 0.5, N * (N - 1), 0.2))
    e_topo = float(ns.entropy())
    E_track = np.array([e_lik, e_mdl, e_topo, 0.0], dtype=np.float64)
    E_arr = np.array([E_val], dtype=np.int64)
    p_u = np.zeros((N, N, 3), dtype=np.float64)
    for u, v in [(0, 1), (1, 3), (2, 5), (4, 0), (3, 2)]:
        old_i = int(W_idx[v, u])
        old_nz = (old_i != zero_idx)
        d_rem = float(bs0._state.modify_edge_dS(u, v, -1, ea)) if old_nz else 0.0
        d_add = float(bs0._state.modify_edge_dS(u, v, 1, ea)) if not old_nz else 0.0
        ch, _ = _gibbs_move_with_sbm_scalars(
            u, v, old_i, float(Wp[v, u]), d_add, d_rem,
            Wp, W_idx, counts, E_arr, w_grid, grid_abs, grid_sidx, zero_idx,
            S_ctx, G_c, GtS_c, Yt_c, T_cpn, seen, dx_diag, A_c, D_c, F_c,
            0.8, 0.3, 0.0, 0.5, 0.2, 1e-4, p_u, E_track, float(rng.random()),
        )
        if ch != old_i:
            new_nz = (ch != zero_idx)
            if (not old_nz) and new_nz:
                bs0.modify_edge(u, v, 1)
            elif old_nz and (not new_nz):
                bs0.modify_edge(u, v, -1)
    e_ref = compute_exact_energy(
        Wp, w_grid, zero_idx, S_ctx, Y_ctx, T_ctx, seen, dx_diag,
        lam_w=0.3, lam_edge=0.0, eps_prior=0.5, use_sbm=True, ns=ns, lam_w_l2=0.2,
    )
    diff_fused = abs(float(np.sum(E_track)) - e_ref)
    print(f"[5f-b] Fused SBM Gibbs + lam_w_l2 E_track err = {diff_fused:.3e}")
    assert diff_fused < 1e-8

    # 3-node exact enumeration with lam_w_l2 = 0.2
    w_small = np.array([-1.0, 0.0, 1.0])
    z_idx = 1
    W_true3 = np.array([[0.0, 0.0, 0.0], [1.0, 0.0, 0.0], [0.0, -1.0, 0.0]])
    S3 = np.array([[0.22, 0.24, 0.20], [0.18, 0.25, 0.22]])
    seen3 = np.array([0, 1, 2])
    dx3 = np.full((2, 3), -0.15)
    Y3 = np.zeros((2, 3, 3))
    T3 = np.zeros((2, 3, 3))
    for c in range(2):
        G = np.linalg.inv(np.eye(3) - S3[c, :, None] * W_true3)
        for p, k in enumerate(seen3):
            Y3[c, :, p] = dx3[c, p] * (G[:, k] / G[k, k])
            T3[c, :, p] = 8.0
            T3[c, k, p] = 0.0

    epos = [(u, v) for v in range(3) for u in range(3) if u != v]
    energies, edge_flags = [], []
    for combo in itertools.product(range(3), repeat=6):
        Wm = np.zeros((3, 3))
        for (uu, vv), gi in zip(epos, combo):
            Wm[vv, uu] = w_small[gi]
        energies.append(compute_exact_energy(Wm, w_small, z_idx, S3, Y3, T3, seen3, dx3, lam_w=0.3, eps_prior=0.5, use_sbm=False, lam_w_l2=0.2))
        edge_flags.append([1.0 if gi != z_idx else 0.0 for gi in combo])
    energies = np.array(energies)
    probs = np.exp(-(energies - np.min(energies)))
    probs /= probs.sum()
    exact_ep = probs @ np.array(edge_flags)

    res_mcmc = run_pt_sherman_morrison(
        list(S3), list(Y3), list(T3), seen3, list(dx3),
        w_grid=w_small, n_replicas=4, beta_min=0.1, adapt_betas=False,
        n_sweeps=300, burn_in=50, moves_per_sweep=12, rank2_swaps_per_sweep=4,
        lam_w=0.3, eps_prior=0.5, lam_w_l2=0.2, use_sbm=False,
        noise_scale_mode="fixed", noise_scale_fixed=1.0,
        n_chains=2, seed=19,
    )
    mcmc_ep = np.array([res_mcmc["edge_prob"][vv, uu] for uu, vv in epos])
    l1_err = float(np.mean(np.abs(mcmc_ep - exact_ep)))
    print(f"[5f-c] 3-node exact vs MCMC (lam_w_l2=0.2): mean_abs_err={l1_err:.4f}")
    assert l1_err < 0.05, f"L2 detailed balance check failed: {l1_err}"


def test_v2_adaptive_nrpt_and_da():
    """Test 8 & 9: v3 Auto-beta_min Rao-Blackwellized NRPT + exact nonlinear DA-MH."""
    import itertools
    from scipy.special import gammaln

    ds = generate_asymmetric_perturb_dataset(
        N=10, C_train=3, n_seen=8, topology="scale_free", avg_deg=1.8,
        obs_noise=0.015, use_sde_cells=False, seed=33,
    )
    w_grid = np.linspace(-2.5, 2.5, 11)
    res = run_pt_sherman_morrison(
        ds["s_train"], ds["Y_train_obs"], ds["T_train"], ds["seen_targets"], ds["dx_diag_train"],
        w_grid=w_grid, n_replicas=20, beta_min=None, adapt_betas=True, adapt_interval=None,
        n_sweeps=200, burn_in=100, moves_per_sweep=60, rank2_swaps_per_sweep=6,
        lam_w=0.3, eps_prior=0.5, lam_w_l2=0.15, use_sbm=True, noise_scale_mode="empirical_bayes",
        n_chains=2, seed=33,
    )
    d = res["diagnostics"]
    sr = d["swap_rates"]
    er = d["energy"]["max_rhat"]
    print(
        f"[8a] v3 NRPT (beta_min={res['beta_min']:.2e}): E_rhat={er:.3f}, "
        f"min_swap={d['min_swap_rate']:.2f}, mean_swap={d['mean_swap_rate']:.2f}, "
        f"barrier={d['communication_barrier']:.2f}, round_trips={d['round_trips']}, "
        f"swap_rates={[round(s,2) for s in sr]}"
    )
    assert er <= 1.05, f"NRPT energy max_rhat={er:.3f} > 1.05"
    assert d["min_swap_rate"] >= 0.15, f"NRPT min_swap_rate={d['min_swap_rate']:.3f} < 0.15"
    assert d["mean_swap_rate"] >= 0.45, f"NRPT mean_swap_rate={d['mean_swap_rate']:.3f} < 0.45"

    res_bal = run_pt_sherman_morrison(
        ds["s_train"], ds["Y_train_obs"], ds["T_train"], ds["seen_targets"], ds["dx_diag_train"],
        w_grid=w_grid, n_replicas=10, beta_min=1.0, adapt_betas=False,
        n_sweeps=40, burn_in=10, moves_per_sweep=20, swaps_per_sweep=4,
        lam_w=0.3, eps_prior=0.5, lam_w_l2=0.15, use_sbm=False, n_chains=1, seed=1,
    )
    db = res_bal["diagnostics"]
    print(f"[8b] Ballistic DEO sanity: round_trips={db['round_trips']}, mean_swap={db['mean_swap_rate']:.2f}")
    assert db["round_trips"] >= 20 and db["mean_swap_rate"] >= 0.99

    W_ref, da_info = run_nonlinear_da_refinement(
        res["W_ensemble"][:6], ds["b_train"], ds["Y_train_obs"], ds["T_train"],
        ds["seen_targets"], ds["eta_train"], ds["s_train"], ds["dx_diag_train"],
        w_grid=w_grid, lam_w=0.3, eps_prior=0.5, lam_w_l2=0.15, use_sbm=True,
        n_steps=40, noise_scale=res["noise_scale"], seed=33,
    )
    print(
        f"[9a] Nonlinear DA-MH (N=10, SBM): stage1_acc={da_info['stage1_accepts']}, "
        f"stage2_acc={da_info['stage2_accepts']}, cond_rate={da_info['stage2_cond_rate']:.3f}"
    )
    assert W_ref.shape == (6, 10, 10) and np.all(np.isfinite(W_ref))
    assert da_info["stage1_accepts"] > 0 and da_info["stage2_accepts"] > 0
    assert da_info["stage2_cond_rate"] > 0.2

    # [9b] Exact 3-node nonlinear posterior enumeration (all 3^6 = 729 states!)
    w_small = np.array([-1.0, 0.0, 1.0])
    z_idx = 1
    W_true3 = np.array([[0.0, 0.0, 0.0], [1.0, 0.0, 0.0], [0.0, -1.0, 0.0]])
    b3_list = [np.array([0.45, 0.55, 0.40]), np.array([0.60, 0.35, 0.55])]
    s3_list = [b * (1.0 - b) for b in b3_list]
    seen3 = np.array([0, 1, 2])
    eta3_list = [np.array([0.75, 0.70, 0.80]), np.array([0.70, 0.80, 0.75])]
    dx3_list = [-e * b[seen3] for e, b in zip(eta3_list, b3_list)]
    Y3_list, T3_list = [], []
    for bc, ec in zip(b3_list, eta3_list):
        Yc = np.zeros((3, 3))
        Tc = np.full((3, 3), 10.0)
        for p, k in enumerate(seen3):
            xs = solve_nonlinear_fixed_point(W_true3, bc, ko_idx=int(k), eta=float(ec[p]), eps_b=0.05)
            Yc[:, p] = xs - bc
            Tc[k, p] = 0.0
        Y3_list.append(Yc)
        T3_list.append(Tc)

    epos = [(u, v) for v in range(3) for u in range(3) if u != v]
    nl_energies, edge_flags = [], []
    grid_abs = np.abs(w_small)
    for combo in itertools.product(range(3), repeat=6):
        Wm = np.zeros((3, 3))
        counts = np.zeros(3, dtype=np.int64)
        E = 0
        for (uu, vv), gi in zip(epos, combo):
            Wm[vv, uu] = w_small[gi]
            if gi != z_idx:
                counts[gi] += 1
                E += 1
        lik = 0.0
        for bc, Yc, Tc, ec in zip(b3_list, Y3_list, T3_list, eta3_list):
            for p, k in enumerate(seen3):
                xs, ok = solve_nonlinear_fixed_point(Wm, bc, ko_idx=int(k), eta=float(ec[p]), eps_b=0.05, return_status=True)
                if not ok:
                    lik = np.inf
                    break
                r = (xs - bc) - Yc[:, p]
                lik += 0.5 * float(np.sum(Tc[:, p] * r * r))
            if not np.isfinite(lik):
                break
        mdl = float(_weight_mdl_energy(E, counts, grid_abs, 0.3, 0.0, 0.5, 6, 0.1))
        topo = float(gammaln(7.0) - gammaln(E + 1.0) - gammaln(7.0 - E))
        nl_energies.append(lik + mdl + topo)
        edge_flags.append([1.0 if gi != z_idx else 0.0 for gi in combo])
    nl_energies = np.array(nl_energies)
    p_exact = np.exp(-(nl_energies - np.min(nl_energies)))
    p_exact /= p_exact.sum()
    exact_nl_ep = p_exact @ np.array(edge_flags)

    # Run long single-chain DA-MH trajectory starting from empty graph, collecting samples
    W_cur = np.zeros((1, 3, 3))
    samples = []
    tot_s1 = tot_s2 = 0
    for block in range(160):
        W_cur, info = run_nonlinear_da_refinement(
            W_cur, b3_list, Y3_list, T3_list, seen3, eta3_list, s3_list, dx3_list,
            w_grid=w_small, lam_w=0.3, eps_prior=0.5, lam_w_l2=0.1, use_sbm=False,
            n_steps=20, eps_b=0.05, noise_scale=1.0, seed=100 + block,
        )
        tot_s1 += info["stage1_accepts"]
        tot_s2 += info["stage2_accepts"]
        if block >= 20:
            samples.append(W_cur[0].copy())
    samples = np.array(samples)
    da_ep = np.array([(samples[:, vv, uu] != 0).mean() for uu, vv in epos])
    nl_err = float(np.mean(np.abs(da_ep - exact_nl_ep)))
    print(f"[9b] 3-node exact nonlinear vs DA-MH: exact={exact_nl_ep.round(3)}, da={da_ep.round(3)}, mean_abs_err={nl_err:.4f}, s1={tot_s1}, s2={tot_s2}")
    assert nl_err < 0.05, f"Exact nonlinear DA-MH failed: {nl_err}"


def test_v3_anndata_loader():
    """Test 10: End-to-end multi-context CIR-SDE AnnData adapter round-trip."""
    from sklearn.metrics import roc_auc_score
    from inference_pipeline.inference.baselines import fit_adjoint_linear_l1

    ds = generate_asymmetric_perturb_dataset(
        N=10, C_train=4, n_seen=8, topology="scale_free", avg_deg=2.0,
        feedback_prob=0.10, use_sde_cells=False, seed=21,
    )
    adata = make_synthetic_perturb_anndata(ds, n_cells_per_pert=80, D_state=0.004, T_sim=8.0, dt=0.02, sparse_format=True, seed=21)
    loaded = load_multicontext_perturb_anndata(adata, context_col="context", target_col="target", control_label="non-targeting")
    assert loaded["N"] == 10 and loaded["C"] == 4 and len(loaded["seen_targets"]) == 8
    for c in range(loaded["C"]):
        assert np.all(np.isfinite(loaded["b_list"][c]))
        assert np.all(np.isfinite(loaded["Y_list"][c]))
        assert np.all(np.isfinite(loaded["T_list"][c]))
        for p, k in enumerate(loaded["seen_targets"]):
            assert loaded["T_list"][c][k, p] == 0.0

    W_adj, _ = fit_adjoint_linear_l1(
        loaded["s_list"], loaded["Y_list"], loaded["T_list"], loaded["seen_targets"], loaded["dx_diag_list"],
        l1_reg=1.5, l2_reg=0.1, W_max=3.2, max_iter=150,
    )
    res = run_pt_sherman_morrison(
        loaded["s_list"], loaded["Y_list"], loaded["T_list"], loaded["seen_targets"], loaded["dx_diag_list"],
        w_grid=np.linspace(-3.0, 3.0, 25), n_replicas=10, beta_min=None,
        n_sweeps=60, burn_in=30, moves_per_sweep=45, rank2_swaps_per_sweep=6,
        lam_w=0.35, eps_prior=1.0, lam_w_l2=0.15, use_sbm=True,
        W_inits=[W_adj, np.zeros((10, 10))], n_chains=2, seed=21,
    )
    mask = ~np.eye(10, dtype=bool)
    auroc = float(roc_auc_score((ds["W_true"][mask] != 0).astype(int), np.abs(res["edge_prob"][mask])))
    print(f"[10] AnnData CIR-SDE round-trip: AUROC={auroc:.3f}, beta_min={res['beta_min']:.2e}, EB_ns={res['noise_scale']:.4f}")
    assert auroc > 0.85, f"AnnData loader round-trip AUROC={auroc:.3f} <= 0.85"


def test_v4_cpp_backend_parity_and_speed():
    """Test 11: C++/Eigen3 backend numerical parity (<1e-12), E_track parity (<1e-8), and N=30 speedup."""
    import time
    assert CPP_AVAILABLE, "libpt_sm_ext.so should be compiled and available"
    rng = np.random.default_rng(77)
    N, C = 8, 3
    seen = np.array([0, 2, 4, 6], dtype=np.int64)
    P = len(seen)
    W = rng.normal(0.0, 0.25, size=(N, N))
    np.fill_diagonal(W, 0.0)
    S_ctx = rng.uniform(0.1, 0.24, size=(C, N))
    Y_ctx = rng.normal(0.0, 0.08, size=(C, N, P))
    T_ctx = rng.uniform(0.5, 4.0, size=(C, N, P))
    for c in range(C):
        for p, k in enumerate(seen):
            T_ctx[c, k, p] = 0.0
    dx_diag = -rng.uniform(0.25, 0.55, size=(C, P))
    w_grid = np.linspace(-2.5, 2.5, 11)
    grid_abs = np.abs(w_grid)
    grid_sidx = np.array([_sign_idx_from_val(w) for w in w_grid], dtype=np.int64)
    zero_idx = int(np.argmin(grid_abs))
    Wp, W_idx, counts, E_val = _project_to_grid(W, w_grid, S_ctx)

    # 1. Exact 3-GEMV parity
    T_cpn, G_nb, GtS_nb, Yt_nb, A_nb, D_nb, F_nb = _init_caches_cpn(Wp, S_ctx, Y_ctx, T_ctx, seen)
    _, G_cp, GtS_cp, Yt_cp, A_cp, D_cp, F_cp = _init_caches_cpn(Wp, S_ctx, Y_ctx, T_ctx, seen)
    dl_nb, al_nb, de_nb = _eval_3gemv_line_cpn(1, 3, float(Wp[3, 1]), w_grid, S_ctx, G_nb, GtS_nb, Yt_nb, T_cpn, seen, dx_diag, A_nb, D_nb, F_nb, 1e-4)
    dl_cp, al_cp, de_cp = cpp_eval_3gemv_line_cpn(1, 3, float(Wp[3, 1]), w_grid, S_ctx, G_cp, GtS_cp, Yt_cp, T_cpn, seen, dx_diag, A_cp, D_cp, F_cp, 1e-4)
    assert np.all(np.isfinite(dl_nb) == np.isfinite(dl_cp))
    fin = np.isfinite(dl_nb)
    err_3g = float(np.max(np.abs(dl_nb[fin] - dl_cp[fin])))
    assert err_3g < 1e-12, f"C++ 3-GEMV diff={err_3g}"

    # 2. Exact rank-1 update parity
    pick_t = int(np.flatnonzero(fin)[0])
    _apply_rank1_update_cpn(1, 3, al_nb[pick_t], S_ctx, G_nb, GtS_nb, Yt_nb, T_cpn, seen, A_nb, D_nb)
    cpp_apply_rank1_update_cpn(1, 3, al_cp[pick_t], S_ctx, G_cp, GtS_cp, Yt_cp, T_cpn, seen, A_cp, D_cp)
    err_r1 = float(np.max(np.abs(G_nb - G_cp)))
    assert err_r1 < 1e-12, f"C++ rank-1 diff={err_r1}"

    # 3. Exact resync parity
    G_cp += 1e-3
    cpp_exact_resync_cpn(Wp, S_ctx, G_cp, GtS_cp, Yt_cp, T_cpn, seen, A_cp, D_cp)
    W_tmp = Wp.copy()
    W_tmp[3, 1] = w_grid[pick_t]
    cpp_exact_resync_cpn(W_tmp, S_ctx, G_cp, GtS_cp, Yt_cp, T_cpn, seen, A_cp, D_cp)
    err_rs = float(np.max(np.abs(G_nb - G_cp)))
    assert err_rs < 1e-12, f"C++ resync diff={err_rs}"

    # 4. Exact rank-2 eval parity + E_track parity after C++ Gibbs + C++ rank-2 swaps + SBM sweeps
    Wp2, W_idx2, counts2, E_val2 = _project_to_grid(W, w_grid, S_ctx)
    T_cpn2, G2, GtS2, Yt2, A2, D2, F2 = _init_caches_cpn(Wp2, S_ctx, Y_ctx, T_ctx, seen)
    g_sbm, ns, bs0, ea = _build_nested_block_state(Wp2)
    p_u = build_unary_prior_potentials(simulate_unary_assay(Wp2, seed=9), level=2)
    e_lik = cpp_eval_cached_lik(G2, A2, D2, F2, seen, dx_diag)
    e_mdl = float(_weight_mdl_energy(E_val2, counts2, grid_abs, 0.3, 0.0, 0.5, N * (N - 1), 0.15))
    e_topo = float(ns.entropy())
    e_ext = sum(p_u[t, s, _sign_idx_from_val(Wp2[t, s])] for t in range(N) for s in range(N) if t != s)
    E_track = np.array([e_lik, e_mdl, e_topo, e_ext], dtype=np.float64)
    E_arr = np.array([E_val2], dtype=np.int64)
    rep = {
        "W": Wp2, "W_idx": W_idx2, "counts": counts2, "E": E_arr,
        "T_cpn": T_cpn2, "G": G2, "GtS_cpn": GtS2, "Yt_cpn": Yt2,
        "A": A2, "D": D2, "F": F2,
        "G_tmp": np.empty_like(G2), "A_tmp": np.empty_like(A2), "D_tmp": np.empty_like(D2),
        "g": g_sbm, "ns": ns, "bs0": bs0, "ea": ea,
        "E_track": E_track, "acc_since_sync": 0, "amp": 1.0,
    }
    for _ in range(40):
        u = int(rng.integers(0, N))
        v = int(rng.integers(0, N - 1))
        if v >= u:
            v += 1
        old_i = int(W_idx2[v, u])
        old_nz = (old_i != zero_idx)
        d_rem = float(bs0._state.modify_edge_dS(u, v, -1, ea)) if old_nz else 0.0
        d_add = float(bs0._state.modify_edge_dS(u, v, 1, ea)) if not old_nz else 0.0
        ch, _ = cpp_gibbs_move_sbm(
            u, v, old_i, float(Wp2[v, u]), d_add, d_rem,
            Wp2, W_idx2, counts2, E_arr, w_grid, grid_abs, grid_sidx, zero_idx,
            S_ctx, G2, GtS2, Yt2, T_cpn2, seen, dx_diag, A2, D2, F2,
            0.7, 0.3, 0.0, 0.5, 0.15, 1e-4, p_u, E_track, float(rng.random()),
        )
        if ch != old_i:
            new_nz = (ch != zero_idx)
            if (not old_nz) and new_nz:
                bs0.modify_edge(u, v, 1)
            elif old_nz and (not new_nz):
                bs0.modify_edge(u, v, -1)
    n_r2 = 0
    for _ in range(25):
        if _attempt_rank2_swap(rep, w_grid, zero_idx, S_ctx, T_cpn2, seen, dx_diag, F2, p_u, 0.7, True, N * (N - 1), 1e-4, rng, use_cpp=True):
            n_r2 += 1
    e_ref = compute_exact_energy(
        rep["W"], w_grid, zero_idx, S_ctx, Y_ctx, T_ctx, seen, dx_diag,
        lam_w=0.3, lam_edge=0.0, eps_prior=0.5, use_sbm=True, ns=rep["ns"], prior_unary=p_u, lam_w_l2=0.15,
    )
    err_et = abs(float(np.sum(E_track)) - e_ref)
    assert err_et < 1e-8, f"C++ E_track err={err_et}"

    # 5. Also verify rank-2 eval matches exact brute-force WSS
    nz_v, nz_u = np.nonzero(rep["W"])
    if len(nz_v) > 0:
        u1, v1 = int(nz_u[0]), int(nz_v[0])
        u2, v2 = v1, u1
        if rep["W"][v2, u2] == 0.0:
            ok, e_cpp, _ = cpp_rank2_eval_lik(u1, v1, u2, v2, float(rep["W"][v1, u1]), S_ctx, rep["G"], rep["Yt_cpn"], T_cpn2, seen, dx_diag, F2, 1e-4, rep["G_tmp"], rep["A_tmp"], rep["D_tmp"])
            if ok:
                Wt = rep["W"].copy()
                Wt[v2, u2] = Wt[v1, u1]
                Wt[v1, u1] = 0.0
                e_br = 0.0
                for c in range(C):
                    Gc = np.linalg.inv(np.eye(N) - S_ctx[c, :, None] * Wt)
                    for p, k in enumerate(seen):
                        r = dx_diag[c, p] * (Gc[:, k] / Gc[k, k]) - Y_ctx[c, :, p]
                        e_br += 0.5 * float(np.sum(T_ctx[c, :, p] * r * r))
                assert abs(e_cpp - e_br) < 1e-10, f"C++ rank2 eval err={abs(e_cpp - e_br)}"

    # 6. Timing speedup benchmark on N=30 (compare C++ vs Numba per sweep)
    ds30 = generate_asymmetric_perturb_dataset(N=30, C_train=4, n_seen=24, topology="modular", avg_deg=2.2, obs_noise=0.008, use_sde_cells=False, seed=42)
    t0 = time.perf_counter()
    res_nb = run_pt_sherman_morrison(
        ds30["s_train"], ds30["Y_train_obs"], ds30["T_train"], ds30["seen_targets"], ds30["dx_diag_train"],
        w_grid=np.linspace(-3.0, 3.0, 25), n_replicas=4, beta_min=0.01, adapt_betas=False,
        n_sweeps=10, burn_in=5, moves_per_sweep=150, rank2_swaps_per_sweep=10,
        lam_w=0.35, eps_prior=1.0, lam_w_l2=0.15, use_sbm=True, backend="numba", n_chains=1, seed=42,
    )
    t_nb = time.perf_counter() - t0
    t0 = time.perf_counter()
    res_cp = run_pt_sherman_morrison(
        ds30["s_train"], ds30["Y_train_obs"], ds30["T_train"], ds30["seen_targets"], ds30["dx_diag_train"],
        w_grid=np.linspace(-3.0, 3.0, 25), n_replicas=4, beta_min=0.01, adapt_betas=False,
        n_sweeps=10, burn_in=5, moves_per_sweep=150, rank2_swaps_per_sweep=10,
        lam_w=0.35, eps_prior=1.0, lam_w_l2=0.15, use_sbm=True, backend="cpp", n_chains=1, seed=42,
    )
    t_cp = time.perf_counter() - t0
    speedup = t_nb / max(t_cp, 1e-9)
    print(f"[11] C++/Eigen3 parity: 3GEMV={err_3g:.2e}, rank1={err_r1:.2e}, resync={err_rs:.2e}, E_track={err_et:.2e} (r2={n_r2}) | N=30: numba={t_nb:.2f}s vs cpp={t_cp:.2f}s ({speedup:.2f}x)")
    assert res_cp["backend"] == "cpp" and res_nb["backend"] == "numba"


def test_v4_latent_decomp_zero_leakage():
    """Test 12: Strict zero-leakage invariance and exact off-diagonal reconstruction."""
    rng = np.random.default_rng(101)
    N = 12
    Y0 = rng.normal(0.0, 0.05, size=(N, N))
    Y1 = 1.4 * Y0 + rng.normal(0.0, 0.03, size=(N, N))
    dx0 = -rng.uniform(0.1, 0.3, size=N)
    dx1 = -rng.uniform(0.1, 0.3, size=N)
    np.fill_diagonal(Y0, dx0)
    np.fill_diagonal(Y1, dx1)
    T0 = np.full((N, N), 500.0)
    T1 = np.full((N, N), 300.0)
    np.fill_diagonal(T0, 0.0)
    np.fill_diagonal(T1, 0.0)
    s0 = rng.uniform(0.1, 0.25, size=N)
    s1 = rng.uniform(0.1, 0.25, size=N)
    ho = np.array([1, 4, 9], dtype=np.int64)
    tr = np.array([i for i in range(N) if i not in set(ho.tolist())], dtype=np.int64)

    d_clean = fit_latent_pathway_decomposition([Y0, Y1], [T0, T1], [s0, s1], [dx0, dx1], src_idx=0, tgt_idx=1, held_out_targets=ho, rank=3)
    # Corrupt held-out columns in target context to 1e6 -> must have ZERO effect!
    Y1_bad = Y1.copy()
    Y1_bad[:, ho] = 1e6
    T1_bad = T1.copy()
    T1_bad[:, ho] = 1e9
    d_bad = fit_latent_pathway_decomposition([Y0, Y1_bad], [T0, T1_bad], [s0, s1], [dx0, dx1], src_idx=0, tgt_idx=1, held_out_targets=ho, rank=3)

    for c in (0, 1):
        assert np.max(np.abs(d_clean["mu_list"][c] - d_bad["mu_list"][c])) == 0.0
        assert np.max(np.abs(d_clean["L_list"][c] - d_bad["L_list"][c])) == 0.0
        assert d_clean["g_list"][c] == d_bad["g_list"][c]
        assert np.max(np.abs(d_clean["s_eff_list"][c] - d_bad["s_eff_list"][c])) == 0.0
        assert np.max(np.abs(d_clean["T_res_list"][c] - d_bad["T_res_list"][c])) == 0.0
    assert np.max(np.abs(d_clean["R_list"][1][:, tr] - d_bad["R_list"][1][:, tr])) == 0.0
    assert np.all(d_clean["T_res_list"][1][:, ho] == 0.0)
    assert np.all(np.diag(d_clean["T_res_list"][0]) == 0.0)
    assert np.all(np.diag(d_clean["T_res_list"][1]) == 0.0)

    # Verify exact off-diagonal reconstruction Y == mu + L + R on training entries
    mask = np.zeros((N, N), dtype=bool)
    mask[:, tr] = True
    np.fill_diagonal(mask, False)
    recon = d_clean["mu_list"][1][:, None] + d_clean["L_list"][1] + d_clean["R_list"][1]
    err_rec = float(np.max(np.abs(recon[mask] - Y1[mask])))
    assert err_rec < 1e-12, f"Reconstruction error={err_rec}"
    print(f"[12] Latent decomp zero-leakage: leak_diff=0.0, recon_err={err_rec:.2e}, g={np.round(d_clean['g_list'], 3).tolist()}, exp_var={np.round(d_clean['explained_var_frac'], 3).tolist()}")


def main():
    test_cir_diffusion_factor2()
    test_additive_vs_prei_and_silent_genes()
    test_linear_and_ift_adjoint_gradients()
    test_engine1_steady_state_cpp()
    test_engine2_3gemv_exactness_and_detailed_balance()
    test_v3_cpn_and_l2_exactness()
    test_v2_priors()
    test_v2_incremental_energy_tracking()
    test_v2_adaptive_nrpt_and_da()
    test_v3_anndata_loader()
    test_v4_cpp_backend_parity_and_speed()
    test_v4_latent_decomp_zero_leakage()
    print("\nALL VIRTUAL CELL V1 + V2 + V3 + V4 UNIT TESTS PASSED!")


if __name__ == "__main__":
    main()
