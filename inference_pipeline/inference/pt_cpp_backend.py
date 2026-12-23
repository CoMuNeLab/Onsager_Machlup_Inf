"""
Zero-copy ctypes wrapper around gene_expr/libpt_sm_ext.so (C++/Eigen3 backend
for Engine II Virtual Cell v4).

Falls back cleanly when the shared library has not been compiled (`CPP_AVAILABLE = False`).
"""
import ctypes
import os
import numpy as np

_HERE = os.path.dirname(os.path.abspath(__file__))
_LIB_PATH = os.path.abspath(os.path.join(_HERE, "../../gene_expr/libpt_sm_ext.so"))

_c_double_p = ctypes.POINTER(ctypes.c_double)
_c_int64_p = ctypes.POINTER(ctypes.c_int64)
_c_i64 = ctypes.c_int64
_c_u64 = ctypes.c_uint64
_c_dbl = ctypes.c_double
_c_int = ctypes.c_int

_lib = None
CPP_AVAILABLE = False

if os.path.exists(_LIB_PATH):
    try:
        _lib = ctypes.CDLL(_LIB_PATH)
        _lib.pt_eval_3gemv_line_cpn.argtypes = [
            _c_i64, _c_i64, _c_dbl,
            _c_double_p, _c_i64,
            _c_double_p, _c_double_p,
            _c_double_p, _c_double_p, _c_double_p,
            _c_int64_p, _c_double_p,
            _c_double_p, _c_double_p, _c_double_p,
            _c_i64, _c_i64, _c_i64, _c_dbl,
            _c_double_p, _c_double_p, _c_double_p,
        ]
        _lib.pt_eval_3gemv_line_cpn.restype = None

        _lib.pt_apply_rank1_update_cpn.argtypes = [
            _c_i64, _c_i64, _c_double_p,
            _c_double_p, _c_double_p, _c_double_p, _c_double_p,
            _c_int64_p, _c_double_p, _c_double_p,
            _c_i64, _c_i64, _c_i64,
        ]
        _lib.pt_apply_rank1_update_cpn.restype = None

        _lib.pt_gibbs_move_sbm.argtypes = [
            _c_i64, _c_i64, _c_i64, _c_dbl,
            _c_dbl, _c_dbl,
            _c_double_p, _c_int64_p, _c_int64_p, _c_int64_p,
            _c_double_p, _c_double_p, _c_int64_p,
            _c_i64, _c_i64,
            _c_double_p, _c_double_p,
            _c_double_p, _c_double_p, _c_double_p,
            _c_int64_p, _c_double_p,
            _c_double_p, _c_double_p, _c_double_p,
            _c_i64, _c_i64, _c_i64,
            _c_dbl, _c_dbl, _c_dbl, _c_dbl, _c_dbl,
            _c_dbl, _c_double_p, _c_double_p,
            _c_dbl, _c_double_p,
        ]
        _lib.pt_gibbs_move_sbm.restype = _c_i64

        _lib.pt_sub_sweep_no_sbm.argtypes = [
            _c_double_p, _c_int64_p, _c_int64_p, _c_int64_p,
            _c_double_p, _c_double_p, _c_int64_p,
            _c_i64, _c_i64,
            _c_double_p, _c_double_p,
            _c_double_p, _c_double_p, _c_double_p,
            _c_int64_p, _c_double_p,
            _c_double_p, _c_double_p, _c_double_p,
            _c_i64, _c_i64, _c_i64,
            _c_dbl, _c_dbl, _c_dbl, _c_dbl, _c_dbl,
            _c_dbl, _c_i64,
            _c_int64_p, _c_i64,
            _c_double_p, _c_double_p,
            _c_u64, _c_double_p,
        ]
        _lib.pt_sub_sweep_no_sbm.restype = _c_i64

        _lib.pt_rank2_eval_lik.argtypes = [
            _c_i64, _c_i64, _c_i64, _c_i64, _c_dbl,
            _c_double_p, _c_double_p,
            _c_double_p, _c_double_p,
            _c_int64_p, _c_double_p, _c_double_p,
            _c_i64, _c_i64, _c_i64, _c_dbl,
            _c_double_p, _c_double_p, _c_double_p,
            _c_double_p, _c_double_p,
        ]
        _lib.pt_rank2_eval_lik.restype = _c_int

        _lib.pt_rank2_commit.argtypes = [
            _c_double_p, _c_double_p, _c_double_p,
            _c_double_p, _c_int64_p,
            _c_double_p, _c_double_p, _c_double_p, _c_double_p,
            _c_i64, _c_i64, _c_i64,
        ]
        _lib.pt_rank2_commit.restype = None

        _lib.pt_exact_resync_cpn.argtypes = [
            _c_double_p, _c_double_p,
            _c_double_p, _c_double_p, _c_double_p, _c_double_p,
            _c_int64_p, _c_double_p, _c_double_p,
            _c_i64, _c_i64, _c_i64,
        ]
        _lib.pt_exact_resync_cpn.restype = None

        _lib.pt_freivalds_check_and_resync_cpn.argtypes = [
            _c_double_p, _c_double_p,
            _c_double_p, _c_double_p, _c_double_p, _c_double_p,
            _c_int64_p, _c_double_p, _c_double_p,
            _c_i64, _c_i64, _c_i64,
            _c_double_p, _c_dbl, _c_double_p,
        ]
        _lib.pt_freivalds_check_and_resync_cpn.restype = _c_int

        _lib.pt_eval_cached_lik.argtypes = [
            _c_double_p, _c_double_p, _c_double_p,
            _c_double_p, _c_int64_p, _c_double_p,
            _c_i64, _c_i64, _c_i64,
        ]
        _lib.pt_eval_cached_lik.restype = _c_dbl

        CPP_AVAILABLE = True
    except OSError:
        _lib = None
        CPP_AVAILABLE = False


def _dp(arr):
    return arr.ctypes.data_as(_c_double_p)


def _ip(arr):
    return arr.ctypes.data_as(_c_int64_p)


def cpp_eval_3gemv_line_cpn(
    u, v, w_old, w_grid, S_ctx, G_ctx, GtS_cpn, Yt_cpn, T_cpn,
    seen, dx_diag, A_cache, D_cache, F_static, eps_det,
    d_lik_out=None, alphas_out=None, dens_out=None,
):
    C, N = S_ctx.shape
    P = seen.shape[0]
    Ts = w_grid.shape[0]
    if d_lik_out is None:
        d_lik_out = np.empty(Ts, dtype=np.float64)
    if alphas_out is None:
        alphas_out = np.empty((Ts, C), dtype=np.float64)
    if dens_out is None:
        dens_out = np.empty((Ts, C), dtype=np.float64)
    _lib.pt_eval_3gemv_line_cpn(
        int(u), int(v), float(w_old),
        _dp(w_grid), int(Ts),
        _dp(S_ctx), _dp(G_ctx),
        _dp(GtS_cpn), _dp(Yt_cpn), _dp(T_cpn),
        _ip(seen), _dp(dx_diag),
        _dp(A_cache), _dp(D_cache), _dp(F_static),
        int(C), int(N), int(P), float(eps_det),
        _dp(d_lik_out), _dp(alphas_out), _dp(dens_out),
    )
    return d_lik_out, alphas_out, dens_out


def cpp_apply_rank1_update_cpn(
    u, v, alpha_vec, S_ctx, G_ctx, GtS_cpn, Yt_cpn, T_cpn, seen, A_cache, D_cache,
):
    C, N = S_ctx.shape
    P = seen.shape[0]
    av = np.ascontiguousarray(alpha_vec, dtype=np.float64)
    _lib.pt_apply_rank1_update_cpn(
        int(u), int(v), _dp(av),
        _dp(G_ctx), _dp(GtS_cpn), _dp(Yt_cpn), _dp(T_cpn),
        _ip(seen), _dp(A_cache), _dp(D_cache),
        int(C), int(N), int(P),
    )


def cpp_gibbs_move_sbm(
    u, v, old_i, w_old, d_sbm_add, d_sbm_rem,
    W, W_idx, counts, E_arr, w_grid, grid_abs, grid_sidx, zero_idx,
    S_ctx, G_ctx, GtS_cpn, Yt_cpn, T_cpn, seen, dx_diag,
    A_cache, D_cache, F_static, beta_r, lam_w, lam_edge, eps_prior, lam_w_l2,
    eps_det, prior_unary, E_track, u_rand,
):
    C, N = S_ctx.shape
    P = seen.shape[0]
    Ts = w_grid.shape[0]
    amp_out = _c_dbl(1.0)
    choice = _lib.pt_gibbs_move_sbm(
        int(u), int(v), int(old_i), float(w_old),
        float(d_sbm_add), float(d_sbm_rem),
        _dp(W), _ip(W_idx), _ip(counts), _ip(E_arr),
        _dp(w_grid), _dp(grid_abs), _ip(grid_sidx),
        int(Ts), int(zero_idx),
        _dp(S_ctx), _dp(G_ctx),
        _dp(GtS_cpn), _dp(Yt_cpn), _dp(T_cpn),
        _ip(seen), _dp(dx_diag),
        _dp(A_cache), _dp(D_cache), _dp(F_static),
        int(C), int(N), int(P),
        float(beta_r), float(lam_w), float(lam_edge), float(eps_prior), float(lam_w_l2),
        float(eps_det), _dp(prior_unary), _dp(E_track),
        float(u_rand), ctypes.byref(amp_out),
    )
    return int(choice), float(amp_out.value)


def make_replica_cpp_ptrs(rep, w_grid, grid_abs, grid_sidx, S_ctx, seen, dx_diag, prior_unary, zero_idx):
    """Pre-compute ctypes pointers ONCE per replica to eliminate per-move marshaling overhead."""
    C, N = S_ctx.shape
    P = seen.shape[0]
    Ts = w_grid.shape[0]
    amp_out = _c_dbl(1.0)
    return (
        _dp(rep["W"]), _ip(rep["W_idx"]), _ip(rep["counts"]), _ip(rep["E"]),
        _dp(w_grid), _dp(grid_abs), _ip(grid_sidx),
        int(Ts), int(zero_idx),
        _dp(S_ctx), _dp(rep["G"]),
        _dp(rep["GtS_cpn"]), _dp(rep["Yt_cpn"]), _dp(rep["T_cpn"]),
        _ip(seen), _dp(dx_diag),
        _dp(rep["A"]), _dp(rep["D"]), _dp(rep["F"]),
        int(C), int(N), int(P),
        _dp(prior_unary), _dp(rep["E_track"]),
        amp_out, ctypes.byref(amp_out),
    )


def cpp_gibbs_move_sbm_fast(
    ptrs, u, v, old_i, w_old, d_sbm_add, d_sbm_rem,
    beta_r, lam_w, lam_edge, eps_prior, lam_w_l2, eps_det, u_rand,
):
    (
        pW, pWi, pCnt, pE, pWg, pGa, pGs, Ts, z_idx,
        pS, pG, pGtS, pYt, pT, pSeen, pDx, pA, pD, pF,
        C, N, P, pPu, pEt, amp_out, pAmp,
    ) = ptrs
    choice = _lib.pt_gibbs_move_sbm(
        u, v, old_i, w_old,
        d_sbm_add, d_sbm_rem,
        pW, pWi, pCnt, pE, pWg, pGa, pGs, Ts, z_idx,
        pS, pG, pGtS, pYt, pT, pSeen, pDx, pA, pD, pF,
        C, N, P,
        beta_r, lam_w, lam_edge, eps_prior, lam_w_l2,
        eps_det, pPu, pEt, u_rand, pAmp,
    )
    return int(choice), float(amp_out.value)


def cpp_sub_sweep_no_sbm(
    W, W_idx, counts, E_arr, w_grid, grid_abs, grid_sidx, zero_idx,
    S_ctx, G_ctx, GtS_cpn, Yt_cpn, T_cpn, seen, dx_diag,
    A_cache, D_cache, F_static, beta_r, lam_w, lam_edge, eps_prior, eps_det,
    n_moves, edge_pairs, prior_unary, E_track, seed, lam_w_l2=0.0,
):
    C, N = S_ctx.shape
    P = seen.shape[0]
    Ts = w_grid.shape[0]
    n_pairs = edge_pairs.shape[0]
    max_amp = _c_dbl(1.0)
    n_acc = _lib.pt_sub_sweep_no_sbm(
        _dp(W), _ip(W_idx), _ip(counts), _ip(E_arr),
        _dp(w_grid), _dp(grid_abs), _ip(grid_sidx),
        int(Ts), int(zero_idx),
        _dp(S_ctx), _dp(G_ctx),
        _dp(GtS_cpn), _dp(Yt_cpn), _dp(T_cpn),
        _ip(seen), _dp(dx_diag),
        _dp(A_cache), _dp(D_cache), _dp(F_static),
        int(C), int(N), int(P),
        float(beta_r), float(lam_w), float(lam_edge), float(eps_prior), float(lam_w_l2),
        float(eps_det), int(n_moves),
        _ip(edge_pairs), int(n_pairs),
        _dp(prior_unary), _dp(E_track),
        int(seed) & 0xFFFFFFFFFFFFFFFF, ctypes.byref(max_amp),
    )
    return int(n_acc), float(max_amp.value)


def cpp_rank2_eval_lik(
    u1, v1, u2, v2, w_val, S_ctx, G_ctx, Yt_cpn, T_cpn, seen, dx_diag, F_static,
    eps_det, G_tmp, A_new, D_new,
):
    C, N = S_ctx.shape
    P = seen.shape[0]
    e_new = _c_dbl(0.0)
    amp_f = _c_dbl(1.0)
    ok = _lib.pt_rank2_eval_lik(
        int(u1), int(v1), int(u2), int(v2), float(w_val),
        _dp(S_ctx), _dp(G_ctx),
        _dp(Yt_cpn), _dp(T_cpn),
        _ip(seen), _dp(dx_diag), _dp(F_static),
        int(C), int(N), int(P), float(eps_det),
        _dp(G_tmp), _dp(A_new), _dp(D_new),
        ctypes.byref(e_new), ctypes.byref(amp_f),
    )
    return bool(ok), float(e_new.value), float(amp_f.value)


def cpp_rank2_commit(G_tmp, A_new, D_new, T_cpn, seen, G_ctx, GtS_cpn, A_cache, D_cache):
    C, N, _ = G_ctx.shape
    P = seen.shape[0]
    _lib.pt_rank2_commit(
        _dp(G_tmp), _dp(A_new), _dp(D_new),
        _dp(T_cpn), _ip(seen),
        _dp(G_ctx), _dp(GtS_cpn), _dp(A_cache), _dp(D_cache),
        int(C), int(N), int(P),
    )


def cpp_exact_resync_cpn(W, S_ctx, G_ctx, GtS_cpn, Yt_cpn, T_cpn, seen, A_cache, D_cache):
    C, N = S_ctx.shape
    P = seen.shape[0]
    _lib.pt_exact_resync_cpn(
        _dp(W), _dp(S_ctx),
        _dp(G_ctx), _dp(GtS_cpn), _dp(Yt_cpn), _dp(T_cpn),
        _ip(seen), _dp(A_cache), _dp(D_cache),
        int(C), int(N), int(P),
    )


def cpp_freivalds_check_and_resync(
    W, S_ctx, G_ctx, GtS_cpn, Yt_cpn, T_cpn, seen, A_cache, D_cache, rng, tol=1e-8,
):
    C, N = S_ctx.shape
    P = seen.shape[0]
    z = np.ascontiguousarray(rng.choice(np.array([-1.0, 1.0]), size=N), dtype=np.float64)
    max_res = _c_dbl(0.0)
    did = _lib.pt_freivalds_check_and_resync_cpn(
        _dp(W), _dp(S_ctx),
        _dp(G_ctx), _dp(GtS_cpn), _dp(Yt_cpn), _dp(T_cpn),
        _ip(seen), _dp(A_cache), _dp(D_cache),
        int(C), int(N), int(P),
        _dp(z), float(tol), ctypes.byref(max_res),
    )
    return bool(did), float(max_res.value)


def cpp_eval_cached_lik(G_ctx, A_cache, D_cache, F_static, seen, dx_diag):
    C, N, _ = G_ctx.shape
    P = seen.shape[0]
    return float(_lib.pt_eval_cached_lik(
        _dp(G_ctx), _dp(A_cache), _dp(D_cache),
        _dp(F_static), _ip(seen), _dp(dx_diag),
        int(C), int(N), int(P),
    ))
