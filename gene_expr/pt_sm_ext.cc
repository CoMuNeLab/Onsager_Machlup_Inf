// Fast C++/Eigen3 backend for Engine II (Virtual Cell v4).
// Flat extern "C" API operating directly on contiguous RowMajor NumPy buffers.
//
// Conventions:
//   - W[target, source] encodes directed edge source -> target, diag(W) = 0.
//   - G_ctx shape: (C, N, N) RowMajor.
//   - GtS_cpn, Yt_cpn, T_cpn shape: (C, P, N) RowMajor.
//   - A_cache, D_cache, F_static, dx_diag shape: (C, P) RowMajor.
//   - prior_unary shape: (N, N, 3) RowMajor (s_idx: 0 => w<0, 1 => w==0, 2 => w>0).
//   - E_track shape: (4,) [E_lik, E_mdl, E_topo_or_sbm, E_ext].
//
// IMPORTANT: compile WITHOUT -ffast-math so std::isfinite() and +/-inf pole guards stay exact.

#include <algorithm>
#include <cmath>
#include <cstdint>
#include <limits>
#include <random>
#include <vector>

#include <Eigen/Dense>
#include <Eigen/LU>

namespace {

using RowMat = Eigen::Matrix<double, Eigen::Dynamic, Eigen::Dynamic, Eigen::RowMajor>;
using ConstRowMap = Eigen::Map<const RowMat>;
using RowMap = Eigen::Map<RowMat>;
using ArrMap = Eigen::Map<Eigen::ArrayXd>;
using ConstArrMap = Eigen::Map<const Eigen::ArrayXd>;

inline int64_t sign_idx(double w) {
    if (w < 0.0) return 0;
    if (w > 0.0) return 2;
    return 1;
}

inline double weight_mdl_delta(
    int64_t E, const int64_t* counts, const double* grid_abs, int64_t B,
    int64_t old_idx, int64_t new_idx, int64_t zero_idx,
    double lam_w, double lam_edge, double eps_prior, double lam_w_l2
) {
    if (old_idx == new_idx) return 0.0;
    double d_en = 0.0;
    if (lam_w_l2 != 0.0) {
        const double ao = grid_abs[old_idx];
        const double an = grid_abs[new_idx];
        d_en += 0.5 * lam_w_l2 * (an * an - ao * ao);
    }
    const bool old_nz = (old_idx != zero_idx);
    const bool new_nz = (new_idx != zero_idx);

    if (old_nz && new_nz) {
        const int64_t mo = counts[old_idx];
        const int64_t mn = counts[new_idx];
        d_en += std::log(static_cast<double>(mo)) - std::log(static_cast<double>(mn + 1));
        int64_t dk = 0;
        if (mo == 1) {
            dk -= 1;
            d_en -= lam_w * grid_abs[old_idx];
        }
        if (mn == 0) {
            dk += 1;
            d_en += lam_w * grid_abs[new_idx];
        }
        if (dk != 0) {
            int64_t k_act = 0;
            for (int64_t b = 0; b < B; ++b) {
                if (counts[b] > 0) ++k_act;
            }
            const int64_t k_new = k_act + dk;
            d_en += std::lgamma(static_cast<double>(k_act + 1))
                  + std::lgamma(static_cast<double>(B - k_act + 1))
                  - std::lgamma(static_cast<double>(k_new + 1))
                  - std::lgamma(static_cast<double>(B - k_new + 1))
                  + eps_prior * static_cast<double>(dk);
        }
    } else if (new_nz) {
        const int64_t mn = counts[new_idx];
        d_en += std::log(static_cast<double>(E + 1)) - std::log(static_cast<double>(mn + 1)) + lam_edge;
        if (mn == 0) {
            int64_t k_act = 0;
            for (int64_t b = 0; b < B; ++b) {
                if (counts[b] > 0) ++k_act;
            }
            const int64_t k_new = k_act + 1;
            d_en += std::lgamma(static_cast<double>(k_act + 1))
                  + std::lgamma(static_cast<double>(B - k_act + 1))
                  - std::lgamma(static_cast<double>(k_new + 1))
                  - std::lgamma(static_cast<double>(B - k_new + 1))
                  + lam_w * grid_abs[new_idx] + eps_prior;
        }
    } else {
        const int64_t mo = counts[old_idx];
        d_en += std::log(static_cast<double>(mo)) - std::log(static_cast<double>(E)) - lam_edge;
        if (mo == 1) {
            int64_t k_act = 0;
            for (int64_t b = 0; b < B; ++b) {
                if (counts[b] > 0) ++k_act;
            }
            const int64_t k_new = k_act - 1;
            d_en += std::lgamma(static_cast<double>(k_act + 1))
                  + std::lgamma(static_cast<double>(B - k_act + 1))
                  - std::lgamma(static_cast<double>(k_new + 1))
                  - std::lgamma(static_cast<double>(B - k_new + 1))
                  - lam_w * grid_abs[old_idx] - eps_prior;
        }
    }
    return d_en;
}

inline void eval_3gemv_line_impl(
    int64_t u, int64_t v, double w_old,
    const double* w_grid, int64_t Ts,
    const double* S_ctx, const double* G_ctx,
    const double* GtS_cpn, const double* Yt_cpn, const double* T_cpn,
    const int64_t* seen, const double* dx_diag,
    const double* A_cache, const double* D_cache, const double* F_static,
    int64_t C, int64_t N, int64_t P, double eps_det,
    double* d_lik_out, double* alphas_out, double* dens_out,
    // Caller-owned scratch buffers (sizes: C*P, C*P, C*P, N, N)
    double* B_arr, double* C_arr, double* E_arr, double* col_v, double* col_v_sq
) {
    const int64_t NN = N * N;
    const int64_t PN = P * N;
    double base_wss = 0.0;

    for (int64_t c = 0; c < C; ++c) {
        const double* Gc = G_ctx + c * NN;
        for (int64_t l = 0; l < N; ++l) {
            const double val = Gc[l * N + v];
            col_v[l] = val;
            col_v_sq[l] = val * val;
        }
        ConstArrMap gv_vec(col_v, N);
        ConstArrMap gv_sq(col_v_sq, N);
        const double* T_c = T_cpn + c * PN;
        const double* GtS_c = GtS_cpn + c * PN;
        const double* Yt_c = Yt_cpn + c * PN;
        const int64_t cp_off = c * P;

        for (int64_t p = 0; p < P; ++p) {
            const int64_t k = seen[p];
            const int64_t cp = cp_off + p;
            const double gkk = Gc[k * N + k];
            const double gam1_0 = dx_diag[cp] / gkk;
            base_wss += gam1_0 * gam1_0 * A_cache[cp] + F_static[cp] - 2.0 * gam1_0 * D_cache[cp];

            ConstArrMap t_row(T_c + p * N, N);
            ConstArrMap gts_row(GtS_c + p * N, N);
            ConstArrMap yt_row(Yt_c + p * N, N);
            B_arr[cp] = (t_row * gv_sq).sum();
            C_arr[cp] = (gts_row * gv_vec).sum();
            E_arr[cp] = (yt_row * gv_vec).sum();
        }
    }

    const double inf = std::numeric_limits<double>::infinity();
    for (int64_t t = 0; t < Ts; ++t) {
        const double dW = w_grid[t] - w_old;
        if (dW == 0.0) {
            d_lik_out[t] = 0.0;
            for (int64_t c = 0; c < C; ++c) {
                alphas_out[t * C + c] = 0.0;
                dens_out[t * C + c] = 1.0;
            }
            continue;
        }
        bool valid = true;
        double wss = 0.0;
        for (int64_t c = 0; c < C; ++c) {
            const double* Gc = G_ctx + c * NN;
            const double dA = S_ctx[c * N + v] * dW;
            const double den = 1.0 - dA * Gc[u * N + v];
            if (den <= eps_det) {
                valid = false;
                break;
            }
            const double alpha = dA / den;
            alphas_out[t * C + c] = alpha;
            dens_out[t * C + c] = den;
            const int64_t cp_off = c * P;
            const double* Gu = Gc + u * N;
            for (int64_t p = 0; p < P; ++p) {
                const int64_t k = seen[p];
                const int64_t cp = cp_off + p;
                const double ak = Gu[k];
                const double gkk_new = Gc[k * N + k] + alpha * ak * Gc[k * N + v];
                if (std::abs(gkk_new) < 1e-10) {
                    valid = false;
                    break;
                }
                const double gam1 = dx_diag[cp] / gkk_new;
                const double gam2 = alpha * ak * gam1;
                wss += gam1 * gam1 * A_cache[cp]
                     + gam2 * gam2 * B_arr[cp]
                     + F_static[cp]
                     + 2.0 * gam1 * gam2 * C_arr[cp]
                     - 2.0 * gam1 * D_cache[cp]
                     - 2.0 * gam2 * E_arr[cp];
            }
            if (!valid) break;
        }
        d_lik_out[t] = valid ? (0.5 * (wss - base_wss)) : inf;
    }
}

inline void apply_rank1_update_impl(
    int64_t u, int64_t v, const double* alpha_vec,
    double* G_ctx, double* GtS_cpn, const double* Yt_cpn, const double* T_cpn,
    const int64_t* seen, double* A_cache, double* D_cache,
    int64_t C, int64_t N, int64_t P,
    double* col_v, double* row_u
) {
    const int64_t NN = N * N;
    const int64_t PN = P * N;

    for (int64_t c = 0; c < C; ++c) {
        const double alpha = alpha_vec[c];
        if (alpha == 0.0) continue;
        double* Gc = G_ctx + c * NN;
        for (int64_t l = 0; l < N; ++l) {
            col_v[l] = Gc[l * N + v];
            row_u[l] = Gc[u * N + l];
        }
        RowMap Gm(Gc, N, N);
        Eigen::Map<const Eigen::VectorXd> cv(col_v, N);
        Eigen::Map<const Eigen::RowVectorXd> ru(row_u, N);
        Gm.noalias() += alpha * (cv * ru);

        double* GtS_c = GtS_cpn + c * PN;
        const double* Yt_c = Yt_cpn + c * PN;
        const double* T_c = T_cpn + c * PN;
        const int64_t cp_off = c * P;
        for (int64_t p = 0; p < P; ++p) {
            const int64_t k = seen[p];
            double ak = 0.0;
            double dk = 0.0;
            double* gts_row = GtS_c + p * N;
            const double* yt_row = Yt_c + p * N;
            const double* t_row = T_c + p * N;
            for (int64_t l = 0; l < N; ++l) {
                const double g_lk = Gc[l * N + k];
                const double gt_lp = t_row[l] * g_lk;
                gts_row[l] = gt_lp;
                ak += gt_lp * g_lk;
                dk += yt_row[l] * g_lk;
            }
            A_cache[cp_off + p] = ak;
            D_cache[cp_off + p] = dk;
        }
    }
}

inline void exact_resync_impl(
    const double* W, const double* S_ctx,
    double* G_ctx, double* GtS_cpn, const double* Yt_cpn, const double* T_cpn,
    const int64_t* seen, double* A_cache, double* D_cache,
    int64_t C, int64_t N, int64_t P
) {
    const int64_t NN = N * N;
    const int64_t PN = P * N;
    ConstRowMap Wm(W, N, N);
    RowMat M(N, N);
    const RowMat I = RowMat::Identity(N, N);

    for (int64_t c = 0; c < C; ++c) {
        ConstArrMap sc(S_ctx + c * N, N);
        M = I;
        for (int64_t i = 0; i < N; ++i) {
            M.row(i) -= sc[i] * Wm.row(i);
        }
        RowMap Gm(G_ctx + c * NN, N, N);
        Gm = M.partialPivLu().inverse();

        const double* Gc = G_ctx + c * NN;
        double* GtS_c = GtS_cpn + c * PN;
        const double* Yt_c = Yt_cpn + c * PN;
        const double* T_c = T_cpn + c * PN;
        const int64_t cp_off = c * P;
        for (int64_t p = 0; p < P; ++p) {
            const int64_t k = seen[p];
            double ak = 0.0;
            double dk = 0.0;
            double* gts_row = GtS_c + p * N;
            const double* yt_row = Yt_c + p * N;
            const double* t_row = T_c + p * N;
            for (int64_t l = 0; l < N; ++l) {
                const double g_lk = Gc[l * N + k];
                const double gt_lp = t_row[l] * g_lk;
                gts_row[l] = gt_lp;
                ak += gt_lp * g_lk;
                dk += yt_row[l] * g_lk;
            }
            A_cache[cp_off + p] = ak;
            D_cache[cp_off + p] = dk;
        }
    }
}

inline double eval_cached_lik_impl(
    const double* G_ctx, const double* A_cache, const double* D_cache,
    const double* F_static, const int64_t* seen, const double* dx_diag,
    int64_t C, int64_t N, int64_t P
) {
    const int64_t NN = N * N;
    double wss = 0.0;
    for (int64_t c = 0; c < C; ++c) {
        const double* Gc = G_ctx + c * NN;
        const int64_t cp_off = c * P;
        for (int64_t p = 0; p < P; ++p) {
            const int64_t k = seen[p];
            const int64_t cp = cp_off + p;
            const double gam1 = dx_diag[cp] / Gc[k * N + k];
            wss += gam1 * gam1 * A_cache[cp] + F_static[cp] - 2.0 * gam1 * D_cache[cp];
        }
    }
    return 0.5 * wss;
}

}  // namespace

extern "C" {

void pt_eval_3gemv_line_cpn(
    int64_t u, int64_t v, double w_old,
    const double* w_grid, int64_t Ts,
    const double* S_ctx, const double* G_ctx,
    const double* GtS_cpn, const double* Yt_cpn, const double* T_cpn,
    const int64_t* seen, const double* dx_diag,
    const double* A_cache, const double* D_cache, const double* F_static,
    int64_t C, int64_t N, int64_t P, double eps_det,
    double* d_lik_out, double* alphas_out, double* dens_out
) {
    std::vector<double> B_arr(C * P), C_arr(C * P), E_arr(C * P), col_v(N), col_v_sq(N);
    eval_3gemv_line_impl(
        u, v, w_old, w_grid, Ts, S_ctx, G_ctx, GtS_cpn, Yt_cpn, T_cpn,
        seen, dx_diag, A_cache, D_cache, F_static, C, N, P, eps_det,
        d_lik_out, alphas_out, dens_out,
        B_arr.data(), C_arr.data(), E_arr.data(), col_v.data(), col_v_sq.data()
    );
}

void pt_apply_rank1_update_cpn(
    int64_t u, int64_t v, const double* alpha_vec,
    double* G_ctx, double* GtS_cpn, const double* Yt_cpn, const double* T_cpn,
    const int64_t* seen, double* A_cache, double* D_cache,
    int64_t C, int64_t N, int64_t P
) {
    std::vector<double> col_v(N), row_u(N);
    apply_rank1_update_impl(
        u, v, alpha_vec, G_ctx, GtS_cpn, Yt_cpn, T_cpn,
        seen, A_cache, D_cache, C, N, P, col_v.data(), row_u.data()
    );
}

int64_t pt_gibbs_move_sbm(
    int64_t u, int64_t v, int64_t old_i, double w_old,
    double d_sbm_add, double d_sbm_rem,
    double* W, int64_t* W_idx, int64_t* counts, int64_t* E_ptr,
    const double* w_grid, const double* grid_abs, const int64_t* grid_sidx,
    int64_t Ts, int64_t zero_idx,
    const double* S_ctx, double* G_ctx,
    double* GtS_cpn, const double* Yt_cpn, const double* T_cpn,
    const int64_t* seen, const double* dx_diag,
    double* A_cache, double* D_cache, const double* F_static,
    int64_t C, int64_t N, int64_t P,
    double beta_r, double lam_w, double lam_edge, double eps_prior, double lam_w_l2,
    double eps_det, const double* prior_unary, double* E_track,
    double u_rand, double* step_amp_out
) {
    // Thread-local reusable scratch buffers (zero heap allocations in steady state)
    thread_local std::vector<double> B_arr, C_arr, E_arr, col_v, col_v_sq, row_u;
    thread_local std::vector<double> d_lik, alphas, dens, enes, d_mdls, d_sbms, d_exts, probs;
    const size_t cp_sz = static_cast<size_t>(C * P);
    const size_t n_sz = static_cast<size_t>(N);
    const size_t ts_sz = static_cast<size_t>(Ts);
    if (B_arr.size() < cp_sz) { B_arr.resize(cp_sz); C_arr.resize(cp_sz); E_arr.resize(cp_sz); }
    if (col_v.size() < n_sz) { col_v.resize(n_sz); col_v_sq.resize(n_sz); row_u.resize(n_sz); }
    if (d_lik.size() < ts_sz) {
        d_lik.resize(ts_sz); enes.resize(ts_sz); d_mdls.resize(ts_sz);
        d_sbms.resize(ts_sz); d_exts.resize(ts_sz); probs.resize(ts_sz);
    }
    if (alphas.size() < ts_sz * static_cast<size_t>(C)) {
        alphas.resize(ts_sz * static_cast<size_t>(C));
        dens.resize(ts_sz * static_cast<size_t>(C));
    }

    eval_3gemv_line_impl(
        u, v, w_old, w_grid, Ts, S_ctx, G_ctx, GtS_cpn, Yt_cpn, T_cpn,
        seen, dx_diag, A_cache, D_cache, F_static, C, N, P, eps_det,
        d_lik.data(), alphas.data(), dens.data(),
        B_arr.data(), C_arr.data(), E_arr.data(), col_v.data(), col_v_sq.data()
    );

    const bool old_nz = (old_i != zero_idx);
    const double* p_vu = prior_unary + (v * N + u) * 3;
    const double p_old = p_vu[grid_sidx[old_i]];
    const int64_t E_cur = E_ptr[0];
    double emin = std::numeric_limits<double>::infinity();

    for (int64_t t = 0; t < Ts; ++t) {
        if (!std::isfinite(d_lik[t])) {
            enes[t] = std::numeric_limits<double>::infinity();
            d_mdls[t] = 0.0; d_sbms[t] = 0.0; d_exts[t] = 0.0;
            continue;
        }
        const double dm = weight_mdl_delta(
            E_cur, counts, grid_abs, Ts, old_i, t, zero_idx,
            lam_w, lam_edge, eps_prior, lam_w_l2
        );
        const bool new_nz = (t != zero_idx);
        const double ds = ((!old_nz) && new_nz) ? d_sbm_add : ((old_nz && (!new_nz)) ? d_sbm_rem : 0.0);
        const double de = p_vu[grid_sidx[t]] - p_old;
        d_mdls[t] = dm;
        d_sbms[t] = ds;
        d_exts[t] = de;
        const double e_t = beta_r * d_lik[t] + dm + ds + de;
        enes[t] = e_t;
        if (e_t < emin) emin = e_t;
    }

    if (!std::isfinite(emin)) {
        *step_amp_out = 1.0;
        return old_i;
    }

    double sum_p = 0.0;
    for (int64_t t = 0; t < Ts; ++t) {
        if (std::isfinite(enes[t])) {
            const double pv = std::exp(-(enes[t] - emin));
            probs[t] = pv;
            sum_p += pv;
        } else {
            probs[t] = 0.0;
        }
    }
    if (sum_p <= 0.0) {
        *step_amp_out = 1.0;
        return old_i;
    }

    const double r = u_rand * sum_p;
    double acc = 0.0;
    int64_t choice = Ts - 1;
    for (int64_t t = 0; t < Ts; ++t) {
        acc += probs[t];
        if (acc >= r) {
            choice = t;
            break;
        }
    }

    double step_amp = 1.0;
    if (choice != old_i) {
        apply_rank1_update_impl(
            u, v, alphas.data() + choice * C,
            G_ctx, GtS_cpn, Yt_cpn, T_cpn, seen, A_cache, D_cache,
            C, N, P, col_v.data(), row_u.data()
        );
        const bool new_nz = (choice != zero_idx);
        if ((!old_nz) && new_nz) {
            E_ptr[0] = E_cur + 1;
            counts[choice] += 1;
        } else if (old_nz && (!new_nz)) {
            E_ptr[0] = E_cur - 1;
            counts[old_i] -= 1;
        } else {
            counts[old_i] -= 1;
            counts[choice] += 1;
        }
        W_idx[v * N + u] = choice;
        W[v * N + u] = w_grid[choice];
        E_track[0] += d_lik[choice];
        E_track[1] += d_mdls[choice];
        E_track[2] += d_sbms[choice];
        E_track[3] += d_exts[choice];
        for (int64_t c = 0; c < C; ++c) {
            const double inv_d = 1.0 / std::abs(dens[choice * C + c]);
            if (inv_d > step_amp) step_amp = inv_d;
        }
    }
    *step_amp_out = step_amp;
    return choice;
}

int64_t pt_sub_sweep_no_sbm(
    double* W, int64_t* W_idx, int64_t* counts, int64_t* E_ptr,
    const double* w_grid, const double* grid_abs, const int64_t* grid_sidx,
    int64_t Ts, int64_t zero_idx,
    const double* S_ctx, double* G_ctx,
    double* GtS_cpn, const double* Yt_cpn, const double* T_cpn,
    const int64_t* seen, const double* dx_diag,
    double* A_cache, double* D_cache, const double* F_static,
    int64_t C, int64_t N, int64_t P,
    double beta_r, double lam_w, double lam_edge, double eps_prior, double lam_w_l2,
    double eps_det, int64_t n_moves,
    const int64_t* edge_pairs, int64_t n_pairs,
    const double* prior_unary, double* E_track,
    uint64_t seed, double* max_amp_out
) {
    thread_local std::vector<double> B_arr, C_arr, E_arr, col_v, col_v_sq, row_u;
    thread_local std::vector<double> d_lik, alphas, dens, enes, d_mdls, d_topos, d_exts, probs;
    const size_t cp_sz = static_cast<size_t>(C * P);
    const size_t n_sz = static_cast<size_t>(N);
    const size_t ts_sz = static_cast<size_t>(Ts);
    if (B_arr.size() < cp_sz) { B_arr.resize(cp_sz); C_arr.resize(cp_sz); E_arr.resize(cp_sz); }
    if (col_v.size() < n_sz) { col_v.resize(n_sz); col_v_sq.resize(n_sz); row_u.resize(n_sz); }
    if (d_lik.size() < ts_sz) {
        d_lik.resize(ts_sz); enes.resize(ts_sz); d_mdls.resize(ts_sz);
        d_topos.resize(ts_sz); d_exts.resize(ts_sz); probs.resize(ts_sz);
    }
    if (alphas.size() < ts_sz * static_cast<size_t>(C)) {
        alphas.resize(ts_sz * static_cast<size_t>(C));
        dens.resize(ts_sz * static_cast<size_t>(C));
    }

    std::mt19937_64 rng(seed);
    std::uniform_int_distribution<int64_t> pick_pair(0, n_pairs - 1);
    std::uniform_real_distribution<double> pick_u(0.0, 1.0);

    int64_t E = E_ptr[0];
    int64_t n_acc = 0;
    double max_amp = 1.0;

    for (int64_t mv = 0; mv < n_moves; ++mv) {
        const int64_t pi = pick_pair(rng);
        const int64_t u = edge_pairs[pi * 2];
        const int64_t v = edge_pairs[pi * 2 + 1];
        const int64_t old_i = W_idx[v * N + u];
        const double w_old = W[v * N + u];
        const bool old_nz = (old_i != zero_idx);
        const double* p_vu = prior_unary + (v * N + u) * 3;
        const double p_old = p_vu[grid_sidx[old_i]];

        eval_3gemv_line_impl(
            u, v, w_old, w_grid, Ts, S_ctx, G_ctx, GtS_cpn, Yt_cpn, T_cpn,
            seen, dx_diag, A_cache, D_cache, F_static, C, N, P, eps_det,
            d_lik.data(), alphas.data(), dens.data(),
            B_arr.data(), C_arr.data(), E_arr.data(), col_v.data(), col_v_sq.data()
        );

        const double dt_add = (!old_nz) ? (std::log(static_cast<double>(n_pairs - E)) - std::log(static_cast<double>(E + 1))) : 0.0;
        const double dt_rem = old_nz ? (std::log(static_cast<double>(E)) - std::log(static_cast<double>(n_pairs - E + 1))) : 0.0;
        double emin = std::numeric_limits<double>::infinity();

        for (int64_t t = 0; t < Ts; ++t) {
            if (!std::isfinite(d_lik[t])) {
                enes[t] = std::numeric_limits<double>::infinity();
                d_mdls[t] = 0.0; d_topos[t] = 0.0; d_exts[t] = 0.0;
                continue;
            }
            const double dm = weight_mdl_delta(
                E, counts, grid_abs, Ts, old_i, t, zero_idx,
                lam_w, lam_edge, eps_prior, lam_w_l2
            );
            const bool new_nz = (t != zero_idx);
            const double dt = ((!old_nz) && new_nz) ? dt_add : ((old_nz && (!new_nz)) ? dt_rem : 0.0);
            const double de = p_vu[grid_sidx[t]] - p_old;
            d_mdls[t] = dm;
            d_topos[t] = dt;
            d_exts[t] = de;
            const double e_t = beta_r * d_lik[t] + dm + dt + de;
            enes[t] = e_t;
            if (e_t < emin) emin = e_t;
        }
        if (!std::isfinite(emin)) continue;

        double sum_p = 0.0;
        for (int64_t t = 0; t < Ts; ++t) {
            if (std::isfinite(enes[t])) {
                const double pv = std::exp(-(enes[t] - emin));
                probs[t] = pv;
                sum_p += pv;
            } else {
                probs[t] = 0.0;
            }
        }
        if (sum_p <= 0.0) continue;

        const double r = pick_u(rng) * sum_p;
        double acc = 0.0;
        int64_t choice = Ts - 1;
        for (int64_t t = 0; t < Ts; ++t) {
            acc += probs[t];
            if (acc >= r) {
                choice = t;
                break;
            }
        }

        if (choice != old_i) {
            apply_rank1_update_impl(
                u, v, alphas.data() + choice * C,
                G_ctx, GtS_cpn, Yt_cpn, T_cpn, seen, A_cache, D_cache,
                C, N, P, col_v.data(), row_u.data()
            );
            const bool new_nz = (choice != zero_idx);
            if ((!old_nz) && new_nz) {
                E += 1; counts[choice] += 1;
            } else if (old_nz && (!new_nz)) {
                E -= 1; counts[old_i] -= 1;
            } else {
                counts[old_i] -= 1; counts[choice] += 1;
            }
            W_idx[v * N + u] = choice;
            W[v * N + u] = w_grid[choice];
            E_track[0] += d_lik[choice];
            E_track[1] += d_mdls[choice];
            E_track[2] += d_topos[choice];
            E_track[3] += d_exts[choice];
            ++n_acc;
            double step_amp = 1.0;
            for (int64_t c = 0; c < C; ++c) {
                const double inv_d = 1.0 / std::abs(dens[choice * C + c]);
                if (inv_d > step_amp) step_amp = inv_d;
            }
            max_amp *= step_amp;
        }
    }

    E_ptr[0] = E;
    *max_amp_out = max_amp;
    return n_acc;
}

int pt_rank2_eval_lik(
    int64_t u1, int64_t v1, int64_t u2, int64_t v2, double w_val,
    const double* S_ctx, const double* G_ctx,
    const double* Yt_cpn, const double* T_cpn,
    const int64_t* seen, const double* dx_diag, const double* F_static,
    int64_t C, int64_t N, int64_t P, double eps_det,
    double* G_tmp, double* A_new, double* D_new,
    double* E_lik_new_out, double* amp_factor_out
) {
    const int64_t NN = N * N;
    const int64_t PN = P * N;
    thread_local std::vector<double> col_v, row_u;
    if (col_v.size() < static_cast<size_t>(N)) {
        col_v.resize(static_cast<size_t>(N));
        row_u.resize(static_cast<size_t>(N));
    }

    double amp1_max = 1.0;
    double amp2_max = 1.0;
    double wss_new = 0.0;

    for (int64_t c = 0; c < C; ++c) {
        const double* Gc = G_ctx + c * NN;
        double* Gt = G_tmp + c * NN;

        // Pole 1: remove (u1 -> v1)
        const double dA1 = S_ctx[c * N + v1] * (-w_val);
        const double den1 = 1.0 - dA1 * Gc[u1 * N + v1];
        if (den1 <= eps_det) return 0;
        const double alpha1 = dA1 / den1;
        amp1_max = std::max(amp1_max, 1.0 / std::abs(den1));

        std::copy(Gc, Gc + NN, Gt);
        for (int64_t l = 0; l < N; ++l) {
            col_v[l] = Gt[l * N + v1];
            row_u[l] = Gt[u1 * N + l];
        }
        RowMap Gm(Gt, N, N);
        Eigen::Map<const Eigen::VectorXd> cv(col_v.data(), N);
        Eigen::Map<const Eigen::RowVectorXd> ru(row_u.data(), N);
        Gm.noalias() += alpha1 * (cv * ru);

        // Pole 2: add (u2 -> v2)
        const double dA2 = S_ctx[c * N + v2] * w_val;
        const double den2 = 1.0 - dA2 * Gt[u2 * N + v2];
        if (den2 <= eps_det) return 0;
        const double alpha2 = dA2 / den2;
        amp2_max = std::max(amp2_max, 1.0 / std::abs(den2));

        for (int64_t l = 0; l < N; ++l) {
            col_v[l] = Gt[l * N + v2];
            row_u[l] = Gt[u2 * N + l];
        }
        Gm.noalias() += alpha2 * (cv * ru);

        const double* Yt_c = Yt_cpn + c * PN;
        const double* T_c = T_cpn + c * PN;
        const int64_t cp_off = c * P;
        for (int64_t p = 0; p < P; ++p) {
            const int64_t k = seen[p];
            const int64_t cp = cp_off + p;
            const double gkk = Gt[k * N + k];
            if (std::abs(gkk) < 1e-10) return 0;
            double ak = 0.0;
            double dk = 0.0;
            const double* t_row = T_c + p * N;
            const double* yt_row = Yt_c + p * N;
            for (int64_t l = 0; l < N; ++l) {
                const double g_lk = Gt[l * N + k];
                ak += t_row[l] * g_lk * g_lk;
                dk += yt_row[l] * g_lk;
            }
            const double gam1 = dx_diag[cp] / gkk;
            wss_new += gam1 * gam1 * ak + F_static[cp] - 2.0 * gam1 * dk;
            A_new[cp] = ak;
            D_new[cp] = dk;
        }
    }
    *E_lik_new_out = 0.5 * wss_new;
    *amp_factor_out = amp1_max * amp2_max;
    return 1;
}

void pt_rank2_commit(
    const double* G_tmp, const double* A_new, const double* D_new,
    const double* T_cpn, const int64_t* seen,
    double* G_ctx, double* GtS_cpn, double* A_cache, double* D_cache,
    int64_t C, int64_t N, int64_t P
) {
    const int64_t NN = N * N;
    const int64_t PN = P * N;
    std::copy(G_tmp, G_tmp + C * NN, G_ctx);
    std::copy(A_new, A_new + C * P, A_cache);
    std::copy(D_new, D_new + C * P, D_cache);
    for (int64_t c = 0; c < C; ++c) {
        const double* Gc = G_ctx + c * NN;
        const double* T_c = T_cpn + c * PN;
        double* GtS_c = GtS_cpn + c * PN;
        for (int64_t p = 0; p < P; ++p) {
            const int64_t k = seen[p];
            const double* t_row = T_c + p * N;
            double* gts_row = GtS_c + p * N;
            for (int64_t l = 0; l < N; ++l) {
                gts_row[l] = t_row[l] * Gc[l * N + k];
            }
        }
    }
}

void pt_exact_resync_cpn(
    const double* W, const double* S_ctx,
    double* G_ctx, double* GtS_cpn, const double* Yt_cpn, const double* T_cpn,
    const int64_t* seen, double* A_cache, double* D_cache,
    int64_t C, int64_t N, int64_t P
) {
    exact_resync_impl(W, S_ctx, G_ctx, GtS_cpn, Yt_cpn, T_cpn, seen, A_cache, D_cache, C, N, P);
}

int pt_freivalds_check_and_resync_cpn(
    const double* W, const double* S_ctx,
    double* G_ctx, double* GtS_cpn, const double* Yt_cpn, const double* T_cpn,
    const int64_t* seen, double* A_cache, double* D_cache,
    int64_t C, int64_t N, int64_t P,
    const double* z_rad, double tol, double* max_res_out
) {
    const int64_t NN = N * N;
    ConstRowMap Wm(W, N, N);
    Eigen::Map<const Eigen::VectorXd> zv(z_rad, N);
    Eigen::VectorXd Gz(N), WGz(N);
    double max_res = 0.0;

    for (int64_t c = 0; c < C; ++c) {
        ConstRowMap Gm(G_ctx + c * NN, N, N);
        Gz.noalias() = Gm * zv;
        WGz.noalias() = Wm * Gz;
        ConstArrMap sc(S_ctx + c * N, N);
        const double res = (Gz.array() - sc * WGz.array() - zv.array()).abs().maxCoeff();
        if (!std::isfinite(res) || res > max_res) {
            max_res = res;
        }
    }
    *max_res_out = max_res;
    if (!std::isfinite(max_res) || max_res > tol) {
        exact_resync_impl(W, S_ctx, G_ctx, GtS_cpn, Yt_cpn, T_cpn, seen, A_cache, D_cache, C, N, P);
        return 1;
    }
    return 0;
}

double pt_eval_cached_lik(
    const double* G_ctx, const double* A_cache, const double* D_cache,
    const double* F_static, const int64_t* seen, const double* dx_diag,
    int64_t C, int64_t N, int64_t P
) {
    return eval_cached_lik_impl(G_ctx, A_cache, D_cache, F_static, seen, dx_diag, C, N, P);
}

}  // extern "C"
