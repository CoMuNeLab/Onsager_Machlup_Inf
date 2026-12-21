"""
Theoretical Subset Benchmark for Virtual Cell v1.

Evaluates on strictly asymmetric, non-reciprocal, non-sign-balanced multi-context
nonlinear steady-state perturbations (NO structural prior hints on held-out unseen targets):
  - Subset A: N = 15 (scale-free asymmetric, C_train = 4, 11 seen + 4 unseen targets)
  - Subset B: N = 30 (modular asymmetric,    C_train = 4, 24 seen + 6 unseen targets)

Compares:
  1. Zero baseline
  2. Context Mean-Shift (seen targets averaged across training contexts; 0 for unseen)
  3. Continuous Adjoint-L1 Linear Response
  4. Nonlinear IFT-MAP (warm-started from Adjoint-L1)
  5. Engine I (SteadyStateBlockState C++ node-local MDL/SBM)
  6. Engine II (3-GEMV Sherman-Morrison Parallel Tempering + quantized MDL + DC-SBM)
  7. Engine II + post-hoc Hurwitz filter + nonlinear IFT importance reweighting

Saves results to results/virtual_cell_v1_benchmark.json.
"""
import json
import os
import sys
import time
import numpy as np
from sklearn.metrics import roc_auc_score, average_precision_score

SCRIPT_DIR = os.path.dirname(os.path.abspath(__file__))
PROJECT_ROOT = os.path.abspath(os.path.join(SCRIPT_DIR, "../.."))
if PROJECT_ROOT not in sys.path:
    sys.path.insert(0, PROJECT_ROOT)

from gene_expr import SteadyStateBlockState
from inference_pipeline.data_generation.perturb_data import generate_asymmetric_perturb_dataset
from inference_pipeline.inference.baselines import (
    predict_zero,
    predict_context_mean_shift,
    fit_adjoint_linear_l1,
    fit_nonlinear_ift_map,
)
from inference_pipeline.inference.pt_sherman_morrison import (
    run_pt_sherman_morrison,
    filter_hurwitz_stable,
    reweight_ensemble_nonlinear_ift,
)
from inference_pipeline.prediction.sde_rollout import predict_ensemble_shifts
from inference_pipeline.prediction.perturbation_metrics import evaluate_perturbation_response


def eval_topology(W_true, W_score):
    mask = ~np.eye(W_true.shape[0], dtype=bool)
    y_true = (W_true[mask] != 0).astype(int)
    y_score = np.abs(W_score[mask])
    if y_true.sum() == 0 or y_true.sum() == y_true.size:
        return {"auroc": np.nan, "auprc": np.nan}
    return {
        "auroc": float(roc_auc_score(y_true, y_score)),
        "auprc": float(average_precision_score(y_true, y_score)),
    }


def run_engine1(ds, n_sweeps=40, seed=42):
    N = ds["N"]
    seen = ds["seen_targets"]
    s_list = ds["Y_train_obs"]
    b_ctx = ds["b_train"]
    tau_ctx = ds["T_train"]
    act_list = []
    for c in range(ds["C_train"]):
        A = np.ones((N, len(seen)), dtype=np.int32)
        for p, k in enumerate(seen):
            A[k, p] = 0
        act_list.append(A)

    state = SteadyStateBlockState(s_list, b_ctx=b_ctx, tau_ctx=tau_ctx, active=act_list)
    state.mcmc_sweep(niter=n_sweeps, beta=1.0)
    # Collect short posterior ensemble
    W_ens = []
    for _ in range(15):
        state.mcmc_sweep(niter=5, beta=1.0)
        g = state.get_graph()
        Wm = np.zeros((N, N))
        for e in g.edges():
            Wm[int(e.target()), int(e.source())] = state.x[e]
        W_ens.append(Wm)
    W_ens = np.array(W_ens)
    return W_ens, (W_ens != 0).mean(axis=0), W_ens.mean(axis=0)


def eval_method(name, Y_pred_all, W_score, ds, extra=None):
    seen = ds["seen_targets"]
    unseen = ds["unseen_targets"]
    Yt = ds["Y_test_true_all"]
    topo = eval_topology(ds["W_true"], W_score) if W_score is not None else {"auroc": np.nan, "auprc": np.nan}
    m_seen = evaluate_perturbation_response(Yt[:, seen], Y_pred_all[:, seen], seen_targets=seen, W_true=ds["W_true"])
    m_unseen = evaluate_perturbation_response(Yt[:, unseen], Y_pred_all[:, unseen], seen_targets=unseen, W_true=ds["W_true"])
    rec = {
        "method": name,
        "auroc": topo["auroc"],
        "auprc": topo["auprc"],
        "seen_skill": m_seen["skill"],
        "seen_direct_skill": m_seen.get("direct_skill", np.nan),
        "seen_indirect_skill": m_seen.get("indirect_skill", np.nan),
        "seen_pds": m_seen["pds"],
        "seen_dir_fid": m_seen["direction_fidelity"],
        "unseen_skill": m_unseen["skill"],
        "unseen_pds": m_unseen["pds"],
    }
    if extra:
        rec.update(extra)
    return rec


def run_subset(label, **ds_kwargs):
    print(f"\n{'=' * 78}")
    print(f"Benchmark {label}")
    print(f"{'=' * 78}")
    ds = generate_asymmetric_perturb_dataset(**ds_kwargs)
    N = ds["N"]
    seen = ds["seen_targets"]
    unseen = ds["unseen_targets"]
    all_t = np.arange(N)
    print(f"N={N}, E={ds['n_edges']}, reciprocity={ds['reciprocity']:.3f}, seen={len(seen)}, unseen={len(unseen)}, C_train={ds['C_train']}")

    rows = []

    # 1. Zero
    rows.append(eval_method("Zero", predict_zero(N, N), None, ds))

    # 2. Context Mean-Shift
    Y_ms_all = np.zeros((N, N))
    Y_ms_all[:, seen] = predict_context_mean_shift(ds["Y_train_obs"])
    rows.append(eval_method("MeanShift", Y_ms_all, None, ds))

    # 3. Continuous Adjoint-L1 Linear Response
    t0 = time.time()
    W_adj, _ = fit_adjoint_linear_l1(
        ds["s_train"], ds["Y_train_obs"], ds["T_train"], seen, ds["dx_diag_train"],
        l1_reg=2.0, l2_reg=0.1, W_max=3.5, max_iter=200,
    )
    dt_adj = time.time() - t0
    Y_adj = predict_ensemble_shifts(W_adj, ds["b_test_eff"], all_t, ds["eta_test_all"], mode="nonlinear_fp", eps_b=ds["eps_b"]).mean(axis=0)
    rows.append(eval_method("Adjoint_L1", Y_adj, W_adj, ds, {"time_s": dt_adj}))

    # 4. Nonlinear IFT-MAP
    t0 = time.time()
    W_ift, _ = fit_nonlinear_ift_map(
        ds["b_train"], ds["Y_train_obs"], ds["T_train"], seen, ds["eta_train"],
        W_init=W_adj, l1_reg=2.0, l2_reg=0.1, W_max=3.5, max_iter=80, eps_b=ds["eps_b"],
    )
    dt_ift = time.time() - t0
    Y_ift = predict_ensemble_shifts(W_ift, ds["b_test_eff"], all_t, ds["eta_test_all"], mode="nonlinear_fp", eps_b=ds["eps_b"]).mean(axis=0)
    rows.append(eval_method("Nonlinear_IFT", Y_ift, W_ift, ds, {"time_s": dt_ift}))

    # 5. Engine I (C++ SteadyStateBlockState)
    t0 = time.time()
    W_e1_ens, ep_e1, _ = run_engine1(ds, n_sweeps=35 if N <= 15 else 25, seed=ds_kwargs.get("seed", 42))
    dt_e1 = time.time() - t0
    W_e1_filt = filter_hurwitz_stable(W_e1_ens, ds["s_train"], max_real_eig=0.95)
    Y_e1 = predict_ensemble_shifts(W_e1_filt, ds["b_test_eff"], all_t, ds["eta_test_all"], mode="nonlinear_fp", eps_b=ds["eps_b"]).mean(axis=0)
    rows.append(eval_method("EngineI_SS", Y_e1, ep_e1, ds, {"time_s": dt_e1}))

    # 6. Engine II (3-GEMV Sherman-Morrison Parallel Tempering + MDL + DC-SBM)
    w_grid = np.array([-3.0, -2.0, -1.5, -1.0, -0.5, 0.0, 0.5, 1.0, 1.5, 2.0, 3.0])
    n_sw = 60 if N <= 15 else 40
    burn = 20 if N <= 15 else 15
    mps = 120 if N <= 15 else 180
    t0 = time.time()
    res_e2 = run_pt_sherman_morrison(
        ds["s_train"], ds["Y_train_obs"], ds["T_train"], seen, ds["dx_diag_train"],
        w_grid=w_grid, n_replicas=8, beta_min=0.02,
        n_sweeps=n_sw, burn_in=burn, moves_per_sweep=mps,
        lam_w=0.4, eps_prior=1.0, use_sbm=True, sbm_interval=5,
        W_inits=[W_adj, W_ift, np.zeros((N, N))], n_chains=2, seed=ds_kwargs.get("seed", 42),
    )
    dt_e2 = time.time() - t0
    W_e2_ens = filter_hurwitz_stable(res_e2["W_ensemble"], ds["s_train"], max_real_eig=0.95)
    # Thin to at most 40 draws for fast nonlinear rollout
    idx_thin = np.linspace(0, len(W_e2_ens) - 1, min(40, len(W_e2_ens)), dtype=int)
    W_e2_sub = W_e2_ens[idx_thin]
    shifts_e2 = predict_ensemble_shifts(W_e2_sub, ds["b_test_eff"], all_t, ds["eta_test_all"], mode="nonlinear_fp", eps_b=ds["eps_b"])
    Y_e2 = shifts_e2.mean(axis=0)
    rows.append(eval_method("EngineII_PT", Y_e2, res_e2["edge_prob"], ds, {"time_s": dt_e2}))

    # 7. Engine II + IFT nonlinear importance reweighting
    iw = reweight_ensemble_nonlinear_ift(
        W_e2_sub, ds["b_train"], ds["Y_train_obs"], ds["T_train"], seen,
        ds["eta_train"], ds["s_train"], ds["dx_diag_train"], eps_b=ds["eps_b"], temper=0.5,
    )
    Y_e2_iw = np.tensordot(iw, shifts_e2, axes=([0], [0]))
    ess_iw = float(1.0 / np.sum(iw * iw))
    rows.append(eval_method("EngineII_PT+IFT", Y_e2_iw, res_e2["edge_prob"], ds, {"ess_iw": ess_iw}))

    print(f"\n{'Method':<16} {'AUROC':>6} {'AUPRC':>6} {'SeenSk':>7} {'DirSk':>7} {'IndSk':>7} {'PDS':>6} {'DirFid':>6} {'UnsSk':>7} {'Time(s)':>7}")
    print("-" * 85)
    for r in rows:
        def fmt(v):
            return "  nan " if (v is None or np.isnan(v)) else f"{v:6.3f}"
        tstr = f"{r['time_s']:7.2f}" if "time_s" in r else "      -"
        print(
            f"{r['method']:<16} {fmt(r['auroc'])} {fmt(r['auprc'])} "
            f"{r['seen_skill']:7.3f} {fmt(r['seen_direct_skill'])} {fmt(r['seen_indirect_skill'])} "
            f"{fmt(r['seen_pds'])} {fmt(r['seen_dir_fid'])} {r['unseen_skill']:7.3f} {tstr}"
        )
    print("\nEngine II Diagnostics:")
    print(f"  Energy  : max_rhat={res_e2['diagnostics']['energy']['max_rhat']:.3f}, min_bulk_ess={res_e2['diagnostics']['energy']['min_bulk_ess']:.1f}")
    print(f"  Weights : med_rhat={res_e2['diagnostics']['weights']['median_rhat']:.3f}, max_rhat={res_e2['diagnostics']['weights']['max_rhat']:.3f}, med_bulk_ess={res_e2['diagnostics']['weights']['median_bulk_ess']:.1f}")
    print(f"  PT swaps: {[round(s, 2) for s in res_e2['diagnostics']['swap_rates']]}")
    print(f"  Resyncs : {res_e2['diagnostics']['total_resyncs']}, IFT IW ESS={ess_iw:.1f}/{len(W_e2_sub)}")

    return {
        "label": label,
        "meta": {"N": N, "E": ds["n_edges"], "reciprocity": ds["reciprocity"], "seen": len(seen), "unseen": len(unseen)},
        "results": rows,
        "engine2_diagnostics": res_e2["diagnostics"],
        "ift_iw_ess": ess_iw,
    }


def main():
    out = {}
    out["subset_A_N15_sf"] = run_subset(
        "Subset A: N=15 Asymmetric Scale-Free (Nonlinear CIR-SDE, Unseen Context)",
        N=15, C_train=4, n_seen=11, topology="scale_free", avg_deg=2.2,
        weight_values=(1.0, 1.5, 2.0), feedback_prob=0.10,
        n_cells=100, D_state=0.005, obs_noise=0.008, use_sde_cells=True, seed=42,
    )
    out["subset_B_N30_mod"] = run_subset(
        "Subset B: N=30 Asymmetric Modular (Nonlinear Fixed Point + Noise, Unseen Context)",
        N=30, C_train=4, n_seen=24, topology="modular", avg_deg=2.2,
        weight_values=(1.0, 1.5, 2.0), feedback_prob=0.10,
        n_cells=100, D_state=0.005, obs_noise=0.008, use_sde_cells=False, seed=108,
    )
    os.makedirs(os.path.join(PROJECT_ROOT, "results"), exist_ok=True)
    out_path = os.path.join(PROJECT_ROOT, "results/virtual_cell_v1_benchmark.json")
    with open(out_path, "w") as f:
        json.dump(out, f, indent=2)
    print(f"\nSaved benchmark JSON to {out_path}")


if __name__ == "__main__":
    main()
