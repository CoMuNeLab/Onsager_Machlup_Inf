"""
Real Multi-Context Perturb-seq Validation on Replogle et al. (2022, Cell):
K562 essential vs. RPE1 essential (N=50 shared high-impact regulators).

Benchmark design:
  - 4-fold cross-cell-line target transfer CV in BOTH directions:
      * K562 -> RPE1: train on all 50 K562 + 75% RPE1 targets; predict held-out 25% in RPE1
      * RPE1 -> K562: train on all 50 RPE1 + 75% K562 targets; predict held-out 25% in K562
  - Strict zero-leakage masking: T_tgt[:, held_out] = 0.0 and Y_tgt[:, held_out] = 0.0.
  - Compares Zero, CrossContext_Copy, Adjoint_L1, Nonlinear_IFT,
    EngineII_PT_v4 (DC-SBM, C++/Eigen3), and EngineII_PT_v4_ER (ER prior, C++/Eigen3).
  - Also fits the full 2-context (all 50 K562 + all 50 RPE1) network to report
    the top 15 highest-probability directed gene-gene interactions.

Saves full results to results/replogle_k562_rpe1_v4.json.
"""
import os

os.environ.setdefault("OMP_NUM_THREADS", "1")
os.environ.setdefault("OPENBLAS_NUM_THREADS", "1")
os.environ.setdefault("MKL_NUM_THREADS", "1")
os.environ.setdefault("NUMBA_NUM_THREADS", "1")

import json
import sys
import time
import numpy as np

SCRIPT_DIR = os.path.dirname(os.path.abspath(__file__))
PROJECT_ROOT = os.path.abspath(os.path.join(SCRIPT_DIR, "../.."))
if PROJECT_ROOT not in sys.path:
    sys.path.insert(0, PROJECT_ROOT)

from inference_pipeline.data_generation.anndata_loader import load_replogle_pseudobulk_pair
from inference_pipeline.inference.baselines import (
    fit_adjoint_linear_l1,
    fit_nonlinear_ift_map,
)
from inference_pipeline.inference.pt_sherman_morrison import (
    run_pt_sherman_morrison,
    filter_hurwitz_stable,
)
from inference_pipeline.prediction.sde_rollout import predict_ensemble_shifts
from inference_pipeline.prediction.perturbation_metrics import evaluate_perturbation_response


W_GRID_25 = np.linspace(-3.0, 3.0, 25, dtype=np.float64)


def _eval_fold_pred(Y_true_ho, Y_pred_ho, ho_targets, Y_ens_ho=None):
    m = evaluate_perturbation_response(Y_true_ho, Y_pred_ho, seen_targets=ho_targets, W_true=None)
    out = {
        "skill": m["skill"],
        "sse": m["sse"],
        "sst": m["sst"],
        "rmse": m["rmse"],
        "pearson": m["pearson"],
        "spearman": m["spearman"],
        "pds": m["pds"],
        "mean_cosine": m["mean_cosine"],
        "direction_fidelity": m["direction_fidelity"],
        "ci95_coverage": float("nan"),
    }
    if Y_ens_ho is not None and Y_ens_ho.shape[0] >= 4:
        N = Y_true_ho.shape[0]
        mask = np.arange(N)[:, None] != ho_targets[None, :]
        lo = np.percentile(Y_ens_ho, 2.5, axis=0)
        hi = np.percentile(Y_ens_ho, 97.5, axis=0)
        cov = (Y_true_ho >= lo) & (Y_true_ho <= hi)
        out["ci95_coverage"] = float(np.mean(cov[mask]))
    return out


def _balanced_subsample(chains_arr, s_list, per_chain=20):
    picked = []
    for ch in range(chains_arr.shape[0]):
        st = filter_hurwitz_stable(chains_arr[ch], s_list, max_real_eig=0.95)
        idx = np.linspace(0, len(st) - 1, min(per_chain, len(st)), dtype=int)
        picked.append(st[idx])
    return np.concatenate(picked, axis=0)


def _run_pt_fold(
    s_list, Y_train, T_train, seen, dx_list, W_adj, W_ift,
    b_tgt_eff, eta_tgt, ho_targets, use_sbm=True, seed=42,
):
    N = s_list[0].shape[0]
    res = run_pt_sherman_morrison(
        s_list, Y_train, T_train, seen, dx_list,
        w_grid=W_GRID_25, n_replicas=24, beta_min=None,
        adapt_betas=True, adapt_interval=None,
        n_sweeps=160, burn_in=80, moves_per_sweep=250,
        swaps_per_sweep=4, rank2_swaps_per_sweep=12,
        lam_w=0.35, eps_prior=1.0, lam_w_l2=0.15,
        use_sbm=use_sbm, sbm_interval=5,
        W_inits=[W_ift, W_adj, np.zeros((N, N))],
        noise_scale_mode="empirical_bayes",
        backend="cpp",
        n_chains=2, seed=seed,
    )
    W_sub = _balanced_subsample(res["chains"], s_list, per_chain=20)
    Y_ens_ho = predict_ensemble_shifts(
        W_sub, b_tgt_eff, ho_targets, eta_tgt[ho_targets],
        mode="nonlinear_fp", eps_b=0.05,
    )
    Y_mean_ho = Y_ens_ho.mean(axis=0)
    return Y_mean_ho, Y_ens_ho, res


def _summarize_direction(label, method_recs, diag_map):
    print(f"\n{'=' * 114}")
    print(f"Replogle 2022 Cross-Cell-Line Transfer: {label} (4-fold target CV, N=50)")
    print(f"{'=' * 114}")
    print(f"{'Method':<20} {'Skill':>9} {'PoolSk':>8} {'RMSE':>8} {'Pearson':>9} {'Spearman':>9} {'PDS':>9} {'DirFid':>8} {'CI95':>7}")
    print("-" * 114)
    for m, recs in method_recs.items():
        def ms(k):
            v = [r[k] for r in recs if r.get(k) is not None and np.isfinite(r[k])]
            return f"{np.mean(v):6.3f}±{np.std(v):.2f}" if v else "    -    "
        sse = sum(r["sse"] for r in recs if np.isfinite(r.get("sse", np.nan)))
        sst = sum(r["sst"] for r in recs if np.isfinite(r.get("sst", np.nan)))
        psk = f"{1.0 - sse / sst:7.3f}" if sst > 1e-18 else "   -   "
        rm = np.mean([r["rmse"] for r in recs if np.isfinite(r["rmse"])])
        ci_v = [r["ci95_coverage"] for r in recs if np.isfinite(r.get("ci95_coverage", np.nan))]
        ci_s = f"{np.mean(ci_v):6.3f}" if ci_v else "   -  "
        df_v = [r["direction_fidelity"] for r in recs if np.isfinite(r.get("direction_fidelity", np.nan))]
        df_s = f"{np.mean(df_v):6.3f}" if df_v else "   -  "
        print(f"{m:<20} {ms('skill'):>9} {psk:>8} {rm:8.4f} {ms('pearson'):>9} {ms('spearman'):>9} {ms('pds'):>9} {df_s:>8} {ci_s:>7}")
    for m, dl in diag_map.items():
        rh = [d["energy"]["max_rhat"] for d in dl if np.isfinite(d["energy"]["max_rhat"])]
        msw = [d["min_swap_rate"] for d in dl if np.isfinite(d["min_swap_rate"])]
        asw = [d["mean_swap_rate"] for d in dl if np.isfinite(d["mean_swap_rate"])]
        rt = [d["round_trips"] for d in dl]
        pas = sum(1 for x in rh if x <= 1.05)
        print(f"  [{m}] E-Rhat={np.mean(rh):.3f} (pass<=1.05: {pas}/{len(rh)}), swap={np.mean(asw):.2f} (min={np.mean(msw):.2f}), rt={np.mean(rt):.1f}")


def main():
    t0 = time.time()
    k_path = os.path.join(PROJECT_ROOT, "data/replogle_2022/K562_essential_raw_bulk_01.h5ad")
    r_path = os.path.join(PROJECT_ROOT, "data/replogle_2022/rpe1_raw_bulk_01.h5ad")
    data = load_replogle_pseudobulk_pair(
        k_path, r_path, n_genes=50, min_knockdown=0.50, min_cells=30,
    )
    N = data["N"]
    seen = np.arange(N, dtype=np.int64)
    gene_names = data["gene_names"]
    off = ~np.eye(N, dtype=bool)
    b_corr = float(np.corrcoef(data["b_list"][0], data["b_list"][1])[0, 1])
    y_corr = float(np.corrcoef(data["Y_list"][0][off], data["Y_list"][1][off])[0, 1])
    print(f"Loaded Replogle 2022 pair: N={N}, ctrl_guides={data['ctrl_n_guides']}, scale={data['scale']:.3f}")
    print(f"  Lineage baseline corr(b_K562, b_RPE1) = {b_corr:.3f} | Cross-context shift corr(Y_K562, Y_RPE1) = {y_corr:.3f}")

    # Deterministic 4-fold target split
    rng = np.random.default_rng(42)
    perm = rng.permutation(N)
    folds = np.array_split(perm, 4)

    method_names = ["Zero", "CrossContext_Copy", "Adjoint_L1", "Nonlinear_IFT", "EngineII_PT_v4", "EngineII_PT_v4_ER"]
    results = {
        "metadata": {
            "N": N,
            "contexts": data["contexts"],
            "gene_names": gene_names,
            "ctrl_n_guides": data["ctrl_n_guides"],
            "scale": data["scale"],
            "lineage_b_corr": b_corr,
            "cross_context_y_corr": y_corr,
        },
        "directions": {},
        "full_fit": {},
    }

    for src_idx, tgt_idx in ((0, 1), (1, 0)):
        dir_name = f"{data['contexts'][src_idx]}_to_{data['contexts'][tgt_idx]}"
        m_recs = {m: [] for m in method_names}
        diags = {"EngineII_PT_v4": [], "EngineII_PT_v4_ER": []}

        for fi, ho in enumerate(folds):
            ho_targets = np.sort(ho).astype(np.int64)
            Y_train = [data["Y_list"][0].copy(), data["Y_list"][1].copy()]
            T_train = [data["T_list"][0].copy(), data["T_list"][1].copy()]
            # Strictly zero out held-out perturbation columns in the target context
            Y_train[tgt_idx][:, ho_targets] = 0.0
            T_train[tgt_idx][:, ho_targets] = 0.0

            Y_true_ho = data["Y_list"][tgt_idx][:, ho_targets]
            Y_copy_ho = data["Y_list"][src_idx][:, ho_targets]
            b_tgt_eff = np.clip(data["b_list"][tgt_idx], data["eps_b"], 1.0 - data["eps_b"])
            eta_tgt = data["eta_list"][tgt_idx]

            m_recs["Zero"].append(_eval_fold_pred(Y_true_ho, np.zeros_like(Y_true_ho), ho_targets))
            m_recs["CrossContext_Copy"].append(_eval_fold_pred(Y_true_ho, Y_copy_ho, ho_targets))

            W_adj, _ = fit_adjoint_linear_l1(
                data["s_list"], Y_train, T_train, seen, data["dx_diag_list"],
                l1_reg=2.0, l2_reg=0.2, W_max=3.2, max_iter=180,
            )
            W_ift, _ = fit_nonlinear_ift_map(
                data["b_list"], Y_train, T_train, seen, data["eta_list"],
                W_init=W_adj, l1_reg=2.0, l2_reg=0.2, W_max=3.2, max_iter=60, eps_b=data["eps_b"],
            )
            Y_adj_ho = predict_ensemble_shifts(W_adj, b_tgt_eff, ho_targets, eta_tgt[ho_targets], mode="nonlinear_fp", eps_b=data["eps_b"]).mean(axis=0)
            Y_ift_ho = predict_ensemble_shifts(W_ift, b_tgt_eff, ho_targets, eta_tgt[ho_targets], mode="nonlinear_fp", eps_b=data["eps_b"]).mean(axis=0)
            m_recs["Adjoint_L1"].append(_eval_fold_pred(Y_true_ho, Y_adj_ho, ho_targets))
            m_recs["Nonlinear_IFT"].append(_eval_fold_pred(Y_true_ho, Y_ift_ho, ho_targets))

            f_seed = 42 + 100 * tgt_idx + 17 * fi
            Y_sbm_ho, Y_sbm_ens, res_sbm = _run_pt_fold(
                data["s_list"], Y_train, T_train, seen, data["dx_diag_list"],
                W_adj, W_ift, b_tgt_eff, eta_tgt, ho_targets, use_sbm=True, seed=f_seed,
            )
            m_recs["EngineII_PT_v4"].append(_eval_fold_pred(Y_true_ho, Y_sbm_ho, ho_targets, Y_sbm_ens))
            diags["EngineII_PT_v4"].append(res_sbm["diagnostics"])

            Y_er_ho, Y_er_ens, res_er = _run_pt_fold(
                data["s_list"], Y_train, T_train, seen, data["dx_diag_list"],
                W_adj, W_ift, b_tgt_eff, eta_tgt, ho_targets, use_sbm=False, seed=f_seed + 1,
            )
            m_recs["EngineII_PT_v4_ER"].append(_eval_fold_pred(Y_true_ho, Y_er_ho, ho_targets, Y_er_ens))
            diags["EngineII_PT_v4_ER"].append(res_er["diagnostics"])

            print(
                f"  [{dir_name} fold {fi+1}/4] "
                f"Copy sk={m_recs['CrossContext_Copy'][-1]['skill']:.3f} | "
                f"IFT sk={m_recs['Nonlinear_IFT'][-1]['skill']:.3f} | "
                f"PT_SBM sk={m_recs['EngineII_PT_v4'][-1]['skill']:.3f} (Rhat={res_sbm['diagnostics']['energy']['max_rhat']:.2f}) | "
                f"PT_ER sk={m_recs['EngineII_PT_v4_ER'][-1]['skill']:.3f} (Rhat={res_er['diagnostics']['energy']['max_rhat']:.2f})",
                flush=True,
            )

        _summarize_direction(dir_name, m_recs, diags)
        results["directions"][dir_name] = {"methods": m_recs, "diagnostics": diags}

    # Full 2-context fit (all 50 K562 + all 50 RPE1) to inspect top inferred directed edges
    print("\nRunning full 2-context fit (50 K562 + 50 RPE1) to extract high-confidence directed edges...", flush=True)
    W_adj_f, _ = fit_adjoint_linear_l1(
        data["s_list"], data["Y_list"], data["T_list"], seen, data["dx_diag_list"],
        l1_reg=2.0, l2_reg=0.2, W_max=3.2, max_iter=200,
    )
    W_ift_f, _ = fit_nonlinear_ift_map(
        data["b_list"], data["Y_list"], data["T_list"], seen, data["eta_list"],
        W_init=W_adj_f, l1_reg=2.0, l2_reg=0.2, W_max=3.2, max_iter=80, eps_b=data["eps_b"],
    )
    res_full = run_pt_sherman_morrison(
        data["s_list"], data["Y_list"], data["T_list"], seen, data["dx_diag_list"],
        w_grid=W_GRID_25, n_replicas=28, beta_min=None,
        adapt_betas=True, adapt_interval=None,
        n_sweeps=200, burn_in=100, moves_per_sweep=250,
        swaps_per_sweep=4, rank2_swaps_per_sweep=15,
        lam_w=0.35, eps_prior=1.0, lam_w_l2=0.15,
        use_sbm=True, sbm_interval=5,
        W_inits=[W_ift_f, W_adj_f, np.zeros((N, N))],
        noise_scale_mode="empirical_bayes",
        backend="cpp",
        n_chains=2, seed=2026,
    )
    ep = res_full["edge_prob"]
    wm = res_full["W_mean"]
    edges = []
    for tgt in range(N):
        for src in range(N):
            if tgt != src and ep[tgt, src] > 0.0:
                edges.append({
                    "source": gene_names[src],
                    "target": gene_names[tgt],
                    "edge_prob": float(ep[tgt, src]),
                    "w_mean": float(wm[tgt, src]),
                })
    edges.sort(key=lambda x: (-x["edge_prob"], -abs(x["w_mean"])))
    n_ge_08 = sum(1 for e in edges if e["edge_prob"] >= 0.8)
    print(f"Full fit complete: noise_scale={res_full['noise_scale']:.4f}, beta_min={res_full['beta_min']:.2e}, E-Rhat={res_full['diagnostics']['energy']['max_rhat']:.3f}, edges(p>=0.8)={n_ge_08}")
    print("Top 15 inferred directed edges (source -> target):")
    for e in edges[:15]:
        print(f"  {e['source']:>8s} -> {e['target']:<8s}  p={e['edge_prob']:.3f}  w_mean={e['w_mean']:+.3f}")

    results["full_fit"] = {
        "noise_scale": res_full["noise_scale"],
        "beta_min": res_full["beta_min"],
        "diagnostics": res_full["diagnostics"],
        "n_edges_ge_08": int(n_ge_08),
        "top_edges": edges[:30],
    }
    elapsed = time.time() - t0
    results["total_elapsed_s"] = elapsed
    os.makedirs(os.path.join(PROJECT_ROOT, "results"), exist_ok=True)
    out_path = os.path.join(PROJECT_ROOT, "results/replogle_k562_rpe1_v4.json")
    with open(out_path, "w") as f:
        json.dump(results, f, indent=2)
    print(f"\nCompleted Replogle 2022 K562 vs RPE1 benchmark in {elapsed:.1f}s -> {out_path}")


if __name__ == "__main__":
    main()
