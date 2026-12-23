"""
Decomposed Latent-Pathway + Sparse Mechanistic Bayesian Inference Benchmark
on Real Replogle et al. (2022, Cell) K562 vs. RPE1 Perturb-seq (N=50).

Model:
  Y^(c)_{i,k} = mu_i^(c) + u_i^(c)^T v_k + dx_mech_{i,k}(W; s_eff^(c), dx_kk^(c)) + eps

Compares 9 methods across 4-fold cross-cell-line target transfer CV (both directions):
  1. Zero
  2. ContextStressMean (mu_tgt only)
  3. CrossContext_Copy (raw source shift copy)
  4. CrossContext_Decomp (mu_tgt + (g_tgt/g_src) * Y_res_src)
  5. LatentRank3_Only (mu_tgt + L_tgt)
  6. Latent + Adjoint_L1
  7. Latent + Nonlinear_IFT
  8. Latent + EngineII_PT_v4 (DC-SBM, C++/Eigen3)
  9. Latent + EngineII_PT_v4_ER (ER prior, C++/Eigen3)

Also runs a full 2-context decomposed fit to report top 20 directed edges and
Fisher-exact biological complex co-membership enrichment.

Saves results to results/replogle_k562_rpe1_decomposed_v4.json.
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
from scipy.stats import fisher_exact

SCRIPT_DIR = os.path.dirname(os.path.abspath(__file__))
PROJECT_ROOT = os.path.abspath(os.path.join(SCRIPT_DIR, "../.."))
if PROJECT_ROOT not in sys.path:
    sys.path.insert(0, PROJECT_ROOT)

from inference_pipeline.data_generation.anndata_loader import load_replogle_pseudobulk_pair
from inference_pipeline.inference.latent_decomp import fit_latent_pathway_decomposition
from inference_pipeline.inference.baselines import (
    fit_adjoint_linear_l1,
    fit_nonlinear_ift_map,
)
from inference_pipeline.inference.pt_sherman_morrison import (
    run_pt_sherman_morrison,
    filter_hurwitz_stable,
)
from inference_pipeline.prediction.perturbation_metrics import evaluate_perturbation_response


W_GRID_17 = np.linspace(-2.0, 2.0, 17, dtype=np.float64)


def _assign_complex(gene):
    g = gene.upper()
    if g.startswith("PSM"):
        return "Proteasome"
    if g.startswith(("RPL", "RPS")):
        return "Ribosome"
    if g.startswith("EIF"):
        return "Translation_eIF"
    if g.endswith("ARS") and len(g) >= 4:
        return "tRNA_Synthetase"
    if g.startswith(("PRPF", "SNRNP", "SF3", "U2AF", "LSM", "DHX")) or g in {
        "SLU7", "CDC5L", "RBM25", "BUD31", "AQR", "CWC22", "EFTUD2", "SNRPD1", "SNRPD2", "SNRPE", "SNRPG", "SART1", "XAB2"
    }:
        return "Spliceosome"
    if g.startswith(("POLR", "MED", "SUPT", "INTS", "TAF")) or g in {"RTF1", "CNOT1", "CTR9", "PAF1", "WDR5", "MYC"}:
        return "Transcription_Chromatin"
    return "Other"


def _complex_enrichment(gene_names, edges_top):
    N = len(gene_names)
    cats = [_assign_complex(g) for g in gene_names]
    # Total ordered off-diagonal pairs and same-complex pairs (excluding "Other")
    tot_pairs = N * (N - 1)
    tot_same = 0
    for i in range(N):
        for j in range(N):
            if i != j and cats[i] != "Other" and cats[i] == cats[j]:
                tot_same += 1
    top_k = len(edges_top)
    sym_to_idx = {g: i for i, g in enumerate(gene_names)}
    top_same = 0
    for e in edges_top:
        si = sym_to_idx[e["source"]]
        ti = sym_to_idx[e["target"]]
        if cats[si] != "Other" and cats[si] == cats[ti]:
            top_same += 1
    a = top_same
    b = top_k - top_same
    c = tot_same - top_same
    d = (tot_pairs - top_k) - c
    odds, pval = fisher_exact([[a, b], [c, d]], alternative="greater")
    return {
        "top_k": int(top_k),
        "top_same_complex": int(top_same),
        "background_same_complex": int(tot_same),
        "total_directed_pairs": int(tot_pairs),
        "expected_same": float(top_k * tot_same / max(1, tot_pairs)),
        "odds_ratio": float(odds) if np.isfinite(odds) else None,
        "fisher_p_greater": float(pval),
    }


def _linear_resp_batch(W_ens, s_vec, dx_diag, ho_targets):
    """Exact linear-response operator dx_hat_{ik} = dx_kk * G_ik(s, W) / G_kk(s, W)."""
    W_arr = np.asarray(W_ens, dtype=np.float64)
    if W_arr.ndim == 2:
        W_arr = W_arr[None, :, :]
    S, N, _ = W_arr.shape
    I_N = np.eye(N, dtype=np.float64)
    P = len(ho_targets)
    out = np.zeros((S, N, P), dtype=np.float64)
    for m in range(S):
        try:
            G = np.linalg.inv(I_N - s_vec[:, None] * W_arr[m])
        except np.linalg.LinAlgError:
            continue
        for p, k in enumerate(ho_targets):
            gkk = G[k, k]
            if abs(gkk) > 1e-8:
                out[m, :, p] = dx_diag[k] * (G[:, k] / gkk)
    return out


def _eval_fold_pred(Y_true_ho, Y_pred_ho, ho_targets, Y_ens_ho=None, pred_var_ho=None):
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
        "ci95_epistemic": float("nan"),
        "ci95_predictive": float("nan"),
    }
    if Y_ens_ho is not None and Y_ens_ho.shape[0] >= 4:
        N = Y_true_ho.shape[0]
        mask = np.arange(N)[:, None] != ho_targets[None, :]
        lo = np.percentile(Y_ens_ho, 2.5, axis=0)
        hi = np.percentile(Y_ens_ho, 97.5, axis=0)
        out["ci95_epistemic"] = float(np.mean(((Y_true_ho >= lo) & (Y_true_ho <= hi))[mask]))
        if pred_var_ho is not None:
            mean_p = Y_ens_ho.mean(axis=0)
            var_ep = Y_ens_ho.var(axis=0, ddof=1)
            sd_tot = np.sqrt(np.maximum(var_ep + pred_var_ho, 1e-12))
            lo_p = mean_p - 1.96 * sd_tot
            hi_p = mean_p + 1.96 * sd_tot
            out["ci95_predictive"] = float(np.mean(((Y_true_ho >= lo_p) & (Y_true_ho <= hi_p))[mask]))
    return out


def _balanced_subsample(chains_arr, s_eff_list, per_chain=20):
    picked = []
    for ch in range(chains_arr.shape[0]):
        st = filter_hurwitz_stable(chains_arr[ch], s_eff_list, max_real_eig=0.75)
        idx = np.linspace(0, len(st) - 1, min(per_chain, len(st)), dtype=int)
        picked.append(st[idx])
    return np.concatenate(picked, axis=0)


def _compute_mismatch_pred_var(decomp, tgt_idx, ho_targets, noise_scale):
    """Per-entry posterior predictive noise variance calibrated on training residuals only."""
    tr_cols = decomp["tr_cols"][tgt_idx]
    N = decomp["R_list"][tgt_idx].shape[0]
    var_gene = np.zeros(N, dtype=np.float64)
    for i in range(N):
        valid = tr_cols[tr_cols != i]
        if valid.size > 1:
            var_gene[i] = float(np.mean(decomp["R_list"][tgt_idx][i, valid] ** 2))
    # Inflate slightly by 1/noise_scale (EB) when EB scales precision down
    scale = 1.0 / max(float(noise_scale), 1e-4)
    return np.broadcast_to(var_gene[:, None] * max(1.0, scale), (N, len(ho_targets))).copy()


def _summarize_direction(label, method_recs, diag_map):
    print(f"\n{'=' * 124}")
    print(f"Replogle 2022 DECOMPOSED Transfer: {label} (4-fold target CV, N=50, rank=3)")
    print(f"{'=' * 124}")
    print(f"{'Method':<26} {'Skill':>9} {'PoolSk':>7} {'RMSE':>7} {'Pearson':>9} {'Spearman':>9} {'PDS':>9} {'Dir':>6} {'CI_ep':>6} {'CI_pr':>6}")
    print("-" * 124)
    for m, recs in method_recs.items():
        def ms(k):
            v = [r[k] for r in recs if r.get(k) is not None and np.isfinite(r[k])]
            return f"{np.mean(v):5.3f}±{np.std(v):.2f}" if v else "    -    "
        sse = sum(r["sse"] for r in recs if np.isfinite(r.get("sse", np.nan)))
        sst = sum(r["sst"] for r in recs if np.isfinite(r.get("sst", np.nan)))
        psk = f"{1.0 - sse / sst:7.3f}" if sst > 1e-18 else "   -   "
        rm = np.mean([r["rmse"] for r in recs if np.isfinite(r["rmse"])])
        df_v = [r["direction_fidelity"] for r in recs if np.isfinite(r.get("direction_fidelity", np.nan))]
        df_s = f"{np.mean(df_v):6.3f}" if df_v else "   -  "
        ce = [r["ci95_epistemic"] for r in recs if np.isfinite(r.get("ci95_epistemic", np.nan))]
        cp = [r["ci95_predictive"] for r in recs if np.isfinite(r.get("ci95_predictive", np.nan))]
        ce_s = f"{np.mean(ce):6.3f}" if ce else "   -  "
        cp_s = f"{np.mean(cp):6.3f}" if cp else "   -  "
        print(f"{m:<26} {ms('skill'):>9} {psk:>7} {rm:7.4f} {ms('pearson'):>9} {ms('spearman'):>9} {ms('pds'):>9} {df_s:>6} {ce_s:>6} {cp_s:>6}")
    for m, dl in diag_map.items():
        rh = [d["energy"]["max_rhat"] for d in dl if np.isfinite(d["energy"]["max_rhat"])]
        msw = [d["min_swap_rate"] for d in dl if np.isfinite(d["min_swap_rate"])]
        asw = [d["mean_swap_rate"] for d in dl if np.isfinite(d["mean_swap_rate"])]
        rt = [d["round_trips"] for d in dl]
        ne = [d["mean_edges_p08"] for d in dl]
        pas = sum(1 for x in rh if x <= 1.05)
        print(
            f"  [{m}] E-Rhat={np.mean(rh):.3f} (pass<=1.05: {pas}/{len(rh)}), "
            f"swap={np.mean(asw):.2f} (min={np.mean(msw):.2f}), rt={np.mean(rt):.1f}, edges(p>=0.8)={np.mean(ne):.1f}"
        )


def main():
    t0 = time.time()
    k_path = os.path.join(PROJECT_ROOT, "data/replogle_2022/K562_essential_raw_bulk_01.h5ad")
    r_path = os.path.join(PROJECT_ROOT, "data/replogle_2022/rpe1_raw_bulk_01.h5ad")
    data = load_replogle_pseudobulk_pair(k_path, r_path, n_genes=50, min_knockdown=0.50, min_cells=30)
    N = data["N"]
    seen = np.arange(N, dtype=np.int64)
    gene_names = data["gene_names"]

    rng = np.random.default_rng(42)
    folds = np.array_split(rng.permutation(N), 4)

    method_names = [
        "Zero", "ContextStressMean", "CrossContext_Copy", "CrossContext_Decomp",
        "LatentRank3_Only", "Latent+Adjoint_L1", "Latent+Nonlinear_IFT",
        "Latent+EngineII_PT_v4", "Latent+EngineII_PT_v4_ER",
    ]
    results = {
        "metadata": {
            "N": N, "contexts": data["contexts"], "gene_names": gene_names,
            "ctrl_n_guides": data["ctrl_n_guides"], "rank": 3, "ridge": 0.05,
        },
        "directions": {},
        "full_fit": {},
    }

    for src_idx, tgt_idx in ((0, 1), (1, 0)):
        dir_name = f"{data['contexts'][src_idx]}_to_{data['contexts'][tgt_idx]}"
        m_recs = {m: [] for m in method_names}
        diags = {"Latent+EngineII_PT_v4": [], "Latent+EngineII_PT_v4_ER": []}

        for fi, ho in enumerate(folds):
            ho_targets = np.sort(ho).astype(np.int64)
            Y_true_ho = data["Y_list"][tgt_idx][:, ho_targets]
            Y_copy_ho = data["Y_list"][src_idx][:, ho_targets]

            decomp = fit_latent_pathway_decomposition(
                data["Y_list"], data["T_list"], data["s_list"], data["dx_diag_list"],
                src_idx=src_idx, tgt_idx=tgt_idx, held_out_targets=ho_targets,
                rank=3, ridge=0.05, mismatch_weight=0.5,
            )
            mu_tgt = decomp["mu_list"][tgt_idx]
            L_tgt_ho = decomp["L_list"][tgt_idx][:, ho_targets]
            base_ho = mu_tgt[:, None] + L_tgt_ho
            g_ratio = decomp["g_list"][tgt_idx] / max(decomp["g_list"][src_idx], 1e-8)
            Y_res_src_ho = data["Y_list"][src_idx][:, ho_targets] - decomp["mu_list"][src_idx][:, None]
            Y_dc_ho = mu_tgt[:, None] + g_ratio * Y_res_src_ho

            m_recs["Zero"].append(_eval_fold_pred(Y_true_ho, np.zeros_like(Y_true_ho), ho_targets))
            m_recs["ContextStressMean"].append(_eval_fold_pred(Y_true_ho, np.broadcast_to(mu_tgt[:, None], Y_true_ho.shape).copy(), ho_targets))
            m_recs["CrossContext_Copy"].append(_eval_fold_pred(Y_true_ho, Y_copy_ho, ho_targets))
            m_recs["CrossContext_Decomp"].append(_eval_fold_pred(Y_true_ho, Y_dc_ho, ho_targets))
            m_recs["LatentRank3_Only"].append(_eval_fold_pred(Y_true_ho, base_ho, ho_targets))

            # Scale-normalized precision for L1 / IFT baselines
            Tr = decomp["T_res_list"]
            t_mean = float(np.mean([Tr[0][Tr[0] > 0].mean(), Tr[1][Tr[1] > 0].mean()]))
            Tr_norm = [T / t_mean for T in Tr]
            W_adj, _ = fit_adjoint_linear_l1(
                decomp["s_eff_list"], decomp["R_list"], Tr_norm, seen, data["dx_diag_list"],
                l1_reg=0.004, l2_reg=0.01, W_max=2.0, max_iter=180,
            )
            W_ift, _ = fit_nonlinear_ift_map(
                data["b_list"], decomp["R_list"], Tr_norm, seen, data["eta_list"],
                W_init=W_adj, l1_reg=0.004, l2_reg=0.01, W_max=2.0, max_iter=60, eps_b=data["eps_b"],
            )
            W_adj_f = filter_hurwitz_stable(W_adj[None, :, :], decomp["s_eff_list"], max_real_eig=0.75)
            W_ift_f = filter_hurwitz_stable(W_ift[None, :, :], decomp["s_eff_list"], max_real_eig=0.75)
            Y_adj_ho = base_ho + _linear_resp_batch(W_adj_f, decomp["s_eff_list"][tgt_idx], data["dx_diag_list"][tgt_idx], ho_targets).mean(axis=0)
            Y_ift_ho = base_ho + _linear_resp_batch(W_ift_f, decomp["s_eff_list"][tgt_idx], data["dx_diag_list"][tgt_idx], ho_targets).mean(axis=0)
            m_recs["Latent+Adjoint_L1"].append(_eval_fold_pred(Y_true_ho, Y_adj_ho, ho_targets))
            m_recs["Latent+Nonlinear_IFT"].append(_eval_fold_pred(Y_true_ho, Y_ift_ho, ho_targets))

            f_seed = 42 + 100 * tgt_idx + 17 * fi
            for m_key, use_sbm in (("Latent+EngineII_PT_v4", True), ("Latent+EngineII_PT_v4_ER", False)):
                res = run_pt_sherman_morrison(
                    decomp["s_eff_list"], decomp["R_list"], Tr, seen, data["dx_diag_list"],
                    w_grid=W_GRID_17, n_replicas=24, beta_min=None,
                    adapt_betas=True, adapt_interval=None,
                    n_sweeps=180, burn_in=90, moves_per_sweep=250,
                    swaps_per_sweep=4, rank2_swaps_per_sweep=12,
                    lam_w=0.5, eps_prior=1.5, lam_w_l2=0.5,
                    use_sbm=use_sbm, sbm_interval=5,
                    W_inits=[W_adj, np.zeros((N, N))],
                    noise_scale_mode="empirical_bayes",
                    backend="cpp",
                    n_chains=2, seed=f_seed + (0 if use_sbm else 1),
                )
                W_sub = _balanced_subsample(res["chains"], decomp["s_eff_list"], per_chain=20)
                R_ens_ho = _linear_resp_batch(W_sub, decomp["s_eff_list"][tgt_idx], data["dx_diag_list"][tgt_idx], ho_targets)
                Y_ens_ho = base_ho[None, :, :] + R_ens_ho
                pred_var = _compute_mismatch_pred_var(decomp, tgt_idx, ho_targets, res["noise_scale"])
                rec = _eval_fold_pred(Y_true_ho, Y_ens_ho.mean(axis=0), ho_targets, Y_ens_ho, pred_var_ho=pred_var)
                m_recs[m_key].append(rec)
                d_info = dict(res["diagnostics"])
                d_info["mean_edges_p08"] = int((res["edge_prob"] >= 0.8).sum())
                d_info["noise_scale"] = float(res["noise_scale"])
                diags[m_key].append(d_info)

            print(
                f"  [{dir_name} fold {fi+1}/4] "
                f"Lat={m_recs['LatentRank3_Only'][-1]['skill']:.3f} | "
                f"PT_SBM={m_recs['Latent+EngineII_PT_v4'][-1]['skill']:.3f} "
                f"(r={m_recs['Latent+EngineII_PT_v4'][-1]['pearson']:.3f}, pds={m_recs['Latent+EngineII_PT_v4'][-1]['pds']:.3f}, "
                f"Rhat={diags['Latent+EngineII_PT_v4'][-1]['energy']['max_rhat']:.2f}, E08={diags['Latent+EngineII_PT_v4'][-1]['mean_edges_p08']}) | "
                f"PT_ER={m_recs['Latent+EngineII_PT_v4_ER'][-1]['skill']:.3f} "
                f"(Rhat={diags['Latent+EngineII_PT_v4_ER'][-1]['energy']['max_rhat']:.2f})",
                flush=True,
            )

        _summarize_direction(dir_name, m_recs, diags)
        results["directions"][dir_name] = {"methods": m_recs, "diagnostics": diags}

    # Full 2-context decomposed fit (all 50 K562 + all 50 RPE1)
    print("\nRunning full 2-context decomposed fit (50 K562 + 50 RPE1, rank=3)...", flush=True)
    decomp_f = fit_latent_pathway_decomposition(
        data["Y_list"], data["T_list"], data["s_list"], data["dx_diag_list"],
        src_idx=0, tgt_idx=1, held_out_targets=None, rank=3, ridge=0.05, mismatch_weight=0.5,
    )
    Tr_f = decomp_f["T_res_list"]
    t_mean_f = float(np.mean([Tr_f[0][Tr_f[0] > 0].mean(), Tr_f[1][Tr_f[1] > 0].mean()]))
    W_adj_f, _ = fit_adjoint_linear_l1(
        decomp_f["s_eff_list"], decomp_f["R_list"], [T / t_mean_f for T in Tr_f], seen, data["dx_diag_list"],
        l1_reg=0.004, l2_reg=0.01, W_max=2.0, max_iter=200,
    )
    res_full = run_pt_sherman_morrison(
        decomp_f["s_eff_list"], decomp_f["R_list"], Tr_f, seen, data["dx_diag_list"],
        w_grid=W_GRID_17, n_replicas=28, beta_min=None,
        adapt_betas=True, adapt_interval=None,
        n_sweeps=220, burn_in=110, moves_per_sweep=250,
        swaps_per_sweep=4, rank2_swaps_per_sweep=15,
        lam_w=0.5, eps_prior=1.5, lam_w_l2=0.5,
        use_sbm=True, sbm_interval=5,
        W_inits=[W_adj_f, np.zeros((N, N))],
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
                    "src_complex": _assign_complex(gene_names[src]),
                    "tgt_complex": _assign_complex(gene_names[tgt]),
                    "edge_prob": float(ep[tgt, src]),
                    "w_mean": float(wm[tgt, src]),
                })
    edges.sort(key=lambda x: (-x["edge_prob"], -abs(x["w_mean"])))
    n_ge_08 = sum(1 for e in edges if e["edge_prob"] >= 0.8)
    n_ge_05 = sum(1 for e in edges if e["edge_prob"] >= 0.5)
    enrich_50 = _complex_enrichment(gene_names, edges[:min(50, len(edges))])
    enrich_08 = _complex_enrichment(gene_names, [e for e in edges if e["edge_prob"] >= 0.8]) if n_ge_08 > 0 else None

    print(
        f"Full decomposed fit: exp_var={np.round(decomp_f['explained_var_frac'], 3).tolist()}, "
        f"g={np.round(decomp_f['g_list'], 3).tolist()}, noise_scale={res_full['noise_scale']:.4f}, "
        f"E-Rhat={res_full['diagnostics']['energy']['max_rhat']:.3f}, "
        f"edges(p>=0.8)={n_ge_08}, edges(p>=0.5)={n_ge_05}"
    )
    print(f"Complex enrichment (top 50 edges): {enrich_50}")
    if enrich_08:
        print(f"Complex enrichment (p>=0.8, {n_ge_08} edges): {enrich_08}")
    print("Top 20 inferred directed edges (source -> target):")
    for e in edges[:20]:
        same = "*" if (e["src_complex"] != "Other" and e["src_complex"] == e["tgt_complex"]) else " "
        print(f" {same} {e['source']:>8s} -> {e['target']:<8s}  p={e['edge_prob']:.3f}  w={e['w_mean']:+.3f}  [{e['src_complex']} -> {e['tgt_complex']}]")

    results["full_fit"] = {
        "explained_var_frac": decomp_f["explained_var_frac"],
        "g_list": decomp_f["g_list"],
        "noise_scale": res_full["noise_scale"],
        "beta_min": res_full["beta_min"],
        "diagnostics": res_full["diagnostics"],
        "n_edges_ge_08": int(n_ge_08),
        "n_edges_ge_05": int(n_ge_05),
        "enrichment_top50": enrich_50,
        "enrichment_p08": enrich_08,
        "top_edges": edges[:40],
    }

    elapsed = time.time() - t0
    results["total_elapsed_s"] = elapsed
    out_path = os.path.join(PROJECT_ROOT, "results/replogle_k562_rpe1_decomposed_v4.json")
    with open(out_path, "w") as f:
        json.dump(results, f, indent=2)
    print(f"\nCompleted decomposed Replogle 2022 benchmark in {elapsed:.1f}s -> {out_path}")


if __name__ == "__main__":
    main()
