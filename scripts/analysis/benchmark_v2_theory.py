"""
Controlled Multi-Seed v2 Theoretical Study for Virtual Cell Static Inference.

Experiments:
  1. Strong asymmetric recovery & strict MCMC convergence (N=15 scale-free, N=30 modular; 3 seeds each)
  2. Weak-coupling / high-noise stress regime (N=15 scale-free; 3 seeds; weight_scale=0.45, obs_noise=0.015)
  3. Reciprocity ablation (N=15; feedback_prob in {0.0, 0.5, 1.0}; 3 seeds each)
  4. Weinreb unseen-target identifiability & calibrated prior transition (N=20; H0 -> H1 -> H2; 3 seeds)

Saves full results to results/virtual_cell_v2_theory.json.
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
from inference_pipeline.inference.priors import (
    simulate_unary_assay,
    build_unary_prior_potentials,
)
from inference_pipeline.inference.pt_sherman_morrison import (
    run_pt_sherman_morrison,
    run_nonlinear_da_refinement,
    filter_hurwitz_stable,
)
from inference_pipeline.prediction.sde_rollout import predict_ensemble_shifts
from inference_pipeline.prediction.perturbation_metrics import evaluate_perturbation_response


W_GRID_25 = np.linspace(-3.0, 3.0, 25, dtype=np.float64)


def eval_topology(W_true, W_score):
    mask = ~np.eye(W_true.shape[0], dtype=bool)
    yt = (W_true[mask] != 0).astype(int)
    ys = np.abs(W_score[mask])
    if yt.sum() == 0 or yt.sum() == yt.size:
        return {"auroc": np.nan, "auprc": np.nan}
    return {
        "auroc": float(roc_auc_score(yt, ys)),
        "auprc": float(average_precision_score(yt, ys)),
    }


def eval_method(name, Y_pred_all, W_score, ds, extra=None):
    seen = ds["seen_targets"]
    unseen = ds["unseen_targets"]
    Yt = ds["Y_test_true_all"]
    topo = eval_topology(ds["W_true"], W_score) if W_score is not None else {"auroc": np.nan, "auprc": np.nan}
    ms = evaluate_perturbation_response(Yt[:, seen], Y_pred_all[:, seen], seen_targets=seen, W_true=ds["W_true"])
    mu = evaluate_perturbation_response(Yt[:, unseen], Y_pred_all[:, unseen], seen_targets=unseen, W_true=ds["W_true"])
    rec = {
        "method": name,
        "auroc": topo["auroc"],
        "auprc": topo["auprc"],
        "seen_skill": ms["skill"],
        "direct_skill": ms.get("direct_skill", np.nan),
        "indirect_skill": ms.get("indirect_skill", np.nan),
        "pds": ms["pds"],
        "dir_fid": ms["direction_fidelity"],
        "unseen_skill": mu["skill"],
        "unseen_pds": mu["pds"],
    }
    if extra:
        rec.update(extra)
    return rec


def run_engine1(ds, n_sweeps=30):
    N = ds["N"]
    seen = ds["seen_targets"]
    act_list = []
    for _ in range(ds["C_train"]):
        A = np.ones((N, len(seen)), dtype=np.int32)
        for p, k in enumerate(seen):
            A[k, p] = 0
        act_list.append(A)
    state = SteadyStateBlockState(ds["Y_train_obs"], b_ctx=ds["b_train"], tau_ctx=ds["T_train"], active=act_list)
    state.mcmc_sweep(niter=n_sweeps, beta=1.0)
    W_ens = []
    for _ in range(15):
        state.mcmc_sweep(niter=4, beta=1.0)
        g = state.get_graph()
        Wm = np.zeros((N, N))
        for e in g.edges():
            Wm[int(e.target()), int(e.source())] = state.x[e]
        W_ens.append(Wm)
    W_ens = np.array(W_ens)
    return W_ens, (W_ens != 0).mean(axis=0)


def summarize_table(title, grouped_rows, diag_list=None):
    print(f"\n{'=' * 96}")
    print(title)
    print(f"{'=' * 96}")
    print(f"{'Method':<18} {'AUROC':>11} {'AUPRC':>11} {'SeenSk':>11} {'IndSk':>11} {'DirFid':>11} {'UnsSk':>11}")
    print("-" * 96)
    for name, recs in grouped_rows.items():
        def ms(k):
            vals = [r[k] for r in recs if r[k] is not None and not np.isnan(r[k])]
            if not vals:
                return "     -     "
            return f"{np.mean(vals):5.3f}±{np.std(vals):4.3f}"
        print(f"{name:<18} {ms('auroc'):>11} {ms('auprc'):>11} {ms('seen_skill'):>11} {ms('indirect_skill'):>11} {ms('dir_fid'):>11} {ms('unseen_skill'):>11}")
    if diag_list:
        rhats = [d["energy"]["max_rhat"] for d in diag_list if np.isfinite(d["energy"]["max_rhat"])]
        ess = [d["energy"]["min_bulk_ess"] for d in diag_list if np.isfinite(d["energy"]["min_bulk_ess"])]
        swaps_m = [d["mean_swap_rate"] for d in diag_list if np.isfinite(d["mean_swap_rate"])]
        swaps_min = [d["min_swap_rate"] for d in diag_list if np.isfinite(d["min_swap_rate"])]
        passed = sum(1 for d in diag_list if d["energy"]["max_rhat"] <= 1.05)
        print(f"\n  PT Diagnostics ({len(diag_list)} runs): "
              f"E-Rhat={np.mean(rhats):.3f}±{np.std(rhats):.3f} (pass<=1.05: {passed}/{len(diag_list)}), "
              f"min_ESS={np.mean(ess):.1f}, "
              f"swap mean={np.mean(swaps_m):.2f} (min={np.mean(swaps_min):.2f})")


def run_pt_pipeline(ds, prior_unary=None, n_replicas=12, n_sweeps=80, burn_in=40, mps=None, da_steps=0, seed=42):
    N = ds["N"]
    seen = ds["seen_targets"]
    all_t = np.arange(N)
    W_adj, _ = fit_adjoint_linear_l1(
        ds["s_train"], ds["Y_train_obs"], ds["T_train"], seen, ds["dx_diag_train"],
        l1_reg=1.5, l2_reg=0.1, W_max=3.2, max_iter=180,
    )
    W_ift, _ = fit_nonlinear_ift_map(
        ds["b_train"], ds["Y_train_obs"], ds["T_train"], seen, ds["eta_train"],
        W_init=W_adj, l1_reg=1.5, l2_reg=0.1, W_max=3.2, max_iter=60, eps_b=ds["eps_b"],
    )
    if mps is None:
        mps = max(80, min(220, N * (N - 1) // 2))
    res = run_pt_sherman_morrison(
        ds["s_train"], ds["Y_train_obs"], ds["T_train"], seen, ds["dx_diag_train"],
        w_grid=W_GRID_25, n_replicas=n_replicas, beta_min=0.01,
        adapt_betas=True, adapt_interval=10,
        n_sweeps=n_sweeps, burn_in=burn_in, moves_per_sweep=mps,
        rank2_swaps_per_sweep=10,
        lam_w=0.35, eps_prior=1.0, use_sbm=True, sbm_interval=5,
        W_inits=[W_ift, W_adj, np.zeros((N, N))],
        prior_unary=prior_unary,
        noise_scale_mode="empirical_bayes",
        n_chains=2, seed=seed,
    )
    W_ens = filter_hurwitz_stable(res["W_ensemble"], ds["s_train"], max_real_eig=0.95)
    idx = np.linspace(0, len(W_ens) - 1, min(30, len(W_ens)), dtype=int)
    W_sub = W_ens[idx]
    Y_pt = predict_ensemble_shifts(W_sub, ds["b_test_eff"], all_t, ds["eta_test_all"], mode="nonlinear_fp", eps_b=ds["eps_b"]).mean(axis=0)
    res_out = {"W_adj": W_adj, "W_ift": W_ift, "res": res, "Y_pt": Y_pt}

    if da_steps > 0:
        W_da, da_info = run_nonlinear_da_refinement(
            W_sub[:15], ds["b_train"], ds["Y_train_obs"], ds["T_train"],
            seen, ds["eta_train"], ds["s_train"], ds["dx_diag_train"],
            w_grid=W_GRID_25, lam_w=0.35, eps_prior=1.0,
            prior_unary=prior_unary, n_steps=da_steps,
            eps_b=ds["eps_b"], noise_scale=res["noise_scale"], seed=seed,
        )
        Y_da = predict_ensemble_shifts(W_da, ds["b_test_eff"], all_t, ds["eta_test_all"], mode="nonlinear_fp", eps_b=ds["eps_b"]).mean(axis=0)
        res_out["Y_da"] = Y_da
        res_out["W_da_ep"] = (W_da != 0).mean(axis=0)
        res_out["da_info"] = da_info
    return res_out


def exp1_main(seeds=(42, 77, 108)):
    results = {}
    for cfg_name, kwargs in [
        ("exp1_N15_sf", dict(N=15, C_train=4, n_seen=11, topology="scale_free", avg_deg=2.2, feedback_prob=0.10, obs_noise=0.008, use_sde_cells=False)),
        ("exp1_N30_mod", dict(N=30, C_train=4, n_seen=24, topology="modular", avg_deg=2.2, feedback_prob=0.10, obs_noise=0.008, use_sde_cells=False)),
    ]:
        methods = {k: [] for k in ["Zero", "MeanShift", "Adjoint_L1", "Nonlinear_IFT", "EngineI_SS", "EngineII_PT_v2", "EngineII_PT_v2_DA"]}
        diags = []
        for s in seeds:
            ds = generate_asymmetric_perturb_dataset(seed=s, **kwargs)
            N = ds["N"]
            all_t = np.arange(N)
            seen = ds["seen_targets"]
            methods["Zero"].append(eval_method("Zero", predict_zero(N, N), None, ds))
            Y_ms = np.zeros((N, N))
            Y_ms[:, seen] = predict_context_mean_shift(ds["Y_train_obs"])
            methods["MeanShift"].append(eval_method("MeanShift", Y_ms, None, ds))

            W_e1, ep_e1 = run_engine1(ds, n_sweeps=25)
            W_e1f = filter_hurwitz_stable(W_e1, ds["s_train"], max_real_eig=0.95)
            Y_e1 = predict_ensemble_shifts(W_e1f, ds["b_test_eff"], all_t, ds["eta_test_all"], mode="nonlinear_fp", eps_b=ds["eps_b"]).mean(axis=0)
            methods["EngineI_SS"].append(eval_method("EngineI_SS", Y_e1, ep_e1, ds))

            out = run_pt_pipeline(ds, n_replicas=12, n_sweeps=80 if N <= 15 else 60, burn_in=40 if N <= 15 else 30, da_steps=30 if N <= 15 else 20, seed=s)
            Y_adj = predict_ensemble_shifts(out["W_adj"], ds["b_test_eff"], all_t, ds["eta_test_all"], mode="nonlinear_fp", eps_b=ds["eps_b"]).mean(axis=0)
            Y_ift = predict_ensemble_shifts(out["W_ift"], ds["b_test_eff"], all_t, ds["eta_test_all"], mode="nonlinear_fp", eps_b=ds["eps_b"]).mean(axis=0)
            methods["Adjoint_L1"].append(eval_method("Adjoint_L1", Y_adj, out["W_adj"], ds))
            methods["Nonlinear_IFT"].append(eval_method("Nonlinear_IFT", Y_ift, out["W_ift"], ds))
            methods["EngineII_PT_v2"].append(eval_method("EngineII_PT_v2", out["Y_pt"], out["res"]["edge_prob"], ds, {"noise_scale": out["res"]["noise_scale"]}))
            methods["EngineII_PT_v2_DA"].append(eval_method("EngineII_PT_v2_DA", out["Y_da"], out["W_da_ep"], ds, out["da_info"]))
            diags.append(out["res"]["diagnostics"])

        summarize_table(f"Experiment 1: {cfg_name} ({len(seeds)} seeds, asymmetric)", methods, diags)
        results[cfg_name] = {"methods": methods, "diagnostics": diags}
    return results


def exp2_weak_noise(seeds=(42, 77, 108)):
    methods = {k: [] for k in ["MeanShift", "Adjoint_L1", "Nonlinear_IFT", "EngineII_PT_v2"]}
    diags = []
    for s in seeds:
        ds = generate_asymmetric_perturb_dataset(
            N=15, C_train=4, n_seen=11, topology="scale_free", avg_deg=2.2,
            weight_scale=0.45, feedback_prob=0.10, obs_noise=0.015, use_sde_cells=False, seed=s,
        )
        N = ds["N"]
        all_t = np.arange(N)
        seen = ds["seen_targets"]
        Y_ms = np.zeros((N, N))
        Y_ms[:, seen] = predict_context_mean_shift(ds["Y_train_obs"])
        methods["MeanShift"].append(eval_method("MeanShift", Y_ms, None, ds))
        out = run_pt_pipeline(ds, n_replicas=10, n_sweeps=80, burn_in=40, da_steps=0, seed=s)
        Y_adj = predict_ensemble_shifts(out["W_adj"], ds["b_test_eff"], all_t, ds["eta_test_all"], mode="nonlinear_fp", eps_b=ds["eps_b"]).mean(axis=0)
        Y_ift = predict_ensemble_shifts(out["W_ift"], ds["b_test_eff"], all_t, ds["eta_test_all"], mode="nonlinear_fp", eps_b=ds["eps_b"]).mean(axis=0)
        methods["Adjoint_L1"].append(eval_method("Adjoint_L1", Y_adj, out["W_adj"], ds))
        methods["Nonlinear_IFT"].append(eval_method("Nonlinear_IFT", Y_ift, out["W_ift"], ds))
        methods["EngineII_PT_v2"].append(eval_method("EngineII_PT_v2", out["Y_pt"], out["res"]["edge_prob"], ds))
        diags.append(out["res"]["diagnostics"])
    summarize_table("Experiment 2: Weak-Coupling / High-Noise Regime (N=15, 3 seeds)", methods, diags)
    return {"methods": methods, "diagnostics": diags}


def exp3_reciprocity(seeds=(42, 77, 108)):
    methods = {}
    diags_all = {}
    for fp in (0.0, 0.5, 1.0):
        label = f"PT_v2_fb={fp:.1f}"
        methods[label] = []
        diags = []
        for s in seeds:
            ds = generate_asymmetric_perturb_dataset(
                N=15, C_train=4, n_seen=11, topology="erdos_renyi", avg_deg=2.2,
                feedback_prob=fp, obs_noise=0.008, use_sde_cells=False, seed=s,
            )
            all_t = np.arange(ds["N"])
            out = run_pt_pipeline(ds, n_replicas=10, n_sweeps=70, burn_in=35, da_steps=0, seed=s)
            methods[label].append(eval_method(label, out["Y_pt"], out["res"]["edge_prob"], ds, {"reciprocity": ds["reciprocity"]}))
            diags.append(out["res"]["diagnostics"])
        diags_all[label] = diags
    summarize_table("Experiment 3: Reciprocity Ablation (N=15 ER, directed DC-SBM, 3 seeds)", methods)
    return {"methods": methods, "diagnostics": diags_all}


def exp4_weinreb_priors(seeds=(42, 77, 108)):
    methods = {k: [] for k in ["H0_no_prior", "H1_presence", "H2_signed"]}
    diags_all = {}
    for lev, key in [(0, "H0_no_prior"), (1, "H1_presence"), (2, "H2_signed")]:
        diags = []
        for s in seeds:
            ds = generate_asymmetric_perturb_dataset(
                N=20, C_train=4, n_seen=14, topology="scale_free", avg_deg=2.2,
                feedback_prob=0.10, obs_noise=0.008, use_sde_cells=False, seed=s,
            )
            S_assay = simulate_unary_assay(ds["W_true"], r=0.80, f=0.04, q=0.88, seed=s + 500)
            p_u = build_unary_prior_potentials(S_assay, level=lev, r=0.80, f=0.04, q=0.88)
            out = run_pt_pipeline(ds, prior_unary=p_u, n_replicas=12, n_sweeps=70, burn_in=35, da_steps=0, seed=s)
            methods[key].append(eval_method(key, out["Y_pt"], out["res"]["edge_prob"], ds))
            diags.append(out["res"]["diagnostics"])
        diags_all[key] = diags
    summarize_table("Experiment 4: Weinreb Unseen-Target Transition (N=20, H0 -> H1 -> H2, 3 seeds)", methods)
    return {"methods": methods, "diagnostics": diags_all}


def main():
    t0 = time.time()
    out = {}
    out["exp1"] = exp1_main()
    out["exp2"] = exp2_weak_noise()
    out["exp3"] = exp3_reciprocity()
    out["exp4"] = exp4_weinreb_priors()
    elapsed = time.time() - t0
    out["total_elapsed_s"] = elapsed
    os.makedirs(os.path.join(PROJECT_ROOT, "results"), exist_ok=True)
    path = os.path.join(PROJECT_ROOT, "results/virtual_cell_v2_theory.json")
    with open(path, "w") as f:
        json.dump(out, f, indent=2)
    print(f"\nCompleted full v2 theoretical study in {elapsed:.1f}s -> {path}")


if __name__ == "__main__":
    main()
