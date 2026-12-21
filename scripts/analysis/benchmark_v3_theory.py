"""
Controlled Multi-Seed v3 Theoretical Study for Virtual Cell Static Inference.

Upgrades over v2:
  - Cache-friendly (C, P, N) 3-GEMV kernel + fused single-Numba-call SBM Gibbs moves
  - Per-edge L2 magnitude prior (lam_w_l2 = 0.15) alongside quantized MDL
  - Thermodynamic auto beta_min + Rao-Blackwellized NRPT ladder adaptation
  - Exact Gibbs-proposal nonlinear Delayed-Acceptance MH (uniform pair selection,
    full 3-GEMV line proposal, DC-SBM + L2 prior parity)
  - Exact pooled unseen skill (1 - sum(SSE) / sum(SST)) and unseen RMSE
  - Spawn-context ProcessPoolExecutor parallelism (max_workers=4, OMP_NUM_THREADS=1)

Experiments:
  1. exp1_N15_sf & exp1_N30_mod (3 seeds each)
  2. exp2_weak_noise (N=15 scale-free; weight_scale=0.45, obs_noise=0.015; 3 seeds)
  3. exp3_reciprocity (N=15 ER; feedback_prob in {0.0, 0.5, 1.0}; 3 seeds each)
  4. exp4_weinreb_priors (N=20 scale-free; H0 -> H1 -> H2; 5 seeds)

Saves full results to results/virtual_cell_v3_theory.json.
"""
import os

os.environ.setdefault("OMP_NUM_THREADS", "1")
os.environ.setdefault("OPENBLAS_NUM_THREADS", "1")
os.environ.setdefault("MKL_NUM_THREADS", "1")
os.environ.setdefault("NUMBA_NUM_THREADS", "1")

import json
import sys
import time
import multiprocessing as mp
from concurrent.futures import ProcessPoolExecutor, as_completed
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


def _eval_topology(W_true, W_score):
    mask = ~np.eye(W_true.shape[0], dtype=bool)
    yt = (W_true[mask] != 0).astype(int)
    ys = np.abs(W_score[mask])
    if yt.sum() == 0 or yt.sum() == yt.size:
        return {"auroc": float("nan"), "auprc": float("nan")}
    return {
        "auroc": float(roc_auc_score(yt, ys)),
        "auprc": float(average_precision_score(yt, ys)),
    }


def _eval_method(name, Y_pred_all, W_score, ds, extra=None):
    seen = ds["seen_targets"]
    unseen = ds["unseen_targets"]
    Yt = ds["Y_test_true_all"]
    topo = _eval_topology(ds["W_true"], W_score) if W_score is not None else {"auroc": float("nan"), "auprc": float("nan")}
    ms = evaluate_perturbation_response(Yt[:, seen], Y_pred_all[:, seen], seen_targets=seen, W_true=ds["W_true"])
    mu = evaluate_perturbation_response(Yt[:, unseen], Y_pred_all[:, unseen], seen_targets=unseen, W_true=ds["W_true"])
    rec = {
        "method": name,
        "auroc": topo["auroc"],
        "auprc": topo["auprc"],
        "seen_skill": ms["skill"],
        "direct_skill": ms.get("direct_skill", float("nan")),
        "indirect_skill": ms.get("indirect_skill", float("nan")),
        "pds": ms["pds"],
        "dir_fid": ms["direction_fidelity"],
        "unseen_skill": mu["skill"],
        "unseen_sse": mu["sse"],
        "unseen_sst": mu["sst"],
        "unseen_rmse": mu["rmse"],
        "unseen_pds": mu["pds"],
    }
    if extra:
        rec.update(extra)
    return rec


def _run_engine1(ds, n_sweeps=25):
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


def _run_pt_pipeline(ds, prior_unary=None, n_replicas=16, n_sweeps=180, burn_in=90, lam_w_l2=0.15, da_steps=0, seed=42):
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
    mps = max(80, min(220, N * (N - 1) // 2))
    res = run_pt_sherman_morrison(
        ds["s_train"], ds["Y_train_obs"], ds["T_train"], seen, ds["dx_diag_train"],
        w_grid=W_GRID_25, n_replicas=n_replicas, beta_min=None,
        adapt_betas=True, adapt_interval=None,
        n_sweeps=n_sweeps, burn_in=burn_in, moves_per_sweep=mps,
        rank2_swaps_per_sweep=10,
        lam_w=0.35, eps_prior=1.0, lam_w_l2=lam_w_l2,
        use_sbm=True, sbm_interval=5,
        W_inits=[W_ift, W_adj, np.zeros((N, N))],
        prior_unary=prior_unary,
        noise_scale_mode="empirical_bayes",
        n_chains=2, seed=seed,
    )
    W_ens = filter_hurwitz_stable(res["W_ensemble"], ds["s_train"], max_real_eig=0.95)
    idx = np.linspace(0, len(W_ens) - 1, min(30, len(W_ens)), dtype=int)
    W_sub = W_ens[idx]
    Y_pt = predict_ensemble_shifts(W_sub, ds["b_test_eff"], all_t, ds["eta_test_all"], mode="nonlinear_fp", eps_b=ds["eps_b"]).mean(axis=0)
    out = {"W_adj": W_adj, "W_ift": W_ift, "res": res, "Y_pt": Y_pt}

    if da_steps > 0:
        W_da, da_info = run_nonlinear_da_refinement(
            W_sub[:15], ds["b_train"], ds["Y_train_obs"], ds["T_train"],
            seen, ds["eta_train"], ds["s_train"], ds["dx_diag_train"],
            w_grid=W_GRID_25, lam_w=0.35, eps_prior=1.0, lam_w_l2=lam_w_l2,
            use_sbm=True, prior_unary=prior_unary, n_steps=da_steps,
            eps_b=ds["eps_b"], noise_scale=res["noise_scale"], seed=seed,
        )
        Y_da = predict_ensemble_shifts(W_da, ds["b_test_eff"], all_t, ds["eta_test_all"], mode="nonlinear_fp", eps_b=ds["eps_b"]).mean(axis=0)
        out["Y_da"] = Y_da
        out["W_da_ep"] = (W_da != 0).mean(axis=0)
        out["da_info"] = da_info
    return out


def _run_job(job):
    """Worker function executed in spawn-context ProcessPoolExecutor."""
    t0 = time.perf_counter()
    exp_key, sub_key, seed = job["exp"], job["sub"], job["seed"]
    kwargs = job["ds_kwargs"]
    ds = generate_asymmetric_perturb_dataset(seed=seed, **kwargs)
    N = ds["N"]
    all_t = np.arange(N)
    seen = ds["seen_targets"]
    recs = {}
    diag = None

    if exp_key == "exp1":
        recs["Zero"] = _eval_method("Zero", predict_zero(N, N), None, ds)
        Y_ms = np.zeros((N, N))
        Y_ms[:, seen] = predict_context_mean_shift(ds["Y_train_obs"])
        recs["MeanShift"] = _eval_method("MeanShift", Y_ms, None, ds)

        W_e1, ep_e1 = _run_engine1(ds, n_sweeps=25)
        W_e1f = filter_hurwitz_stable(W_e1, ds["s_train"], max_real_eig=0.95)
        Y_e1 = predict_ensemble_shifts(W_e1f, ds["b_test_eff"], all_t, ds["eta_test_all"], mode="nonlinear_fp", eps_b=ds["eps_b"]).mean(axis=0)
        recs["EngineI_SS"] = _eval_method("EngineI_SS", Y_e1, ep_e1, ds)

        out = _run_pt_pipeline(
            ds, n_replicas=job["n_replicas"], n_sweeps=job["n_sweeps"],
            burn_in=job["burn_in"], lam_w_l2=0.15, da_steps=120, seed=seed,
        )
        Y_adj = predict_ensemble_shifts(out["W_adj"], ds["b_test_eff"], all_t, ds["eta_test_all"], mode="nonlinear_fp", eps_b=ds["eps_b"]).mean(axis=0)
        Y_ift = predict_ensemble_shifts(out["W_ift"], ds["b_test_eff"], all_t, ds["eta_test_all"], mode="nonlinear_fp", eps_b=ds["eps_b"]).mean(axis=0)
        recs["Adjoint_L1"] = _eval_method("Adjoint_L1", Y_adj, out["W_adj"], ds)
        recs["Nonlinear_IFT"] = _eval_method("Nonlinear_IFT", Y_ift, out["W_ift"], ds)
        recs["EngineII_PT_v3"] = _eval_method(
            "EngineII_PT_v3", out["Y_pt"], out["res"]["edge_prob"], ds,
            {"noise_scale": out["res"]["noise_scale"], "beta_min": out["res"]["beta_min"]},
        )
        recs["EngineII_PT_v3_DA"] = _eval_method("EngineII_PT_v3_DA", out["Y_da"], out["W_da_ep"], ds, out["da_info"])
        diag = out["res"]["diagnostics"]

    elif exp_key == "exp2":
        Y_ms = np.zeros((N, N))
        Y_ms[:, seen] = predict_context_mean_shift(ds["Y_train_obs"])
        recs["MeanShift"] = _eval_method("MeanShift", Y_ms, None, ds)
        out = _run_pt_pipeline(
            ds, n_replicas=job["n_replicas"], n_sweeps=job["n_sweeps"],
            burn_in=job["burn_in"], lam_w_l2=0.15, da_steps=0, seed=seed,
        )
        Y_adj = predict_ensemble_shifts(out["W_adj"], ds["b_test_eff"], all_t, ds["eta_test_all"], mode="nonlinear_fp", eps_b=ds["eps_b"]).mean(axis=0)
        Y_ift = predict_ensemble_shifts(out["W_ift"], ds["b_test_eff"], all_t, ds["eta_test_all"], mode="nonlinear_fp", eps_b=ds["eps_b"]).mean(axis=0)
        recs["Adjoint_L1"] = _eval_method("Adjoint_L1", Y_adj, out["W_adj"], ds)
        recs["Nonlinear_IFT"] = _eval_method("Nonlinear_IFT", Y_ift, out["W_ift"], ds)
        recs["EngineII_PT_v3"] = _eval_method(
            "EngineII_PT_v3", out["Y_pt"], out["res"]["edge_prob"], ds,
            {"noise_scale": out["res"]["noise_scale"], "beta_min": out["res"]["beta_min"]},
        )
        diag = out["res"]["diagnostics"]

    elif exp_key == "exp3":
        out = _run_pt_pipeline(
            ds, n_replicas=job["n_replicas"], n_sweeps=job["n_sweeps"],
            burn_in=job["burn_in"], lam_w_l2=0.15, da_steps=0, seed=seed,
        )
        recs[sub_key] = _eval_method(
            sub_key, out["Y_pt"], out["res"]["edge_prob"], ds,
            {"reciprocity": ds["reciprocity"], "beta_min": out["res"]["beta_min"]},
        )
        diag = out["res"]["diagnostics"]

    elif exp_key == "exp4":
        lev = job["prior_level"]
        S_assay = simulate_unary_assay(ds["W_true"], r=0.80, f=0.04, q=0.88, seed=seed + 500)
        p_u = build_unary_prior_potentials(S_assay, level=lev, r=0.80, f=0.04, q=0.88)
        out = _run_pt_pipeline(
            ds, prior_unary=p_u, n_replicas=job["n_replicas"], n_sweeps=job["n_sweeps"],
            burn_in=job["burn_in"], lam_w_l2=0.15, da_steps=0, seed=seed,
        )
        recs[sub_key] = _eval_method(
            sub_key, out["Y_pt"], out["res"]["edge_prob"], ds,
            {"beta_min": out["res"]["beta_min"]},
        )
        diag = out["res"]["diagnostics"]

    return {
        "exp": exp_key, "sub": sub_key, "seed": seed,
        "recs": recs, "diag": diag, "elapsed_s": time.perf_counter() - t0,
    }


def _summarize_table(title, grouped_rows, diag_list=None):
    print(f"\n{'=' * 116}")
    print(title)
    print(f"{'=' * 116}")
    print(f"{'Method':<18} {'AUROC':>11} {'AUPRC':>11} {'SeenSk':>11} {'IndSk':>11} {'PDS':>11} {'PoolUnsSk':>10} {'UnsRMSE':>9} {'UnsPDS':>11}")
    print("-" * 116)
    for name, recs in grouped_rows.items():
        def ms(k):
            vals = [r[k] for r in recs if r.get(k) is not None and np.isfinite(r[k])]
            return f"{np.mean(vals):5.3f}±{np.std(vals):4.3f}" if vals else "     -     "
        sse_tot = sum(r["unseen_sse"] for r in recs if np.isfinite(r.get("unseen_sse", np.nan)))
        sst_tot = sum(r["unseen_sst"] for r in recs if np.isfinite(r.get("unseen_sst", np.nan)))
        pool_usk = f"{1.0 - sse_tot / sst_tot:8.3f}" if sst_tot > 1e-18 else "    -   "
        urmse_vals = [r["unseen_rmse"] for r in recs if np.isfinite(r.get("unseen_rmse", np.nan))]
        urmse = f"{np.mean(urmse_vals):8.4f}" if urmse_vals else "    -   "
        print(f"{name:<18} {ms('auroc'):>11} {ms('auprc'):>11} {ms('seen_skill'):>11} {ms('indirect_skill'):>11} {ms('pds'):>11} {pool_usk:>10} {urmse:>9} {ms('unseen_pds'):>11}")
        if any("stage2_cond_rate" in r for r in recs):
            cr = [r["stage2_cond_rate"] for r in recs if "stage2_cond_rate" in r]
            s1 = [r["stage1_accepts"] for r in recs if "stage1_accepts" in r]
            s2 = [r["stage2_accepts"] for r in recs if "stage2_accepts" in r]
            print(f"    -> DA-MH: stage1_acc={np.mean(s1):.1f}, stage2_acc={np.mean(s2):.1f}, cond_rate={np.mean(cr):.3f}")

    if diag_list:
        rhats = [d["energy"]["max_rhat"] for d in diag_list if np.isfinite(d["energy"]["max_rhat"])]
        ess = [d["energy"]["min_bulk_ess"] for d in diag_list if np.isfinite(d["energy"]["min_bulk_ess"])]
        swaps_m = [d["mean_swap_rate"] for d in diag_list if np.isfinite(d["mean_swap_rate"])]
        swaps_min = [d["min_swap_rate"] for d in diag_list if np.isfinite(d["min_swap_rate"])]
        barriers = [d["communication_barrier"] for d in diag_list if np.isfinite(d.get("communication_barrier", np.nan))]
        rts = [d["round_trips"] for d in diag_list if "round_trips" in d]
        passed = sum(1 for d in diag_list if d["energy"]["max_rhat"] <= 1.05)
        print(
            f"\n  NRPT Diagnostics ({len(diag_list)} runs): "
            f"E-Rhat={np.mean(rhats):.3f}±{np.std(rhats):.3f} (pass<=1.05: {passed}/{len(diag_list)}), "
            f"min_ESS={np.mean(ess):.1f}, "
            f"swap mean={np.mean(swaps_m):.2f} (min={np.mean(swaps_min):.2f}), "
            f"barrier={np.mean(barriers):.2f}, round_trips={np.mean(rts):.1f}"
        )


def _pooled_summary(recs):
    sse_tot = sum(r["unseen_sse"] for r in recs if np.isfinite(r.get("unseen_sse", np.nan)))
    sst_tot = sum(r["unseen_sst"] for r in recs if np.isfinite(r.get("unseen_sst", np.nan)))
    return float(1.0 - sse_tot / sst_tot) if sst_tot > 1e-18 else float("nan")


def main():
    t0 = time.time()
    jobs = []

    # Experiment 1: N=15 scale-free & N=30 modular (3 seeds each)
    for s in (42, 77, 108):
        jobs.append({
            "exp": "exp1", "sub": "exp1_N15_sf", "seed": s,
            "n_replicas": 20, "n_sweeps": 180, "burn_in": 90,
            "ds_kwargs": dict(N=15, C_train=4, n_seen=11, topology="scale_free", avg_deg=2.2, feedback_prob=0.10, obs_noise=0.008, use_sde_cells=False),
        })
        jobs.append({
            "exp": "exp1", "sub": "exp1_N30_mod", "seed": s,
            "n_replicas": 28, "n_sweeps": 160, "burn_in": 80,
            "ds_kwargs": dict(N=30, C_train=4, n_seen=24, topology="modular", avg_deg=2.2, feedback_prob=0.10, obs_noise=0.008, use_sde_cells=False),
        })

    # Experiment 2: Weak-coupling / high-noise (N=15, 3 seeds)
    for s in (42, 77, 108):
        jobs.append({
            "exp": "exp2", "sub": "exp2_weak_noise", "seed": s,
            "n_replicas": 20, "n_sweeps": 180, "burn_in": 90,
            "ds_kwargs": dict(N=15, C_train=4, n_seen=11, topology="scale_free", avg_deg=2.2, weight_scale=0.45, feedback_prob=0.10, obs_noise=0.015, use_sde_cells=False),
        })

    # Experiment 3: Reciprocity ablation (N=15 ER, 3 seeds each)
    for fp in (0.0, 0.5, 1.0):
        for s in (42, 77, 108):
            jobs.append({
                "exp": "exp3", "sub": f"PT_v3_fb={fp:.1f}", "seed": s,
                "n_replicas": 20, "n_sweeps": 180, "burn_in": 90,
                "ds_kwargs": dict(N=15, C_train=4, n_seen=11, topology="erdos_renyi", avg_deg=2.2, feedback_prob=fp, obs_noise=0.008, use_sde_cells=False),
            })

    # Experiment 4: Weinreb unseen-target transition (N=20 scale-free, H0 -> H1 -> H2, 5 seeds)
    for lev, key in [(0, "H0_no_prior"), (1, "H1_presence"), (2, "H2_signed")]:
        for s in (42, 77, 108, 202, 305):
            jobs.append({
                "exp": "exp4", "sub": key, "seed": s, "prior_level": lev,
                "n_replicas": 22, "n_sweeps": 180, "burn_in": 90,
                "ds_kwargs": dict(N=20, C_train=4, n_seen=14, topology="scale_free", avg_deg=2.2, feedback_prob=0.10, obs_noise=0.008, use_sde_cells=False),
            })

    print(f"Dispatching {len(jobs)} jobs across 4 spawn workers (OMP_NUM_THREADS=1)...", flush=True)
    raw = []
    ctx = mp.get_context("spawn")
    with ProcessPoolExecutor(max_workers=4, mp_context=ctx) as ex:
        fut_map = {ex.submit(_run_job, j): j for j in jobs}
        done = 0
        for fut in as_completed(fut_map):
            res = fut.result()
            raw.append(res)
            done += 1
            er = res["diag"]["energy"]["max_rhat"] if res["diag"] else float("nan")
            msw = res["diag"]["min_swap_rate"] if res["diag"] else float("nan")
            rt = res["diag"]["round_trips"] if res["diag"] else 0
            print(
                f"  [{done:2d}/{len(jobs)}] {res['exp']}/{res['sub']} seed={res['seed']} "
                f"done in {res['elapsed_s']:.1f}s | E-Rhat={er:.3f}, min_swap={msw:.2f}, rt={rt}",
                flush=True,
            )

    # Sort deterministically and aggregate
    raw.sort(key=lambda x: (x["exp"], x["sub"], x["seed"]))

    out = {
        "exp1": {
            "exp1_N15_sf": {"methods": {k: [] for k in ["Zero", "MeanShift", "Adjoint_L1", "Nonlinear_IFT", "EngineI_SS", "EngineII_PT_v3", "EngineII_PT_v3_DA"]}, "diagnostics": [], "pooled_unseen_skill": {}},
            "exp1_N30_mod": {"methods": {k: [] for k in ["Zero", "MeanShift", "Adjoint_L1", "Nonlinear_IFT", "EngineI_SS", "EngineII_PT_v3", "EngineII_PT_v3_DA"]}, "diagnostics": [], "pooled_unseen_skill": {}},
        },
        "exp2": {"methods": {k: [] for k in ["MeanShift", "Adjoint_L1", "Nonlinear_IFT", "EngineII_PT_v3"]}, "diagnostics": [], "pooled_unseen_skill": {}},
        "exp3": {"methods": {f"PT_v3_fb={fp:.1f}": [] for fp in (0.0, 0.5, 1.0)}, "diagnostics": {f"PT_v3_fb={fp:.1f}": [] for fp in (0.0, 0.5, 1.0)}, "pooled_unseen_skill": {}},
        "exp4": {"methods": {k: [] for k in ["H0_no_prior", "H1_presence", "H2_signed"]}, "diagnostics": {k: [] for k in ["H0_no_prior", "H1_presence", "H2_signed"]}, "pooled_unseen_skill": {}},
    }

    for r in raw:
        ek, sk = r["exp"], r["sub"]
        if ek == "exp1":
            for mn, rec in r["recs"].items():
                out["exp1"][sk]["methods"][mn].append(rec)
            out["exp1"][sk]["diagnostics"].append(r["diag"])
        elif ek == "exp2":
            for mn, rec in r["recs"].items():
                out["exp2"]["methods"][mn].append(rec)
            out["exp2"]["diagnostics"].append(r["diag"])
        elif ek == "exp3":
            out["exp3"]["methods"][sk].append(r["recs"][sk])
            out["exp3"]["diagnostics"][sk].append(r["diag"])
        elif ek == "exp4":
            out["exp4"]["methods"][sk].append(r["recs"][sk])
            out["exp4"]["diagnostics"][sk].append(r["diag"])

    for sk in ("exp1_N15_sf", "exp1_N30_mod"):
        blk = out["exp1"][sk]
        for mn, recs in blk["methods"].items():
            blk["pooled_unseen_skill"][mn] = _pooled_summary(recs)
        _summarize_table(f"Experiment 1: {sk} (v3, 3 seeds, lam_w_l2=0.15)", blk["methods"], blk["diagnostics"])

    for mn, recs in out["exp2"]["methods"].items():
        out["exp2"]["pooled_unseen_skill"][mn] = _pooled_summary(recs)
    _summarize_table("Experiment 2: Weak-Coupling / High-Noise Regime (v3, N=15, 3 seeds)", out["exp2"]["methods"], out["exp2"]["diagnostics"])

    for mn, recs in out["exp3"]["methods"].items():
        out["exp3"]["pooled_unseen_skill"][mn] = _pooled_summary(recs)
    _summarize_table("Experiment 3: Reciprocity Ablation (v3, N=15 ER, 3 seeds)", out["exp3"]["methods"])
    for sk, dl in out["exp3"]["diagnostics"].items():
        passed = sum(1 for d in dl if d["energy"]["max_rhat"] <= 1.05)
        print(f"  {sk}: E-Rhat={[round(d['energy']['max_rhat'],3) for d in dl]} (pass {passed}/{len(dl)}), min_swap={[round(d['min_swap_rate'],2) for d in dl]}, rt={[d['round_trips'] for d in dl]}")

    for mn, recs in out["exp4"]["methods"].items():
        out["exp4"]["pooled_unseen_skill"][mn] = _pooled_summary(recs)
    _summarize_table("Experiment 4: Weinreb Unseen-Target Transition (v3, N=20, H0->H1->H2, 5 seeds)", out["exp4"]["methods"])
    for sk, dl in out["exp4"]["diagnostics"].items():
        passed = sum(1 for d in dl if d["energy"]["max_rhat"] <= 1.05)
        print(f"  {sk}: E-Rhat={[round(d['energy']['max_rhat'],3) for d in dl]} (pass {passed}/{len(dl)}), min_swap={[round(d['min_swap_rate'],2) for d in dl]}, rt={[d['round_trips'] for d in dl]}")

    elapsed = time.time() - t0
    out["total_elapsed_s"] = elapsed
    os.makedirs(os.path.join(PROJECT_ROOT, "results"), exist_ok=True)
    path = os.path.join(PROJECT_ROOT, "results/virtual_cell_v3_theory.json")
    with open(path, "w") as f:
        json.dump(out, f, indent=2)
    print(f"\nCompleted full v3 theoretical study in {elapsed:.1f}s -> {path}")


if __name__ == "__main__":
    main()
