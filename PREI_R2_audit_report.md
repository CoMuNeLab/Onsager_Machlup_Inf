# PREI `r40 / R2` & `HYBRID R1` — Audit and Verification Report

**Date:** 2026-12-17  
**Dossier audited:** [PREI_STUDENT_r40_R2](file:///home/francesco/Universita/PhD/PROJECTS/InferenceBio/PREI_STUDENT_r40_R2) (following [LEGGIMI.md §4](file:///home/francesco/Universita/PhD/PROJECTS/InferenceBio/PREI_STUDENT_r40_R2/LEGGIMI.md#L69-L71) and [AUDIT_R2.md](file:///home/francesco/Universita/PhD/PROJECTS/InferenceBio/PREI_STUDENT_r40_R2/AUDIT_R2.md))

---

## 1. Environment, Verification Results & Anomalies

### Execution Environment
To keep [PREI_STUDENT_r40_R2](file:///home/francesco/Universita/PhD/PROJECTS/InferenceBio/PREI_STUDENT_r40_R2) untouched, the replay was executed in an isolated Python 3.12 virtual environment outside the dossier:

- **OS / Kernel:** Linux `6.8.0-149-generic` (`x86_64`, Ubuntu 22.04)
- **Python:** `3.12.4` (Anaconda, GCC 11.2.0)
- **Replay packages:** `numpy==2.3.5`, `pandas==2.2.3` (from [requirements-replay.txt](file:///home/francesco/Universita/PhD/PROJECTS/InferenceBio/PREI_STUDENT_r40_R2/requirements-replay.txt)) + `scipy==1.15.3` (matching the cluster SciPy version in [AUDIT_R2.md](file:///home/francesco/Universita/PhD/PROJECTS/InferenceBio/PREI_STUDENT_r40_R2/AUDIT_R2.md#L37))
- **Command:** `bash verifica.sh --replay` (exit code `0`)

### Verification Summary vs. `VERIFICA_ATTESA.txt`
The full stdout of `bash verifica.sh --replay` matched [VERIFICA_ATTESA.txt](file:///home/francesco/Universita/PhD/PROJECTS/InferenceBio/PREI_STUDENT_r40_R2/VERIFICA_ATTESA.txt) **byte-for-byte**.

| Check | Outcome | Observed Result |
| :--- | :---: | :--- |
| Dossier `SHA256SUMS` & all 15 `.zip` CRC / internal `MANIFEST.sha256` | **PASS** | 15/15 archives OK (`evidence/`, `launch/`, `master/`, `results/`) |
| R2 source & input cross-check (`PREI_12CPU_R2.zip` vs `PREI_summary(1).zip`) | **PASS** | `9/9` source hashes match `config.json`; `72/72` `observed.npz` hashes match `inputs.sha256` and `freeze_{120,480,1320}.sha256` (936 entries each) |
| GT source integrity (`BRIDGE`, `PILOT`, `HYBRID`) | **PASS** | Exact source match between `launch/` and `results/` archives |
| R2 deterministic dataset regeneration ([inputs_r2.py](file:///home/francesco/Universita/PhD/PROJECTS/InferenceBio/PREI_STUDENT_r40_R2/tools/inputs_r2.py)) | **PASS** | `144 / 144` SHA-256 matches (`72` `observed.npz` + `72` `sealed/*.npz`), `72/72` zero-prediction RMSE checks, descriptive AP `[0.53493102, 0.76938933]` |
| `BRIDGE` replay (`PREI_GT_R1/replay.py`) | **PASS** | `240` cases, `960` response matrices recomputed, max abs diff `1.665e-16` (`bp_unconverged: 53` at 12 iters; `0` unconverged after 200 iters, `max_change: 1.415e-05`) |
| `PILOT` & `HYBRID` skill recalculation ([audit.py](file:///home/francesco/Universita/PhD/PROJECTS/InferenceBio/PREI_STUDENT_r40_R2/tools/audit.py)) | **PASS** | `1830` PILOT skills + `900` HYBRID skills = **`2730`** skills verified; `60/60` HYBRID `gt_prei_mc < gt_mc` confirmed |
| LITE r40 catalog & provenance (`verify_lite.py`) | **PASS** | `status: PASS`, `1502` files, `1822` catalog mappings, `1861` provenance rows, fingerprint `6d47602fa826ff68436d90368eb8aeba31d7690eb6584f93cee15563ee4e97fa` |

### Anomalies & Packaging Notes
1. **Missing `scipy` in `requirements-replay.txt`:** Running `bash verifica.sh --replay` in a clean venv containing only [requirements-replay.txt](file:///home/francesco/Universita/PhD/PROJECTS/InferenceBio/PREI_STUDENT_r40_R2/requirements-replay.txt) (`numpy==2.3.5`, `pandas==2.2.3`) fails with `ModuleNotFoundError: No module named 'scipy'` because [inputs_r2.py](file:///home/francesco/Universita/PhD/PROJECTS/InferenceBio/PREI_STUDENT_r40_R2/tools/inputs_r2.py) imports `design.simulate` $\to$ `kernel.py` (`from scipy.special import gammaln`). Adding `scipy==1.15.3` resolved this cleanly.
2. **Historical MCMC chains absent:** As documented in [LEGGIMI.md](file:///home/francesco/Universita/PhD/PROJECTS/InferenceBio/PREI_STUDENT_r40_R2/LEGGIMI.md#L7) and [AUDIT_R2.md](file:///home/francesco/Universita/PhD/PROJECTS/InferenceBio/PREI_STUDENT_r40_R2/AUDIT_R2.md#L10), `PREI_summary(1).zip` stores aggregated CSVs and `freeze_*.sha256` hashes, not the raw per-fit MCMC trajectories/checkpoints. Replay verifies summary consistency and dataset regeneration, not step-by-step historical chain draws.
3. **L1 optimizer local stationarity (`353/360`):** In `stage_1320/L1.csv`, `353/360` total fits reached `converged == True` (`360/360` had `line_search_ok == True`), and `72/72` selected `L1_H4` (`level == 4`) fits reported `converged == True` (though max gradient stationarity norm across all 360 rows was `0.1101`, median `0.0177`, with `0/360` below `1e-6`).
4. **BRIDGE BP non-convergence at 12 iterations:** `53/240` (`bp_unconverged: 53`) equilibrium cavity checks did not converge within 12 iterations (`PREI_BRIDGE_R1_feedback.zip` flags: `138`), dropping to `0` after 200 iterations (`max_change = 1.415e-05`).

---

## 2. Reconstructed R2 Results on Unseen Targets (`ignoti`)

*(Source: `results/PREI_summary(1).zip`, `n = 36` paired synthetic networks per regime, `N = 40` nodes, `34` seen targets across `4` contexts, `6` unseen targets in a `5th` context.)*

### Mean Unseen-Target Skill and Edge AP Across CPU Budgets (`stage_120`, `stage_480`, `stage_1320`)

| Method | Weak Unseen `120s` | Weak Unseen `480s` | Weak Unseen `1320s` | Weak AP `1320s` | Strong Unseen `1320s` | Strong AP `1320s` | Known `1320s` (Weak / Strong) |
| :--- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| `zero` | `0.0000` | `0.0000` | `0.0000` | `0.1282` | `0.0000` | `0.1282` | `0.0000` / `0.0000` |
| **`L1_H4`** | `0.4181` | `0.4181` | **`0.4181`** | `0.9533` | **`0.9368`** | `0.9847` | `0.9239` / `0.9967` |
| `H0` | `-0.4603` | `-0.2882` | `-0.2047` | `0.1691` | `0.9569` | `0.9782` | `0.8241` / `0.9981` |
| `H1` | `-0.4387` | `-0.3178` | `-0.2440` | `0.6175` | `0.9804` | `0.9945` | `0.8648` / `0.9984` |
| `H2` | `-0.2888` | `-0.1525` | `-0.1088` | `0.6413` | `0.9790` | `0.9940` | `0.8689` / `0.9984` |
| `H3` | `-0.5730` | `-0.6225` | `-0.5825` | `0.9772` | `0.9913` | `0.9995` | `0.9309` / `0.9987` |
| **`H4`** | `-0.2221` | `-0.3723` | **`-0.3873`** | `0.9778` | **`0.9916`** | `0.9997` | `0.9351` / `0.9987` |
| **`H5G`** | `0.5762` | `0.5929` | **`0.5938`** | `0.9992` | **`0.9956`** | `1.0000` | `0.9689` / `0.9992` |
| **`H5M`** | `0.5582` | `0.5863` | **`0.5977`** | `0.9992` | **`0.9966`** | `1.0000` | `0.9692` / `0.9993` |
| `OPT_H4` | `-1.2863` | `-1.2863` | `-1.2863` | `0.7359` | `0.9718` | `0.9813` | `0.9132` / `0.9970` |
| `OPT_H5G` | `0.4244` | `0.4244` | `0.4244` | `0.9855` | `0.9830` | `0.9932` | `0.9567` / `0.9979` |
| `OPT_H5M` | `0.4105` | `0.4105` | `0.4105` | `0.9830` | `0.9842` | `0.9936` | `0.9570` / `0.9979` |

### Paired Contrasts on Unseen Targets (`stage_1320`, `n = 36` networks)

| Regime | Contrast (`A - B`) | Mean $\Delta$ | 95% Bootstrap CI | Wins (`A > B`) |
| :--- | :--- | ---: | :---: | :---: |
| **Strong** (primary) | `H5M - L1_H4` | **`+0.0597`** | `[+0.0518, +0.0681]` | **36 / 36** |
| **Strong** (primary) | `H5G - L1_H4` | **`+0.0588`** | `[+0.0511, +0.0670]` | **36 / 36** |
| **Strong** | `H5M - H4` | `+0.0050` | `[+0.0041, +0.0060]` | 36 / 36 |
| **Strong** | `H5G - H4` | `+0.0040` | `[+0.0031, +0.0050]` | 33 / 36 |
| **Strong** | `H5G - H5M` | `-0.0009` | `[-0.0014, -0.0005]` | 11 / 36 |
| **Weak** (robustness) | `H5M - L1_H4` | **`+0.1796`** | `[+0.1349, +0.2240]` | **32 / 36** |
| **Weak** (robustness) | `H5G - L1_H4` | **`+0.1758`** | `[+0.1341, +0.2173]` | **31 / 36** |
| **Weak** | `H5M - H4` | `+0.9850` | `[+0.8761, +1.0885]` | 36 / 36 |
| **Weak** | `H5G - H4` | `+0.9812` | `[+0.8692, +1.0874]` | 36 / 36 |
| **Weak** | `H5G - H5M` | `-0.0038` | `[-0.0203, +0.0126]` | 14 / 36 |

### Breakdown by Network Family (`stage_1320`, `n = 12` per family)

| Regime | Family | `H4` Skill (AP) | `H5G` Skill (AP) | `H5M` Skill (AP) | `L1_H4` Skill (AP) | `H5M - L1_H4` Wins |
| :--- | :--- | ---: | ---: | ---: | ---: | :---: |
| **Strong** | `regular` | `0.9918` (`0.9994`) | `0.9967` (`1.0000`) | `0.9974` (`1.0000`) | `0.9335` (`0.9857`) | 12 / 12 |
| **Strong** | `modular` | `0.9916` (`0.9997`) | `0.9960` (`1.0000`) | `0.9968` (`1.0000`) | `0.9302` (`0.9827`) | 12 / 12 |
| **Strong** | `smallworld` | `0.9915` (`0.9999`) | `0.9942` (`1.0000`) | `0.9955` (`1.0000`) | `0.9468` (`0.9857`) | 12 / 12 |
| **Weak** | `regular` | `-0.1086` (`0.9797`) | `0.6336` (`0.9975`) | `0.6230` (`0.9976`) | `0.4274` (`0.9549`) | 11 / 12 |
| **Weak** | `modular` | `-0.5875` (`0.9704`) | `0.5390` (`1.0000`) | `0.5425` (`1.0000`) | `0.4156` (`0.9464`) | 10 / 12 |
| **Weak** | `smallworld` | `-0.4659` (`0.9832`) | `0.6089` (`1.0000`) | `0.6275` (`1.0000`) | `0.4112` (`0.9587`) | 11 / 12 |

**Key takeaway:** In the weak regime, `H4` ranks true edges well (`AP = 0.9778`) yet fails badly on response prediction (`skill = -0.3873`, worse than predicting zero), because `AP` ignores weight signs and magnitudes. Replacing the flat `L0` prior with the dyadic reciprocity/weight-class prior (`H5G`/`H5M`) lifts weak unseen skill by `+0.98` over `H4` and `+0.18` over `L1_H4`, with `H5M` and `H5G` statistically indistinguishable in the weak regime (`delta = -0.0038`, CI crosses `0`).

---

## 3. Why `0/504` Gate Convergence Limits Posterior Conclusions

*(Source: `stage_1320/diagnostics.csv`, 504 fits = 72 datasets $\times$ 7 arms; strict gates require `rhat <= 1.01`, `bulk >= 400`, `tail >= 400`, no missing diagnostics, and no constant coordinates.)*

| Regime | Arm | `rhat` (Med / Max) | `struct_rhat` (Med / Max) | `bulk` ESS (Min / Med) | `tail` ESS (Min / Med) | `min_swap` (Med) | Gates Passed (`gate` / `pred_gate`) |
| :--- | :--- | ---: | ---: | ---: | ---: | ---: | :---: |
| **Strong** | `H4` | `1.568` / `1.963` | `5.036` / `5.61e15` | `5.544` / `7.209` | `10.566` / `11.203` | `0.401` | `0/36` / `0/36` |
| **Strong** | `H5G` | `1.585` / `2.274` | `6.549` / `5.61e15` | `5.055` / `6.870` | `10.295` / `10.949` | `0.522` | `0/36` / `0/36` |
| **Strong** | `H5M` | `1.548` / `1.847` | `4.176` / `5.61e15` | `5.818` / `7.086` | `10.555` / `11.155` | `0.528` | `0/36` / `0/36` |
| **Weak** | `H4` | `1.086` / `1.328` | `1.086` / `1.329` | `9.817` / `34.920` | `25.756` / `53.264` | `0.581` | `0/36` / `0/36` |
| **Weak** | `H5G` | `1.102` / `1.555` | `1.098` / `1.693` | `7.051` / `29.574` | `17.078` / `40.309` | `0.668` | `0/36` / `0/36` |
| **Weak** | `H5M` | `1.077` / `1.487` | `1.091` / `1.629` | `7.564` / `45.882` | `20.414` / `52.362` | `0.673` | `0/36` / `0/36` |

*(Across all 7 arms `H0`–`H5M`: `0 / 504` pass `gate` and `0 / 504` pass `pred_gate`.)*

**Why this limits conclusions:**
1. **Multi-basin trapping (especially in `strong`):** The 4 parallel-tempering groups start from 4 distinct anchor initializations (`anchors()` in `fit.py`), and `BETAS = geomspace(1.0, 0.8, 5)` spans a narrow inverse-temperature range (`[1.0, 0.8]`). Consequently, in the strong regime `rhat ~ 1.55–1.93`, `struct_rhat ~ 4.2–7.5` (and hits `5.61e15` where some chains freeze on constant coordinates), and `bulk ESS` is only **`5.6–7.2`**—each group explores only its local mode without mixing across the posterior.
2. **Point prediction vs. posterior inference:** `H5M`/`H5G` can still beat `OPT_H5M`/`OPT_H5G` and `L1_H4` at finite CPU budget (1,320 s) via local averaging around good modes, **but** we cannot claim calibrated posterior credible intervals, reliable edge posterior inclusion probabilities, or full exploration of the equivalence class of plausible networks.

---

## 4. `HYBRID R1` Analysis (`15` Networks as Independent Units)

*(Source: `results/PREI_HYBRID_R1_feedback_20261217_090921_34c7e8d5620e.zip`; `15` independent networks across `3` families (`BA`, `ER`, `SBM`, 5 each) $\times$ `2` regimes (`weak`, `strong`) $\times$ `2` spontaneous sample sizes (`n = 256`, `1024`) = `60` paired evaluations.)*

### Mean Skill Across Methods (`n = 15` networks per cell)

| Method | Strong `256` | Strong `1024` | Weak `256` | Weak `1024` |
| :--- | ---: | ---: | ---: | ---: |
| `gt_budget_mc` (GT + 512 more spontaneous) | `0.9725` | `0.9756` | `0.4950` | `0.8767` |
| `gt_mc` (GT on initial `n` spontaneous) | `0.7458` | `0.9737` | `-0.0212` | `0.7084` |
| `gt_clipped_mc` (GT projected to PREI cap) | `0.7193` | `0.8682` | `-0.0212` | `0.7049` |
| **`gt_prei_mc`** (GT + PREI ridge on 512 pert) | `0.6059` | `0.6781` | `-0.1777` | `0.5204` |
| **`joint_mc`** (L1 logistic: `n` spont + 512 pert) | `0.7317` | `0.8532` | `0.3378` | `0.5919` |
| **`obs_budget_mc`** (L1 logistic: `n+512` spont) | `0.7366` | `0.8558` | `0.3499` | `0.6009` |
| **`pert_budget_mc`** (L1 logistic: `n+512` pert) | `0.7321` | `0.8517` | `0.3312` | `0.5870` |
| `prei_mc` (PREI ridge on 512 pert only) | `0.0466` | `0.0466` | `-0.1667` | `-0.1667` |
| `oracle_mc` | `0.9917` | `0.9917` | `0.9908` | `0.9908` |

### Key Paired Contrasts (Per Cell `n = 15` and Aggregated Per Network `n = 15`)

#### A. `gt_prei_mc` vs. `gt_mc` (and `gt_clipped_mc`, `gt_budget_mc`)
| Contrast (`A - B`) | Strong `256` (`n=15`) | Strong `1024` (`n=15`) | Weak `256` (`n=15`) | Weak `1024` (`n=15`) | Network-Avg (`n=15`) |
| :--- | ---: | ---: | ---: | ---: | ---: |
| `gt_prei_mc - gt_mc` | `-0.1399` (`0/15` wins) | `-0.2956` (`0/15` wins) | `-0.1565` (`0/15` wins) | `-0.1880` (`0/15` wins) | **`-0.1950` (`0/15` wins)** |
| `gt_prei_mc - gt_clipped_mc` | `-0.1134` (`0/15` wins) | `-0.1901` (`0/15` wins) | `-0.1565` (`0/15` wins) | `-0.1845` (`0/15` wins) | **`-0.1611` (`0/15` wins)** |
| `gt_prei_mc - gt_budget_mc` | `-0.3666` (`0/15` wins) | `-0.2975` (`0/15` wins) | `-0.6727` (`0/15` wins) | `-0.3563` (`0/15` wins) | **`-0.4233` (`0/15` wins)** |

- **Consistency across families (`BA`, `ER`, `SBM`, 5 networks each):** `gt_prei_mc` loses **0/5** in every single `(family, regime, size)` subgroup (`0/60` overall) against `gt_mc`, `gt_clipped_mc`, and `gt_budget_mc`.
- **Mechanism of degradation:** Two distinct penalties hurt `gt_prei_mc`:
  1. Projecting `4 * J_GT` onto PREI's `L1 <= 3.75` row cap alone drops strong `1024` skill from `0.9737` (`gt_mc`) to `0.8682` (`gt_clipped_mc`).
  2. Dense ridge MRA updating (`reg = 0.02`) introduces dense off-support noise and pulls weights away from the true sparse Ising couplings, dropping skill further to `0.6781` (and collapsing indirect weak-regime skill to `-5.2581` at `256` and `-4.2533` at `1024`).

#### B. `joint_mc` vs. `obs_budget_mc` (and `pert_budget_mc`, `gt_budget_mc`)
| Contrast (`A - B`) | Strong `256` (`n=15`) | Strong `1024` (`n=15`) | Weak `256` (`n=15`) | Weak `1024` (`n=15`) | Network-Avg (`n=15`) |
| :--- | ---: | ---: | ---: | ---: | ---: |
| `joint_mc - obs_budget_mc` | `-0.0050` (`4/15` wins) | `-0.0025` (`4/15` wins) | `-0.0122` (`5/15` wins) | `-0.0090` (`4/15` wins) | **`-0.0072` (`3/15` wins)** |
| `joint_mc - pert_budget_mc` | `-0.0005` (`7/15` wins) | `+0.0015` (`5/15` wins) | `+0.0066` (`10/15` wins) | `+0.0049` (`10/15` wins) | **`+0.0031` (`11/15` wins)** |
| `joint_mc - gt_budget_mc` | `-0.2408` (`0/15` wins) | `-0.1224` (`0/15` wins) | `-0.1572` (`0/15` wins) | `-0.2849` (`0/15` wins) | **`-0.2013` (`0/15` wins)** |

- **By family (`joint_mc - obs_budget_mc`):** Slight negative mean across all three families (`BA`: `4/20` wins; `ER`: `4/20` wins; `SBM`: `9/20` wins, slightly positive median only in `SBM` strong `1024` and weak `256`).
- **Interpretation:** Under the exact same kinetic logistic L1 likelihood and matched total transition count (`n + 512`), mixing spontaneous and perturbed transitions (`joint_mc`) offers **no systematic advantage** over using `n + 512` purely spontaneous transitions (`obs_budget_mc`), and slightly trails `obs_budget_mc` in 12/15 networks (likely because clamped nodes remove one output per perturbed step). Meanwhile, `graph-tool`'s `IsingGlauberBlockState` at equal spontaneous budget (`gt_budget_mc`) outperforms `joint_mc` on **15/15 networks** (`mean diff = -0.2013`).

---

## 5. Reproduction vs. New Fit vs. Real-Data Generalization

| Level | What Was Done / Possible Here | Boundaries & Caveats |
| :--- | :--- | :--- |
| **1. Numerical Verification & Replay** | **Completed** (`bash verifica.sh --replay`, exit `0`). All hashes, 144 R2 synthetic datasets, 960 BRIDGE matrices, and 2,730 PILOT/HYBRID skills verified. | Does **not** re-run MCMC chains (historical chains are not in the dossier). |
| **2. Executing a New Fit** | Supported via `run_R2.sh` (`PREI_12CPU_R2`) or `launch/PREI_HYBRID_R1.zip` with `graph-tool 4.6`. | Re-running `PREI_12CPU_R2` requires ~10–12 CPUs, 16 GB RAM, ~23 h budget; platform/RNG differences prevent bit-for-bit trajectory identity. |
| **3. Generalization to Real Data (e.g., Arc Virtual Cell Atlas)** | **Not directly validated.** R2 and HYBRID test synthetic `N = 40` systems only. | Three synthetic assumptions in `PREI_12CPU_R2/design.py` do **not** hold in real GRNs: (i) **100% reciprocal 5-regular graphs**, (ii) **gauge sign-balance** ($K_{ij} = g_i g_j |K_{ij}|$, positive cycle products), and (iii) **noisy unary/pair structural assays available on the 6 "unseen" targets** (`AP_U = 0.535`, `AP_{U+U^T} = 0.769`). Furthermore, `HYBRID` tested dense ridge (`reg=0.02`) + greedy `graph-tool` Ising, **not** `H5` or continuous-time SDE inference (`GeneExprBlockState`). |
