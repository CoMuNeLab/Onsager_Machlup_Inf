---
description: Project overview, Bayesian SDE/MDL inference methodology, codebase conventions, and manuscript guardrails for InferenceBio.
---

# InferenceBio — Project Overview & Technical Reference

## 1. Project Overview & Framing

- **Manuscript:** *"Resolving Structural Uncertainty in Stochastic Dynamical Systems via Ensemble-Based Bayesian Inference"*
- **Authors:** Francesco Zambelli (Corresponding), Valeria D'Andrea, Manlio De Domenico (Corresponding).
  *(Note: `README.md` currently contains a typo `"Vincenzo D'Andrea"` — always use **Valeria D'Andrea**.)*
- **Repositories & Venues:**
  - GitHub: `https://github.com/CoMuNeLab/Onsager_Machlup_Inf`
  - Zenodo: `10.5281/zenodo.23391621`
  - Target Journal: *Journal of the Royal Society Interface* (ScholarOne); Preprint: arXiv (`cond-mat.dis-nn`; cross-lists: `stat.ML`, `physics.data-an`, `q-bio.QM`).
- **Narrative Scope Guardrail:** Frame the project around **complex stochastic dynamical systems** (e.g., macroscopic population, neural, and biological dynamics), **not** exclusively Gene Regulatory Networks (GRNs). Legacy code identifiers (`gene_expr`, `GeneExprBlockState`) retain GRN naming, and DREAM4 benchmarks were removed from the paper.

---

## 2. Mathematical & Methodological Core

### Generative Continuous-Time SDE Model
The system of $N$ interacting nodes evolves via a bounded non-linear SDE with multiplicative Cox-Ingersoll-Ross (CIR) noise:

$$dx_i = \left(-\gamma x_i + V \sigma\!\left(\sum_{j=1}^N W_{ij} x_j\right)\right) dt + \sqrt{2 D x_i}\, dW_i(t), \qquad \sigma(m) = \frac{1}{1 + e^{-m}}$$

*(Note on the noise constant factor of 2 between `simulator.py` / `predict_knockout.jl` and `gene_expr_ext.hh`: see Section 5.)*

### Onsager-Machlup Path-Integral Likelihood & Exact CIR Moments
For observed transition pairs $(\mathbf{x}_{t_m}, \mathbf{x}_{t_m + \Delta t})$, the likelihood factorizes across nodes and transitions as a Gaussian conditional transition density, acting mathematically as an **Onsager-Machlup quasi-potential** for non-equilibrium paths (no stationarity assumption required):

1. **Exact Analytical CIR Moments (default, `use_em_likelihood=False` in `gene_expr/gene_expr_ext.hh`):**
   Under a zero-order hold on the network input $m_i(t) = \sum_j W_{ij} x_j(t)$ over $[t, t+\Delta t]$, the node SDE reduces to a linear CIR process with steady-state asymptote $\mu_\infty = \frac{V \sigma(m_i)}{\gamma}$:
   - Exact mean: $\mu(t+\Delta t) = \mu_\infty + \big(x_i(t) - \mu_\infty\big) e^{-\gamma \Delta t}$
   - Exact variance (via Itô Isometry):
     $$\Sigma(t+\Delta t) = \frac{2D}{\gamma}\big(x_i(t) - \mu_\infty\big)\big(e^{-\gamma \Delta t} - e^{-2\gamma \Delta t}\big) + \frac{D \mu_\infty}{\gamma}\big(1 - e^{-2\gamma \Delta t}\big)$$
2. **Euler-Maruyama Likelihood (`use_em_likelihood=True`):**
   $\mu = x_i + (-\gamma x_i + V \sigma(m_i))\Delta t$, $\Sigma = 2 D x_i \Delta t$. Empirically achieves comparable topological accuracy to exact CIR even at larger $\Delta t$ because the global kinetic optimizer absorbs discretization bias, though exact CIR prevents mean overshoot and variance blow-up.
3. **C++ Numerical Guardrails (`gene_expr/gene_expr_ext.hh`):**
   - Kinetic parameters are stored in log-space: `theta = [log(gamma), log(V), log(D)]`, clamped to `[-15.0, 15.0]`.
   - States are clamped to `x_safe = max(0.01, x)` to prevent division by zero or invalid variances.

### Non-Parametric MDL Structural Prior & SBM (`graph-tool`)
Built on Tiago Peixoto's `graph_tool.inference.DynamicsBlockStateBase`, the hierarchical prior penalizes complexity via **weight quantization** rather than LASSO shrinkage:

$$P(\mathbf{W} \mid \lambda, \Delta) = \sum_{z, K, \mathbf{A}, E} P(\mathbf{W} \mid z, \mathbf{A})\, P(z \mid \lambda, \Delta, K)\, P(K \mid \mathbf{A})\, P(\mathbf{A} \mid E)\, P(E)$$

- **Sparsity (`P(A | E)`):** Uniform over topologies with $E$ edges, $1 / \binom{N^2}{E}$, favoring sparse graphs.
- **Parameter Reuse (`P(W | z, A)`):** Multinomial term $\propto \frac{\prod_k m_k!}{E!}$ incentivizes grouping edges into a small finite vocabulary of $K$ discrete weight categories $z = \{z_1, \dots, z_K\}$.
- **Magnitude Control (`P(z | lambda, Delta, K)`):** Quantized Laplace prior $\propto e^{-\lambda \sum_k |z_k|}$ prevents divergence without shrinking active weights toward zero.
- **SBM:** Optional degree-corrected Stochastic Block Model captures modular / hub structure to further reduce description length.

### Block-Coordinate Optimization (`inference_pipeline/inference/mcmc_engine.py`)
1. **Discrete Structure + Weight Categories (Stochastic):** `state.mcmc_sweep(niter=10, theta=0, beta=beta)` runs Metropolis-Hastings sweeps using sub-quadratic $O(N \log^2 N)$ `NN_Descent` edge proposals plus merge/split/bisection moves on weight categories.
2. **Global Kinetic Parameters (Deterministic):** `optimize_global_theta(state)` runs Nelder-Mead (`maxiter=30`) over shared global $\theta = \{\log \gamma, \log V, \log D\}$ across all nodes to minimize `state.entropy()` (description length).
3. **Standard Protocol:** Initialize with ~5% random edges (avoids empty-graph traps), run `n_burnin=50` sweeps, then collect `n_samples=100` ensemble samples (`theta_mode="global"`).

---

## 3. Key Empirical Findings & Boundary Conditions

- **Global vs. Local `theta`:** Globally sharing $\theta$ is crucial. Per-node $\theta_i$ (`theta_mode="local"`) induces kinetic/topological degeneracy ($\gamma_i \sim V_i$ equilibrium ridge, $|m_i| \gg 1$ sigmoid saturation, $V_i W_{ij}$ linear indeterminacy), degrading AUPRC (`0.5 ± 0.2` vs. `0.8 ± 0.1` for global) and increasing false positives.
- **Transient vs. Stationary Regimes:** Non-equilibrium transient windows ($t \in [0, 3]$) provide directional causal information; stationary windows ($t \in [10, 15]$) fail to disambiguate correlated nodes.
- **Sampling (`M`, `dt`) & Topology Scaling:** Intermediate $\Delta t$ maximizes AUPRC. When $\Delta t$ is too large for the discrete approximation, increasing $M \to \infty$ paradoxically degrades AUPRC by converting discretization error into high-confidence false positives. Scale-Free (Price) hubs act as dynamical anchors up to $N=100$, whereas Erdős-Rényi (ER) graphs yield cleaner weight inference at small scale ($N \le 20$) but degrade rapidly as average degree $k \approx pN$ grows.
- **Ensemble vs. MAP for Perturbations:** Marginalizing over the MCMC posterior ensemble outperforms the single MAP estimate on *in silico* node ablation ($\rho = 0.983$ vs. $\rho = 0.800$) and captures multimodal steady-state shifts evaluated via KDE log-likelihood (`evaluate_multimodal_kde`).
- **9 Benchmarking Baselines:** Outperforms dynGENIE3, Sparse ODE (Lasso), Elastic Net VAR, Granger Causality, PCMCI, Dynamic Bayesian Networks, GP-ODEs, PySINDy, and Neural ODEs on topological recovery (`AUPRC = 0.83 ± 0.05`) with minimal train/test MSE gap ($\Delta \approx 0.004 \pm 0.004$).
- **Model Mismatch Robustness (Wilson-Cowan):** Tested on $N=10$ ER ($p=0.15$) Wilson-Cowan neural rate dynamics ($\tau = 2.0$, $I = -1.5$, additive Gaussian noise $\sigma = 0.05$, perturbation $\Delta I_{ko} = +5.0$): achieves `AUPRC = 0.60`, `AUROC = 0.70`, weight Spearman $\rho = 0.70$, and perturbation $\rho_{\text{ens}} = 0.47$ vs. $\rho_{\text{map}} = 0.31$.

---

## 4. Codebase Architecture & Commands

- **Environment:** Conda env `gt` (`/home/francesco/anaconda3/envs/gt`, Python 3.12 + `graph-tool`) and Julia (`DifferentialEquations`, `Plots`, `Statistics`, `LinearAlgebra`).
- **`gene_expr/` (C++ / Boost.Python extension):**
  - `gene_expr_ext.hh` (`GeneExprState::log_P`), `gene_expr_ext.cc` (`libgene_expr_ext`), `__init__.py` (`GeneExprBlockState`), `Makefile`.
  - Build command: `cd gene_expr && make` (produces `libgene_expr_ext.so`).
- **`inference_pipeline/` (Core Python + Julia modules):**
  - `data_generation/network_generator.py`: `generate_scale_free_W`, `generate_erdos_renyi_W` (DAGs enforcing `src < tgt`).
  - `data_generation/simulator.py`: `simulate_realistic_pairs` (Euler-Maruyama synthetic trajectories and transition pairs).
  - `inference/mcmc_engine.py`: `optimize_global_theta`, `run_burn_in`, `run_posterior_sampling`, `compute_ensemble_stats`.
  - `inference/reconstruction_metrics.py`: `evaluate_topology` (AUROC, AUPRC, AUPRC Ratio/Norm), `calculate_rbo`, `evaluate_weights` (MSE, Pearson, Spearman, RBO, Wasserstein $W_1$).
  - `prediction/perturbation_metrics.py`: `evaluate_shift_correlation`, `evaluate_calibration`, `evaluate_multimodal_kde`.
  - `prediction/export_utils.py` & `prediction/predict_knockout.jl`: Binary export and Julia `SOSRI()` ensemble SDE perturbation simulator.
- **Notebooks, Scripts & Tests:**
  - Notebooks: `Main_Pipeline.ipynb`, `Grid_Search_Analysis.ipynb`, `Wilson_Cowan_Inference_Benchmark.ipynb`.
  - Scripts: `scripts/benchmarking/`, `scripts/analysis/`, `scripts/grid_search/`.
  - Unit tests: `python scripts/analysis/tests/test_evaluation_metrics.py` and `python scripts/analysis/tests/test_gene_expr_inference.py`.
- **Manuscript & Submission (`text/`):**
  - `text/submission/main.tex` (`revtex4-1`, flattened figure paths), `text/SM.tex`, `text/arxiv.tex` + `text/arxiv.bbl` (single merged file with `\onecolumngrid` SM and `S`-prefixed counters, pure ASCII), `text/response_to_reviewers.tex`.

---

## 5. Critical Pitfalls & Conventions

1. **Adjacency Matrix Orientation:** `W[i, j]` encodes the directed edge $j \to i$ (`W[target, source]`), consistent with `np.dot(W, x)` and `W_curr[int(e.target()), int(e.source())]`. Python writes C-order `.bin` arrays (`(N_samples, N, N)`), while Julia (`predict_knockout.jl`) reads Fortran-order and transposes slices (`permutedims(..., (2, 1))`).
2. **Diffusion Constant Factor of 2:** `simulator.py` and `predict_knockout.jl` simulate noise with `sqrt(D_base * max(x, 0.01)) dW`, whereas `gene_expr_ext.hh` implements `sqrt(2 * D * x_safe) dW`. Therefore, `D_state = D_base / 2` (consistent with `D_base = 0.05` vs `D = 0.02`–`0.025`).
3. **Submission Portal Quirks:**
   - **ScholarOne (Royal Society Interface):** TeX Live 2021 parser drops custom `.rtx` files; always use native `revtex4-1` without uploading custom `.cls`/`.rtx` files, and upload `biblio.bib`.
   - **arXiv:** Does not run BibTeX; upload `arxiv.bbl` matching `arxiv.tex`, include `\pdfoutput=1`, flatten figure paths, and strip Unicode punctuation (`—`, `–`, smart quotes) to ASCII.
4. **Outdated `README.md` Paths:** `README.md` still references old directory names (`sim/`, `io/`, `gene_expr/setup.py`); the actual paths are `inference_pipeline/data_generation/`, `inference_pipeline/prediction/export_utils.py`, and `gene_expr/Makefile`.
