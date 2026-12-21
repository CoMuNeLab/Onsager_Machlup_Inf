# From Stochastic Dynamics to Virtual Cells
## Adapting `InferenceBio` for the Arc Virtual Cell Atlas & Virtual Cell Challenge

**Project:** `InferenceBio` (`Onsager_Machlup_Inf`)  
**Target Benchmark:** Arc Virtual Cell Atlas / Virtual Cell Challenge (zero-shot cross-context CRISPRi perturbation prediction, `cell-eval2`)  
**Date:** December 21, 2026  

---

This document explains how to extend `InferenceBio` from reconstructing stochastic dynamical networks on observed time series to predicting unseen gene perturbations in unseen cell lines from static single-cell snapshots. Rather than presenting a terse engineering checklist, it builds the proposal step by step: starting from the theory of `InferenceBio` (**Part I**), framing precisely what changes in the Virtual Cell setting (**Part II**), deriving the proposed mathematical approach alongside alternative possibilities (**Part III**), and detailing the computational framework, safeguards, and staged roadmap (**Part IV**).

---

# Part I — The Theory of `InferenceBio` (Where We Start)

## 1.1 The Generative Stochastic Dynamical Model

`InferenceBio` models a complex system of $N$ interacting variables (gene expression, neural activity, or macroscopic populations) as a continuous-time nonlinear stochastic differential equation (SDE) with bounded sigmoidal activation and multiplicative Cox–Ingersoll–Ross (CIR) noise:
$$dx_i = \left(-\gamma x_i + V\,\sigma\!\left(\sum_{j=1}^N W_{ij} x_j\right)\right)dt + \sqrt{2 D_{\text{state}} x_{i,\text{safe}}}\,dW_i(t), \qquad \sigma(m) = \frac{1}{1 + e^{-m}}.$$

Three modeling choices and codebase conventions are essential to carry forward cleanly:

- **Interaction orientation:** $W_{ij} = W[\text{target } i,\, \text{source } j]$ encodes the directed causal influence $j \to i$, matching matrix multiplication $\mathbf{W}\mathbf{x}$ and `W_curr[int(e.target()), int(e.source())]` in `inference_pipeline/inference/mcmc_engine.py`. The sign of $W_{ij}$ gives activation ($+$) or inhibition ($-$), and the total regulatory drive on node $i$ is $m_i = \sum_j W_{ij} x_j$.
- **Bounded production and degradation:** Linear decay $-\gamma x_i$ pulls each node toward a steady state $\mu_\infty = V\sigma(m_i)/\gamma$ determined by the saturating sigmoid $\sigma(m_i) \in (0,1)$, preventing runaway growth while capturing nonlinear thresholding and buffering.
- **Multiplicative CIR noise and the factor-of-2 convention:** Demographic/expression noise scales with $\sqrt{x_i}$ rather than staying constant, with numerical floor $x_{i,\text{safe}} = \max(0.01, x_i)$ inside `gene_expr/gene_expr_ext.hh`. Note that `gene_expr_ext.hh` parameterizes diffusion as $\sqrt{2 D_{\text{state}} x_{i,\text{safe}}}\,dW_i$, whereas `inference_pipeline/data_generation/simulator.py` and `inference_pipeline/prediction/predict_knockout.jl` write $\sqrt{D_{\text{base}} x_{i,\text{safe}}}\,dW_i$, requiring $D_{\text{state}} = D_{\text{base}} / 2$.

## 1.2 The Onsager–Machlup Path-Integral Likelihood

Given observed transition pairs $(\mathbf{x}_{t_m}, \mathbf{x}_{t_m + \Delta t})$ along non-equilibrium trajectories, the log-likelihood factorizes over nodes $i$ and transitions $m$ as a Gaussian conditional transition density—mathematically acting as an **Onsager–Machlup quasi-potential** for non-equilibrium paths, with no stationarity assumption required.

Under a zero-order hold on the network input $m_i(t_m)$ across $[t_m, t_m + \Delta t]$, the node SDE reduces to a linear CIR process with asymptote $\mu_\infty = V\sigma(m_i)/\gamma$. `gene_expr/gene_expr_ext.hh` exploits its exact analytical first and second moments (default `use_em_likelihood=False`):
$$\mu(t_m + \Delta t) = \mu_\infty + \big(x_i(t_m) - \mu_\infty\big)e^{-\gamma \Delta t},$$
$$\Sigma(t_m + \Delta t) = \frac{2 D_{\text{state}}}{\gamma}\big(x_i(t_m) - \mu_\infty\big)\big(e^{-\gamma \Delta t} - e^{-2\gamma \Delta t}\big) + \frac{D_{\text{state}}\mu_\infty}{\gamma}\big(1 - e^{-2\gamma \Delta t}\big).$$

A simple Euler–Maruyama likelihood (`use_em_likelihood=True`: $\mu = x_i + (-\gamma x_i + V\sigma(m_i))\Delta t$, $\Sigma = 2 D_{\text{state}} x_i \Delta t$) achieves comparable topological recovery at modest $\Delta t$ because the global kinetic optimizer absorbs discretization bias, while the exact CIR moments prevent mean overshoot and variance blow-up at larger $\Delta t$.

**Why time-series transients matter:** During non-equilibrium transient windows (such as $t \in [0, 3]$ in our synthetic benchmarks), changing node $j$ precedes the response of node $i$, directly separating $j \to i$ from $i \to j$. Once trajectories settle into a stationary window ($t \in [10, 15]$), fluctuations become strongly correlated without clear temporal lag, and inference loses directional resolution.

## 1.3 Non-Parametric MDL Structural Prior & Degree-Corrected SBM

To avoid overfitting dense spurious graphs without shrinking true edge magnitudes toward zero (as $L_1$/LASSO does), `InferenceBio` builds on Tiago Peixoto's `graph_tool.inference.DynamicsBlockStateBase` and its hierarchical Minimum Description Length (MDL) prior:
$$P(\mathbf{W} \mid \lambda, \Delta) = \sum_{z, K, \mathbf{A}, E} P(\mathbf{W} \mid z, \mathbf{A})\,P(z \mid \lambda, \Delta, K)\,P(K \mid \mathbf{A})\,P(\mathbf{A} \mid E)\,P(E).$$

Intuitively, the posterior balances data fit against the **number of bits required to encode the network**:

- **Sparsity (`P(A | E)`):** Uniform over directed graphs with $E$ edges, $1 / \binom{N^2}{E}$, penalizing unnecessary edges directly.
- **Weight reuse (`P(W | z, A)`):** A multinomial term $\propto \prod_k m_k! / E!$ rewards grouping edges into a compact discrete vocabulary of $K$ weight categories $z = \{z_1, \dots, z_K\}$ rather than assigning every edge a unique floating-point parameter.
- **Magnitude control (`P(z | lambda, Delta, K)`):** A quantized Laplace prior $\propto e^{-\lambda \sum_k |z_k|}$ keeps extreme weights bounded without biasing active weights toward zero.
- **Modular / hub compression (nested DC-SBM):** An optional degree-corrected Stochastic Block Model compresses community structure and hub degree heterogeneity, capturing biological motifs (such as transcription-factor hubs) far more faithfully than uniform random-graph priors.

## 1.4 Block-Coordinate MCMC, Global Kinetics, and Ensemble Prediction

Inference alternates between two coupled updates (`inference_pipeline/inference/mcmc_engine.py`):

1. **Stochastic topology and weight moves:** `state.mcmc_sweep(niter=10, theta=0, beta=beta)` performs Metropolis–Hastings sweeps using sub-quadratic $O(N \log^2 N)$ `NN_Descent` candidate-edge proposals plus merge, split, and bisection moves on weight categories.
2. **Global kinetic optimization:** `optimize_global_theta(state)` runs Nelder–Mead over shared log-space parameters $\theta = (\log \gamma, \log V, \log D_{\text{state}})$ across all nodes to minimize the total description length `state.entropy()`.

Three empirical findings from `InferenceBio` directly govern our Virtual Cell design:

- **Global vs. local $\theta$:** Sharing kinetic parameters globally across nodes is crucial. Allowing per-node $\theta_i$ introduces severe kinetic/topological degeneracy (an equilibrium ridge $\gamma_i \sim V_i$, sigmoid saturation $|m_i| \gg 1$, and linear rescaling $V_i W_{ij}$), collapsing AUPRC from `0.8 ± 0.1` to `0.5 ± 0.2`.
- **Ensemble vs. MAP for perturbations:** Because propagating a network intervention through nonlinear dynamics is itself nonlinear, averaging predicted outcomes over an MCMC **posterior ensemble** substantially outperforms relying on a single maximum-a-posteriori (MAP) graph (in-silico ablation Spearman $\rho = 0.983$ vs. `0.800`) and naturally captures multimodal shifts.
- **Known scaling limits:** With our current pipeline, reconstruction works reliably up to $N \approx 100$ on sparse scale-free (Price) networks whose hubs act as dynamical anchors, whereas Erdős–Rényi graphs degrade quickly once average degree $k \approx pN$ grows beyond $N \lesssim 20$.

---

# Part II — Framing the New Problem (Arc Virtual Cell Atlas & Virtual Cell Challenge)

## 2.1 How the Data Modality Changes

The **Arc Virtual Cell Atlas** and **Virtual Cell Challenge** invert several assumptions of `InferenceBio`. Instead of observing repeated time points from the same trajectories on $N \lesssim 100$ nodes, we face:

1. **Destructive static snapshots:** Single-cell RNA sequencing (scRNA-seq) destroys each cell at measurement time. For each cellular context (cell line) $c \in \{1, \dots, C\}$, we observe an unperturbed control population (Non-Targeting Controls, NTC, indexed $k = 0$, mean $\bar{\mathbf{x}}^{(c,0)}$) and separate post-CRISPRi knockdown populations for perturbed genes $k \in \mathcal{S}_c$ ($R_{c,k}$ cells, mean $\bar{\mathbf{x}}^{(c,k)}$, sample covariance $\hat{\mathbf{\Sigma}}^{(c,k)}$, and knockdown efficiency $\eta_k^{(c)} \in (0, 1]$). Cells are harvested days after perturbation ($T \gg \gamma^{-1}$), with no paired $(\mathbf{x}_t, \mathbf{x}_{t+\Delta t})$ trajectories.
2. **Zero-shot cross-context and unseen-target generalization:** The core scientific task is predicting how an **unseen cell line** $c_{\text{test}}$ (for which only unperturbed NTC cells are provided) responds to a **gene knockdown** $u$ (potentially never perturbed during training).
3. **Genome-wide dimensionality:** Expression profiles span $N \approx 20{,}000$ genes, far beyond the regime where dense $N \times N$ Bayesian MCMC is tractable.

## 2.2 Can We Just Marginalize Out the Unobserved Time Series?

A very natural Bayesian idea is: *if the true system still evolves continuously in time and we merely fail to observe intermediate points on $[0, T]$, why not integrate (marginalize) the Onsager–Machlup likelihood over all hidden trajectories $\mathbf{x}(0 \to T)$?*

Mathematically, that idea is exact—and carrying out the integral reveals *both* what is possible and where a fundamental wall lies. Marginalizing over unobserved trajectories starting from initial distribution $p_0$ yields the finite-time Fokker–Planck (Chapman–Kolmogorov) transition kernel:
$$p(\mathbf{x}_T \mid \mathbf{W}, \theta, k) = \int d\mathbf{x}_0\,p_0(\mathbf{x}_0)\int_{\mathbf{x}_0}^{\mathbf{x}_T}\mathcal{D}[\mathbf{x}]\,e^{-S_{\text{OM}}^{(k)}[\mathbf{x}]} = \big(e^{T\mathcal{L}^{(k)}} p_0\big)(\mathbf{x}_T),$$
where $\mathcal{L}^{(k)} p = -\nabla \cdot \mathbf{J}_{\text{prob}}^{(k)}$ and the Itô probability current is $J_{\text{prob},i}^{(k)} = f_i^{(k)}(\mathbf{x})p - \partial_{x_i}(D_{\text{state}} x_{i,\text{safe}}\,p)$.

Under ergodicity with spectral gap $\Delta_{\text{gap}} \sim \gamma(1 - \rho(\mathbf{A})) > 0$, any memory of the individual cell's starting state decays exponentially by the time Perturb-seq snapshots are collected ($T \gg \gamma^{-1}$):
$$p(\mathbf{x}_T \mid \mathbf{W}, \theta, k) = p_{\text{ss}}^{(k)}(\mathbf{x}_T) + \mathcal{O}\!\big(e^{-\Delta_{\text{gap}} T}\big) \longrightarrow p_{\text{ss}}^{(k)}(\mathbf{x}_T), \qquad \nabla \cdot \mathbf{J}_{\text{prob}}^{(k)} = 0.$$

This carries two decisive consequences:

1. **Computationally:** Explicitly sampling hidden Brownian-bridge paths inside MCMC would be astronomically expensive and mathematically redundant at $T \gg \gamma^{-1}$. We should replace our transition likelihood directly with a **stationary / perturbation-response likelihood**.
2. **Statistically — Weinreb et al. (PNAS 2018):** Solving $\nabla \cdot \mathbf{J}_{\text{prob}} = 0$ for the drift $\mathbf{f}(\mathbf{x})$ produces the exact gradient-plus-curl decomposition of Weinreb et al. (*Fundamental limits on dynamic inference from single-cell snapshots*):
   $$\mathbf{f}(\mathbf{x}) = \underbrace{\mathbf{D}(\mathbf{x})\nabla \ln p_{\text{ss}}(\mathbf{x}) + \nabla \cdot \mathbf{D}(\mathbf{x})}_{\text{reversible / gradient part}} + \underbrace{\frac{\mathbf{J}_{\text{prob}}(\mathbf{x})}{p_{\text{ss}}(\mathbf{x})}}_{\text{solenoidal curl }\mathbf{v}_{\text{curl}}}, \qquad \nabla \cdot \big(p_{\text{ss}}\mathbf{v}_{\text{curl}}\big) = 0.$$
   In the local Gaussian/CIR approximation around a steady state $\mathbf{x}^*$, the stationary covariance $\mathbf{\Sigma}$ obeys the continuous Lyapunov equation $\mathbf{J}\mathbf{\Sigma} + \mathbf{\Sigma}\mathbf{J}^\top + 2\mathbf{D}(\mathbf{x}^*) = \mathbf{0}$, whose general solution is:
   $$\mathbf{J} = \big(-\mathbf{D}(\mathbf{x}^*) + \mathbf{Q}\big)\mathbf{\Sigma}^{-1}, \qquad \mathbf{Q} = -\mathbf{Q}^\top.$$
   Every skew-symmetric matrix $\mathbf{Q}$ (comprising $\frac{N(N-1)}{2}$ degrees of freedom encoding causal direction and feedback cycles) yields the *exact same* unperturbed stationary distribution. Marginalizing over hidden trajectories cannot invent information that the stationary limit erased; the Bayesian posterior simply spreads mass over the entire equivalence class.

**Why perturbations help—and where the limit remains:** Unlike a single unperturbed snapshot, targeted interventions $k \in \mathcal{S}_c$ measure $\delta\mathbf{x}^{*(k)} = -(\mathbf{J}^{(c)})^{-1}(u_k\mathbf{e}_k) = -\mathbf{\Sigma}(-\mathbf{D} + \mathbf{Q})^{-1}(u_k\mathbf{e}_k)$, directly pinning $\mathbf{Q}$ on the perturbed subspace (knocking down $A$ shifts $B$, knocking down $B$ does not shift $A$). However, for a truly **unseen target gene** $u \notin \bigcup_c \mathcal{S}_c$, its outgoing causal column $\mathbf{W}_{:,u}$ receives no direct likelihood signal unless $u$ varies under other perturbations across contexts, or is constrained by external structural priors (ChIP-seq, ATAC-seq, STRING) or gene embeddings.

## 2.3 Biophysical & Benchmark Realities (`cell-eval2`)

Applying a mechanistic model to real Perturb-seq data introduces three practical hurdles absent from clean synthetic SDEs:

- **Extreme dynamic range and dropout:** Raw UMI counts span 4–5 orders of magnitude (from $\sim 10^{-3}$ UMI transcription factors to $\sim 10^2$ UMI ribosomal genes), and many genes sit near zero in a given cell line due to biological silencing or technical dropout.
- **Partial and bimodal knockdown efficiency:** CRISPRi does not ablate every cell to zero. Efficiency $\eta_k^{(c)}$ varies strongly by guide and target gene, and single-cell populations often mix knocked-down cells ($\eta \approx 0.85$) with unperturbed "escaper" cells ($\eta = 0$).
- **What `cell-eval2` actually scores:** Arc's updated evaluation suite compares predicted post-perturbation single-cell profiles against held-out experimental cells (excluding the target gene itself) using six metrics: **PDS** (`pdsSc`, cosine signature discrimination), **MSE** (`mseSc`), **Normalized MAE** (`nmaeSc` on true differentially expressed genes), **Jaccard** (`jacSc`, overlap of DE gene sets), **Direction Fidelity Yield** (`fidSc` — `de_wilcoxon_direction_fidelity_yield_raw`, directional agreement of predicted DE genes scaled by yield), and **Direction Reach** (`reachSc`). Crucially, **`fidSc` is not a Fréchet/MMD/$W_2$ distance**: together with `jacSc` and `reachSc`, it relies on **calibrated statistical DE testing** (Wilcoxon/t-test against control cells). Continuous Gaussian CIR noise does not match negative-binomial (NB) scRNA-seq overdispersion or zero-inflation, so noise calibration must be designed explicitly.

## 2.4 Lessons from Auditing PREI `r40/R2` and `HYBRID R1`

Before designing our adaptation, we audited our supervisor's **PREI** (*Perturbation Response Ensemble Inference*) dossier (`PREI_STUDENT_r40_R2`), verifying all `144/144` regenerated R2 hashes, `960` `BRIDGE` matrices, and `2,730` `PILOT`/`HYBRID` skills. PREI contributes four strong ideas we should adopt: (i) static multi-context linear response, (ii) $O(N^2)$ Sherman–Morrison rank-1 updates, (iii) ensemble averaging over sampled graphs (essential because matrix inversion is nonlinear), and (iv) calibrated external structural log-likelihood ratios (`H1`–`H4`).

At the same time, the audit uncovered **four concrete pitfalls** our design must explicitly avoid:

| Pitfall Observed in Audit | Quantitative Evidence | Design Lesson for `InferenceBio` |
| :--- | :--- | :--- |
| **Synthetic reciprocity bias (`H5`)** | R2 graphs (`design.py`) are 5-regular, 100% reciprocal, and gauge sign-balanced ($K_{ij}$ has sign $g_i g_j$), with noisy structural assays on the 6 "unseen" targets (`AP_U = 0.535`, `AP_{U+U^T} = 0.769`). | Replace `H5` reciprocity with **directed nested DC-SBM + quantized-weight MDL** and benchmark on asymmetric networks with truly unseen targets. |
| **MCMC mixing failure (`0/504` gates)** | Using a narrow tempering ladder ($\beta \in [0.8, 1.0]$ across 5 replicas), strong-regime chains froze in separate anchor basins: median `rhat = 1.55–1.93`, `struct_rhat = 4.18–7.49` (max `5.61e15`), `bulk ESS = 5.6–7.2`. | Use a **much wider adaptive parallel-tempering ladder** ($\beta \in [0.02, 1.0]$, $8\text{--}16$ replicas), continuous adjoint warm-starts, and strict $\hat{R}$/ESS go/no-go gates with an explicit multi-start MAP fallback. |
| **Hub-throttling row-$L_1$ cap (`HYBRID R1`)** | Merely projecting `graph-tool` weights onto PREI's $\|\mathbf{K}\|_\infty \le 3.75$ cap dropped strong-`1024` skill from `0.9737` to `0.8682`; adding dense ridge MRA dropped it to `0.6781` (`0/15` network wins). | Drop the hard row-$L_1$ cap in favor of per-edge bounds, a symmetric per-move pole guard, and post-hoc spectral Hurwitz filtering. |
| **Linear-closure bias (`BRIDGE`)** | On strongly nonlinear equilibrium Ising systems, linear closure scored only `0.4725` even with *true* weights, versus `0.9922` with exact physical propagation. | Add **nonlinear steady-state refinement** via the Implicit Function Theorem (IFT) for strong knockdowns on the regulatory core. |

*(Note: `HYBRID R1` tested greedy `beta = inf` `IsingGlauberBlockState` + dense ridge regression, **not** our continuous-time CIR-SDE or Bayesian `H5`.)*

---

# Part III — Proposed Mathematical Approach

## 3.1 From the `InferenceBio` CIR-SDE to Cross-Context Linear Response

To adapt `InferenceBio` without losing its mechanistic foundation, add a context-specific basal drive $I_i^{(c)}$ to our CIR-SDE:
$$dx_i = \left(-\gamma_i x_i + V_i\,\sigma\!\left(\sum_{j=1}^N W_{ij} x_j + I_i^{(c)}\right)\right)dt + \sqrt{2 D_{\text{state}} x_{i,\text{safe}}}\,dW_i(t).$$

At the unperturbed fixed point $\mathbf{x}^{*(c)}$ ($\gamma_i x_i^{*(c)} = V_i\,\sigma(m_i^{*(c)})$), define normalized basal activity $b_i^{(c)} \equiv \frac{\gamma_i}{V_i} x_i^{*(c)} = \sigma(m_i^{*(c)}) \in (0, 1)$, so that $\sigma'(m_i^{*(c)}) = b_i^{(c)}(1 - b_i^{(c)})$. Eliminating the unknown drive $I_i^{(c)}$ directly from the unperturbed control state gives an **exact zero-shot closure across cell lines**:
$$I_i^{(c)}(\mathbf{W}) = \mathrm{logit}\!\big(b_i^{(c)}\big) - \sum_{j=1}^N W_{ij} x_j^{*(c)} \implies m_i^{(c)}(\mathbf{x}) = \mathrm{logit}\!\big(b_i^{(c)}\big) + \sum_{j=1}^N W_{ij}\big(x_j - x_j^{*(c)}\big).$$

Writing $\mathbf{\Gamma} = \mathrm{diag}(\gamma_i)$, $\mathbf{V} = \mathrm{diag}(V_i)$, $\mathbf{B}^{(c)} = \mathrm{diag}(\mathbf{b}^{(c)})$, and $\mathbf{X}^{*(c)} = \mathrm{diag}(\mathbf{x}^{*(c)}) = \mathbf{\Gamma}^{-1}\mathbf{V}\mathbf{B}^{(c)}$, the Jacobian at equilibrium is $\mathbf{J}^{(c)} = -\mathbf{\Gamma} + \mathbf{V}\mathbf{B}^{(c)}(\mathbf{I} - \mathbf{B}^{(c)})\mathbf{W}$. Expressing small perturbations in relative coordinates $r_i \equiv \delta x_i / x_i^{*(c)}$ under a node-local forcing $\mathbf{u}$ ($\mathbf{J}^{(c)}\delta\mathbf{x} + \mathbf{u} = \mathbf{0}$) and left-multiplying by $-(\mathbf{V}\mathbf{B}^{(c)})^{-1}$ gives:
$$\big(\mathbf{I} - \mathbf{A}^{(c)}\big)\mathbf{r} = \tilde{\mathbf{u}}, \qquad \mathbf{A}^{(c)} = \mathrm{diag}\!\big(1 - \mathbf{b}^{(c)}\big)\,\mathbf{K}\,\mathrm{diag}\!\big(\mathbf{b}^{(c)}\big), \qquad K_{ij} = W_{ij}\frac{V_j}{\gamma_j}.$$

**PREI's linear response is therefore identically the small-noise, linearized steady-state limit of `InferenceBio`'s own SDE.** Defining $\mathbf{G}^{(c)} = (\mathbf{I} - \mathbf{A}^{(c)})^{-1}$ and eliminating the unknown forcing magnitude $\tilde{u}_k$ using the observed on-target knockdown $r_k^{(c,k)} = G_{kk}^{(c)}\tilde{u}_k = -\eta_k^{(c)}$ yields:
$$R_{ik}^{(c)} \equiv r_i^{(c,k)} = -\eta_k^{(c)}\frac{G_{ik}^{(c)}}{G_{kk}^{(c)}}, \qquad \delta x_i^{(c,k)} = -\eta_k^{(c)} x_i^{*(c)}\frac{G_{ik}^{(c)}}{G_{kk}^{(c)}}.$$
*(By diagonal similarity $\mathbf{B}^{(c)}\mathbf{A}^{(c)}(\mathbf{B}^{(c)})^{-1} = \mathbf{B}^{(c)}(\mathbf{I}-\mathbf{B}^{(c)})\mathbf{K}$ and $b_i(1-b_i) \le 1/4$, $\|\mathbf{K}\|_\infty < 4$ guarantees uniform Hurwitz stability across every context $\mathbf{b}^{(c)} \in (0,1)^N$, even with heterogeneous $\gamma_i > 0$. However, as noted in Section 2.4, we will avoid imposing this conservative cap on real asymmetric hubs.)*

## 3.2 Reference Standardization & Additive-Shift Reformulation

Using the raw relative law $R_{ik}^{(c)}$ directly on real scRNA-seq fails for three coupled reasons: under a global $V/\gamma$ (required to prevent local-$\theta$ degeneracy), low-UMI transcription factors get $b_j \sim 10^{-4}$ and force $|K_{ij}| \sim 10^4$; empirical relative ratios $(\bar{x}_i^{(c,k)} - \bar{x}_i^{(c,0)})/\bar{x}_i^{(c,0)}$ explode ($0/0$) under dropout; and multiplying by $x_i^{*(c)}$ forces $\delta x_i \to 0$ when $b_i^{(c)} \approx 0$, making *de novo* upregulation of silent genes mathematically impossible.

We resolve all three problems simultaneously in two clean steps:

1. **Non-inferred reference standardization:** From log-normalized counts $z_i = \log(1 + \text{CP10K}_i)$, fix a gene-wise reference capacity $z_i^{\max} > 0$:
   - *Transductive zero-shot* (when test-context NTC is given upfront, as in VCC): $z_i^{\max} = \max(z_{\min},\, \text{p99.5}_{\text{train+test NTC}}(z_i))$.
   - *Strictly inductive* (when unseen cell lines arrive after training): $z_i^{\max} = 1.2 \times \max(z_{\min},\, \text{p99.5}_{\text{train}}(z_i))$.
   Set dimensionless activity $x_i^{(c)} = z_i^{(c)} / z_i^{\max} \in [0, 1]$ with global $\gamma = V = 1$ ($\mathbf{K} = \mathbf{W}$). Unseen cell lines require zero parameter fitting: $b_i^{(c_{\text{test}})} = \mathrm{clip}(\bar{z}_i^{(c_{\text{test}},0)} / z_i^{\max},\, \epsilon_b,\, 1 - \epsilon_b)$.

2. **Additive-shift linear-response operator:** Work directly in additive shifts $Y_{ik}^{\text{add},(c)} = \bar{x}_i^{(c,k)} - \bar{x}_i^{(c,0)}$ using the similarity-transformed operator $\tilde{\mathbf{A}}^{(c)} = \mathbf{S}^{(c)}\mathbf{W}$ with floored susceptibility $s_i^{(c)} = \max\big(s_{\min},\, b_i^{(c)}(1 - b_i^{(c)})\big)$ (e.g., $s_{\min} = \epsilon_b(1 - \epsilon_b) \approx 0.0475$ for $\epsilon_b = 0.05$):
   $$\tilde{\mathbf{G}}^{(c)} = \big(\mathbf{I} - \mathbf{S}^{(c)}\mathbf{W}\big)^{-1}, \qquad \widehat{\Delta x}_{ik}^{(c)}(\mathbf{W}) = \Delta x_{kk}^{(c)}\frac{\tilde{G}_{ik}^{(c)}}{\tilde{G}_{kk}^{(c)}} = -\eta_k^{(c)} b_k^{(c)}\frac{\tilde{G}_{ik}^{(c)}}{\tilde{G}_{kk}^{(c)}}.$$
   On unclipped expressed genes, $\tilde{\mathbf{A}}^{(c)} = \mathbf{B}^{(c)}\mathbf{A}^{(c)}(\mathbf{B}^{(c)})^{-1}$ implies $\tilde{G}_{ik}/\tilde{G}_{kk} = (b_i/b_k)\,G_{ik}/G_{kk}$, recovering PREI identically. On silent genes ($\bar{x}_i^{(c,0)} = 0$), targets never divide by zero and $s_i^{(c)} \ge s_{\min} > 0$ allows non-zero *de novo* upregulation.

## 3.3 Closed-Loop Likelihood, Rank-1 Updates, Adjoint Gradient & Directed MDL Prior

With arbitrary heteroscedastic precision weights $T_{ik}^{(c)} \ge 0$ (reflecting cell counts $R_{c,k}$ and dispersion) and exact diagonal target masking $T_{kk}^{(c)} = 0$, the closed-loop data energy is:
$$\mathcal{E}_{\text{lik}}(\mathbf{W}) = \frac{1}{2}\sum_{c=1}^C \sum_{k \in \mathcal{S}_c} \sum_{i=1}^K T_{ik}^{(c)} \left(\widehat{\Delta x}_{ik}^{(c)}(\mathbf{W}) - Y_{ik}^{\text{add},(c)}\right)^2.$$

We combine this likelihood with three mathematical tools:

1. **Exact rank-1 Sherman–Morrison update:** Perturbing a single directed weight $W_{ij} \mapsto W_{ij} + \Delta W_{ij}$ shifts $\Delta\tilde{A}_{ij}^{(c)} = s_i^{(c)}\Delta W_{ij}$, updating the full inverse without recomputing an $O(K^3)$ factorization:
   $$\tilde{\mathbf{G}}'^{(c)} = \tilde{\mathbf{G}}^{(c)} + \frac{s_i^{(c)}\Delta W_{ij}}{1 - s_i^{(c)}\Delta W_{ij}\tilde{G}_{ji}^{(c)}}\,\tilde{\mathbf{G}}_{:,i}^{(c)}\,\tilde{\mathbf{G}}_{j,:}^{(c)}, \qquad \text{pole guard: } 1 - s_i^{(c)}\Delta W_{ij}\tilde{G}_{ji}^{(c)} > \epsilon_{\text{det}}.$$
   Because this guard is symmetric between forward and reverse moves (blocking sign flips of $\det(\mathbf{I} - \tilde{\mathbf{A}}^{(c)})$), it preserves exact Metropolis–Hastings detailed balance.

2. **Exact adjoint gradient (for continuous warm-starting):** Solving a fast continuous $L_1$/elastic-net problem in additive-shift coordinates gives a strong warm-start for discrete MCMC (and a mandatory baseline):
   $$\frac{\partial \mathcal{E}_{\text{lik}}}{\partial \mathbf{W}} = \sum_{c=1}^C \mathbf{S}^{(c)}\big(\tilde{\mathbf{G}}^{(c)}\big)^\top \tilde{\mathbf{\Lambda}}^{(c)}\big(\tilde{\mathbf{G}}^{(c)}\big)^\top,$$
   with $\tilde{\Lambda}_{ik}^{(c)} = \frac{\Delta x_{kk}^{(c)}}{\tilde{G}_{kk}^{(c)}} T_{ik}^{(c)}(\widehat{\Delta x}_{ik}^{(c)} - Y_{ik}^{\text{add},(c)})$ for $i \neq k$, and $\tilde{\Lambda}_{kk}^{(c)} = -\frac{\Delta x_{kk}^{(c)}}{(\tilde{G}_{kk}^{(c)})^2}\sum_{l\neq k} T_{lk}^{(c)}(\widehat{\Delta x}_{lk}^{(c)} - Y_{lk}^{\text{add},(c)})\tilde{G}_{lk}^{(c)}$.

3. **Directed asymmetric MDL prior (replacing `H5`):**
   $$\mathcal{E}_{\text{prior}}(\mathbf{W}) = \underbrace{\Sigma_{\text{DC-SBM}}(\mathbf{A}_{\text{adj}}, \mathbf{b}_{\text{hier}})}_{\text{directed nested DC-SBM}} + \underbrace{\Sigma_{\text{quant}}(\mathbf{W} \mid \mathbf{A}_{\text{adj}}, \lambda_x, \Delta)}_{\text{quantized Laplace + weight reuse}} + \underbrace{\mathcal{E}_{\text{ext}}(\mathbf{W})}_{\text{sparse H1–H4 priors}}.$$
   Unlike PREI's `H5`, the directed nested DC-SBM models asymmetric TF hubs and modular TF$\to$target flows without assuming reciprocity or gauge sign-balance. Optional calibrated unary (ChIP/ATAC) and co-target pairwise (`H1`–`H4`) potentials supply structural signal specifically where perturbation data is silent (unseen targets). Instead of PREI's $\|\mathbf{W}\|_\infty \le 3.75$ cap, we use only per-edge saturation $|W_{ij}| \le W_{\max}$ during MCMC and apply an exact Hurwitz stability filter ($\max_c \max_a \mathrm{Re}\,\lambda_a(\tilde{\mathbf{A}}^{(c)}) \le 0.95$) **post hoc** (or via delayed acceptance) before nonlinear rollout—avoiding both hub throttling and detailed-balance violation from periodic rollbacks.

## 3.4 Correcting Strong Nonlinearity via the Implicit Function Theorem

When knockdowns are strong ($\eta_k \approx 0.8\text{--}1$) and push inputs into the curved tails of the sigmoid, linear closure accumulates $\mathcal{O}\big(\frac{1}{2}b_i(1-b_i)(1-2b_i)(\delta m_i)^2\big)$ bias (the mechanism behind `BRIDGE`'s `0.4725` vs. `0.9922` gap). On the compact $K$-core ($K \le 150$), we solve the exact nonlinear steady state for each perturbed condition $k \in \mathcal{S}_c$ ($x_k^* = (1-\eta_k^{(c)})b_k^{(c)}$, $i \neq k$):
$$F_i\big(\mathbf{x}^{*(c,k)}, \mathbf{W}\big) = -x_i^{*(c,k)} + \sigma\!\left(\mathrm{logit}\!\big(b_i^{(c)}\big) + \sum_{j=1}^K W_{ij}\big(x_j^{*(c,k)} - b_j^{(c)}\big)\right) = 0$$
via damped Newton iteration. Rather than differentiating through Newton steps, the **Implicit Function Theorem (IFT)** yields the exact gradient from a single adjoint solve on the $(K-1)\times(K-1)$ free submatrix (with $v_k^{(c,k)} = 0$):
$$\big(\mathbf{J}_{-k,-k}^{(c,k)}\big)^\top \mathbf{v}_{-k}^{(c,k)} = -\frac{\partial \mathcal{E}}{\partial \mathbf{x}_{-k}^{*(c,k)}}, \qquad \frac{\partial \mathcal{E}}{\partial W_{ij}} = +\sum_{c,k} s_i^{*(c,k)} v_i^{(c,k)}\big(x_j^{*(c,k)} - b_j^{(c)}\big),$$
where $s_i^{*(c,k)} = x_i^{*(c,k)}(1 - x_i^{*(c,k)})$. This enables both exact nonlinear MAP warm-starting and Metropolis–Hastings **delayed-acceptance / importance reweighting** of fast linear-response posterior draws into the true nonlinear steady-state posterior before prediction.

## 3.5 Scaling to $N = 20{,}000$ Genes & DE-Calibrated Single-Cell Synthesis

Full recurrent Bayesian inference on $20{,}000 \times 20{,}000$ matrices is intractable. Instead, we exploit the natural hierarchy of gene regulation via a **two-level block lower-triangular model**:

- **Recurrent regulatory core $\mathcal{T}$ ($K \in [50, 200]$):** Contains top perturbed transcription factors plus NMF gene programs (capturing non-TF pathways). The coupled matrix $\mathbf{W}_{\mathcal{T}\mathcal{T}} \in \mathbb{R}^{K\times K}$ is inferred with the full Bayesian closed-loop machinery above.
- **Feed-forward effector readout $\mathcal{E}$ ($N - K$ genes):** Because effectors have zero outgoing edges into $\mathcal{T}$, the global coupling matrix is block lower-triangular and admits an **exact block inverse**:
  $$\tilde{\mathbf{A}}^{(c)} = \begin{pmatrix} \tilde{\mathbf{A}}_{\mathcal{T}\mathcal{T}}^{(c)} & \mathbf{0} \\ \tilde{\mathbf{A}}_{\mathcal{E}\mathcal{T}}^{(c)} & \mathbf{0} \end{pmatrix} \implies \tilde{\mathbf{G}}^{(c)} = \begin{pmatrix} \tilde{\mathbf{G}}_{\mathcal{T}\mathcal{T}}^{(c)} & \mathbf{0} \\ \tilde{\mathbf{A}}_{\mathcal{E}\mathcal{T}}^{(c)}\tilde{\mathbf{G}}_{\mathcal{T}\mathcal{T}}^{(c)} & \mathbf{I}_{N-K} \end{pmatrix}.$$
  Every row of $\mathbf{W}_{\mathcal{E}\mathcal{T}}$ decouples completely and fits in parallel as a $K$-dimensional sparse regression against the core response.
- **Unseen non-core targets ($u \in \mathcal{E}$):** An amortized perturbation encoder $\mathbf{h}_u = f_{\text{enc}}(\text{emb}_u) \in \mathbb{R}^K$ trained on seen targets (using ESM2, GO, or STRING embeddings) translates an unperturbed gene into an effective driving vector $\tilde{\mathbf{u}}_{\mathcal{T}} = -\eta_u \mathbf{h}_u$ propagated mechanistically through the $K$-core. (We explicitly gate this against a direct `Embedding-Ridge + Context Mean-Shift` baseline to verify genuine mechanistic lift.)
- **DE-calibrated single-cell generation (`cell-eval2`):** For the primary prediction backend (`empirical_residual_transport`), we average/draw posterior-ensemble shifts $\Delta\hat{z}^{(c_{\text{test}}, k, s)}$ in `log1p` space and transport them directly onto real unseen-context control cells $z^{(c_{\text{test}}, 0, r)}$ (or NB-resampled counts preserving control dispersion $\phi_i^{(c_{\text{test}})}$ and library sizes), keeping Wilcoxon DE p-values calibrated for `jacSc`, `fidSc`, and `reachSc`. Full stochastic CIR-SDE rollout (`cir_sde`, with $D_{\text{base}} = 2 D_{\text{state}}$) is preserved as a mechanistic ablation for multimodal distributions and synthetic benchmarks.

## 3.6 Alternative Mathematical Possibilities (Why Scoped or Excluded)

Before converging on the formulation above, three other families were evaluated:

1. **Candidate (A) — Node-Local Fixed-Point Residual / Equation-Error MDL:** Taking $\Delta t \to \infty$ in `gene_expr_ext.hh` yields a purely node-local stationary likelihood evaluated on non-targeted genes $i \neq k$:
   $$\log P(\mathcal{D} \mid \mathbf{W}, \theta) = \sum_{c=1}^C \sum_{k \in \mathcal{S}_c} \sum_{i \neq k} \log \mathcal{N}\!\left(\bar{x}_i^{(c,k)} \;\middle|\; \sigma\!\left(\mathrm{logit}\!\big(b_i^{(c)}\big) + \sum_{j \neq i} W_{ij}\Delta\bar{x}_j^{(c,k)}\right),\; \tau_{c,k,i}^{-1}\right).$$
   *Why scoped as MVP/warm-start rather than final predictor:* It plugs directly into `graph-tool`'s native `NN_Descent` ($O(N\log^2 N \cdot CP)$) and handles nonlinearity directly, but regressing on noisy observed means $\Delta\bar{x}_j^{(c,k)}$ suffers **errors-in-variables attenuation** when cell counts $R_{c,k}$ are modest, leaks correlated downstream effectors into causal parents, and enforces no closed-loop stability ($\rho(\tilde{\mathbf{A}}) < 1$) at test rollout.

2. **Candidate (C) — First- and Second-Moment Continuous Lyapunov Matching:** Uses single-cell sample covariances $\hat{\mathbf{\Sigma}}^{(c,k)}$ via $\mathbf{J}^{(c,k)}\mathbf{\Sigma}_{\text{bio}}^{(c,k)} + \mathbf{\Sigma}_{\text{bio}}^{(c,k)}(\mathbf{J}^{(c,k)})^\top + 2\mathbf{D}(\mathbf{x}^{*(c,k)}) = \mathbf{0}$ (solved via exact $O(N^3)$ Bartels–Stewart adjoint, Frobenius residual, or node-local diagonal variance $\gamma\Sigma_{ii} = D_{\text{state}} x_{i,\text{safe}}^* + V b_i(1-b_i)\sum_j W_{ij}\Sigma_{ji}$).
   *Why cut from online MCMC:* Real scRNA-seq covariances are dominated by library-size, cell-cycle, and NB transcriptional bursting rather than intrinsic CIR noise, are frequently rank-deficient ($R_{c,k} \le N$), remain subject to Weinreb's $\mathbf{Q}$ curl ambiguity, and diagonal variance matching assigns false direct edges to co-expressed pairs (recall `PREI PILOT`: 71% of indirect MSE came from false direct edges). Kept strictly as an offline synthetic/debiased ablation.

3. **Non-SDE Paradigms:**
   - *Equilibrium Pseudo-Ising (`PseudoIsingBlockState` / `PseudoCIsingBlockState`) vs. Kinetic Ising (`IsingGlauberBlockState`):* Kinetic Ising requires time transitions (`HYBRID R1`'s `0.9756` relied on spontaneous time series). Static equilibrium Pseudo-Ising enforces symmetric $J_{ij} = J_{ji}$ and zero flux, preventing asymmetric TF$\to$target causality and continuous partial knockdowns.
   - *Optimal Transport / PBA / Flow Matching:* Naturally captures multimodal single-cell densities at $N = 20{,}000$, but static quadratic-cost OT maps are curl-free gradients ($T = \nabla\phi$, inheriting Weinreb 2018 bias), produce no causal graph $\mathbf{W}$, and lack the analytical cross-context scaling law $\tilde{\mathbf{A}}^{(c)} = \mathbf{S}^{(c)}\mathbf{W}$.

---

# Part IV — Proposed Computational Framework

## 4.1 Architectural Audit of `graph-tool` & Why Two C++ Engines Are Needed

Auditing `site-packages/graph_tool/include/inference/uncertain/` revealed a clean architectural split:

- **`ContinuousStateBase` / `NSumStateBase` (`dynamics_continuous.hh:36-61`, `dynamics_base.hh:192-202, 564-579, 726-733`)** is strictly node-local (each edge $u \to v$ only updates target field `_m[n][v][t]`) and context-blind (`log_P` does not receive context index $c$ or vertex $v$). It cannot express multi-context basal offsets $I_v^{(c)}$ cleanly. However, its native `active[c][k,p] = 0` mask excludes knocked-down targets from their own likelihood while keeping $x_k$ active as a regulator for $i \neq k$.
- **`DynamicsBlockStateBase` cannot safely host global $(\mathbf{I} - \mathbf{A})^{-1}$:** `MCMCDynamicsState` locks only target vertex `_vmutex[v]` (`dynamics_mcmc.hh:151-173`), `edge_multiflip_mcmc_sweep` and `update_edges_dS` hardcode `#pragma omp parallel for` (`dynamics_multiflip_mcmc.hh:100`, `dynamics.hh:906-916`), `update_edges_dS` and `swap_mcmc_sweep` assume cross-target additivity (`dynamics.hh:881-950`, `dynamics_swap_mcmc.hh:276-285`), and `BisectionSampler` assumes unimodal 1D curves despite Sherman–Morrison poles.
- **Direct `DStateBase` subclassing** (`dynamics.hh:93-119`) *is* completely safe for node-local multi-context models (retaining `NN_Descent` and `parallel=True`). Meanwhile, **direct C++ coupling to `NestedBlockState`** via `bs._state.modify_edge_dS` (`block_state::dispatch`) was verified live at `0.65 µs/call` and matches `ns.entropy()` to `1.8e-15`, allowing a custom Sherman–Morrison C++ engine to reuse `graph-tool`'s exact nested DC-SBM entropy at negligible cost.

## 4.2 Three Core Computational Engines

1. **Engine 1 — Node-Local Multi-Context Residual State (`Path 1b`, ~220 LOC C++):**
   `SteadyStateMultiContextState : public DStateBase` in `gene_expr/steady_state_ext.{hh,cc}`, caching `_m[c][v][p]` and passing `(c, p, v)` to `log_P`. Supports per-context $I_v^{(c)}$, per-sample inverse-variance weights, native `active` masking, and sparse unary `H1`–`H2` priors. Complexity: $O(CP)$ per edge eval, $O(N\log^2 N \cdot CP)$ via `NN_Descent`. Used as our **Stage 1 MVP** and fast candidate-edge / warm-start generator for Engine 2.

2. **Engine 2 — Global Sherman–Morrison + Nested DC-SBM + Parallel Tempering (`Path 2`, ~500–650 LOC C++):**
   `LinearResponseKernel` in `gene_expr/linear_response_ext.{hh,cc}` (Eigen3 + OpenMP) implementing four key algorithmic safeguards:
   - **Exact 3-GEMV heteroscedastic line search (zero factorizability assumption):** Precompute static $\tilde{\mathbf{Y}}^{(c)} = \mathbf{T}^{(c)} \odot \mathbf{Y}^{\text{add},(c)}$ and $F_k = \sum_l T_{lk}^{(c)} (Y_{lk}^{\text{add},(c)})^2$ (with $T_{kk}^{(c)} = 0$); cache $\tilde{\mathbf{G}}_{\mathcal{S}}^{(c)} = \mathbf{T}^{(c)} \odot \tilde{\mathbf{G}}_{\mathcal{S}}^{(c)}$, $A_k = \sum_l T_{lk}^{(c)} \tilde{G}_{lk}^2$, and $D_k = \sum_l \tilde{Y}_{lk}^{(c)} \tilde{G}_{lk}$ on accepted moves. Writing perturbed column $k$ as $\gamma_1(t)\tilde{\mathbf{g}}_k + \gamma_2(t)\tilde{\mathbf{g}}_i$, three BLAS-2 `gemv` calls ($B = \mathbf{T}^\top \tilde{\mathbf{g}}_i^{\odot 2}$, $C = \tilde{\mathbf{G}}_{\mathcal{S}}^\top \tilde{\mathbf{g}}_i$, $E = \tilde{\mathbf{Y}}^\top \tilde{\mathbf{g}}_i$) evaluate the weighted sum of squares $\gamma_1^2 A_k + \gamma_2^2 B_k + F_k + 2\gamma_1\gamma_2 C_k - 2\gamma_1 D_k - 2\gamma_2 E_k$ in $O(1)$ per $(c,k,t)$—total **$O(CK|\mathcal{S}| + T_s(C|\mathcal{S}| + L))$** per proposal and $O(CK^2)$ per accepted update.
   - **Exact MDL & sparse priors:** Ports `DynamicsState::hist_*` and `qlaplace_lprob` (`dynamics.hh:321-521`, `dynamics_util.hh:51-66`) into C++ ($O(1)$ per candidate weight), calls `bs._state.modify_edge_dS` ($O(L)$), and evaluates sparse `H1`–`H4` adjacency lists.
   - **Two-phase GIL-safe OpenMP Parallel Tempering:** Calls `gt.inference.init_q_cache()` once on the main thread. Each epoch runs **Phase A** (GIL released, OpenMP across $R = 8\text{--}16$ replicas spanning adaptive $\beta \in [0.02, 1.0]$ with private `G[r], W[r], BlockState[r], pcg64 rng[r]` and zero Python calls), followed by **Phase B** (GIL barrier: replica-exchange swaps, `ns[r]._clear_egroups()`, `ns[r].multiflip_mcmc_sweep(beta=beta_r)`). Rank-2 Woodbury swaps and category moves accelerate mixing across collinear paths.
   - **Drift control & mixing fallback:** Triggers exact Eigen `PartialPivLU` re-inversion whenever cumulative amplification $\prod_{\text{acc}} \max(1, 1/|\text{den}|) > 10^4$, after $250$ accepted moves, or when a cheap $O(CK^2)$ Freivalds check ($\mathbf{z} \in \{\pm 1\}^K$) exceeds $\|(\mathbf{I} - \tilde{\mathbf{A}})(\tilde{\mathbf{G}}\mathbf{z}) - \mathbf{z}\|_\infty > 10^{-8}$. Enforces exact Hurwitz stability ($\mathrm{Re}\,\lambda \le 0.95$) post hoc via Eigen `RealSchur`. If full MCMC fails $\hat{R} \le 1.05$ at $K \ge 100$, falls back explicitly to a **multi-start Adjoint-MAP + quantized-MDL local ensemble**.

3. **Engine 3 — Core/Effector Scaling & Rollout Engine (`Path 3`):**
   `inference_pipeline/prediction/sde_rollout.py` provides a Numba-JIT sparse CIR-SDE integrator (~0.05–0.2 s per perturbation for 1,000 trajectories on 8 local CPU cores), a damped Newton steady-state solver (~0.5 ms), and `empirical_residual_transport` for calibrated `cell-eval2` evaluation. Simultaneously, we fix the missing factor of 2 in `inference_pipeline/prediction/predict_knockout.jl` (`2.0 * exp(raw_theta[3, i])`).

## 4.3 Pros & Cons Summary Matrix

| Candidate / Path | Strengths | Risks & Limitations | Verdict |
| :--- | :--- | :--- | :--- |
| **Path 1a** (`ContinuousStateBase`, `tshift=false`) | ~100 LOC C++; minimal sibling of `GeneExprState`. | Context-blind `log_P` cannot separate $I_v^{(c)}$ across cell lines. | **Skip** (unit test only) |
| **Path 1b** (`SteadyStateMultiContext` `State : DStateBase`, Cand. A) | ~220 LOC C++; native `NN_Descent` ($O(N\log^2 N)$), `parallel=True`, quantized MDL, `active` masking; retains nonlinear $\sigma(\cdot)$. | Errors-in-variables bias at modest $R_{c,k}$; confounding leakage; no closed-loop stability control. | **Stage 1 MVP** & warm-start |
| **Path 2** (`LinearResponseKernel` + PT + `NestedBlockState`, Cand. B + IFT) | Eliminates errors-in-variables; exact 3-GEMV $O(CK|\mathcal{S}|)$ for arbitrary $T_{ik}^{(c)}$; directed DC-SBM + H1–H4; additive-shift fixes silent genes & scale; GIL-safe PT ($\beta \in [0.02, 1.0]$). | ~500–650 LOC C++; MCMC mixing wall at $K \ge 100$ (PREI failed `0/504`); needs IFT delayed-acceptance to avoid `BRIDGE` linear bias; zero direct signal on unperturbed targets. | **Stage 2 Core** (MAP+MDL fallback) |
| **Cand. (C)** (1st + 2nd Moment Lyapunov) | Uses single-cell covariance; exact CIR $\Delta t \to \infty$ variance match. | Severe scRNA-seq noise mismatch; rank-deficient $\hat{\Sigma}$; Weinreb curl ambiguity; $O(N^3)$ exact step. | **Cut** from core loop (offline ablation) |
| **Path 3** ($K$-Core + Sparse Effectors + Encoder + Residual Transport) | Scales to $N=20{,}000$; exact block inverse; handles unseen non-core targets via $f_{\text{enc}}(\text{emb}_u)$; preserves control dispersion for `fidSc` DE calibration. | Misses splicing/chromatin/ribosome $\mathcal{E}\to\mathcal{T}$ feedback; must beat `Embedding-Ridge + Mean-Shift`; static $W$ ignores enhancer gating without ATAC mask. | **Stage 3 Full System** (gated) |

## 4.4 Four-Stage Implementation Roadmap & Verification Plan

| Stage | Goal & Scope | Key Files (`[NEW]` / `[MODIFY]`) | Hard Go/No-Go Gate |
| :--- | :--- | :--- | :--- |
| **Stage 0** *(No C++)* | `cell-eval2` metrics, reference standardization, asymmetric benchmark & strong baselines. | `[MODIFY]` `perturbation_metrics.py`; `[NEW]` `perturb_data.py`, `baselines.py` (Zero, Mean-Shift, Embedding-Ridge, Adjoint-L1). | All baselines & `cell-eval2` unit tests verified before writing C++. |
| **Stage 1** *(MVP)* | Node-local multi-context `Path 1b`, `predict_knockout.jl` factor-of-2 fix, Numba rollout + residual transport. | `[NEW]` `steady_state_ext.{hh,cc}`, `sde_rollout.py`; `[MODIFY]` `Makefile`, `gene_expr/__init__.py`, `predict_knockout.jl`. | **Gate 1:** Beat Zero & Mean-Shift on asymmetric synthetic & real Perturb-seq subset (e.g., Replogle K562 vs. RPE1 top-100 TFs). |
| **Stage 2** *(Core)* | Global 3-GEMV Sherman–Morrison `Path 2`, DC-SBM + quantized MDL + H1–H4, 2-phase PT + IFT refinement. | `[NEW]` `linear_response_ext.{hh,cc}`, `priors.py`, `pt_sherman_morrison.py`; `[MODIFY]` `Makefile` (add Eigen3 include path). | **Gate 2:** $\hat{R} \le 1.05$, bulk/tail ESS $\ge 200$ at $K=40,100$ & beat Adjoint-L1 (else pivot to multi-start MAP+MDL ensemble). |
| **Stage 3** *(20k Scale)* | $20\text{k} \to K$ core (TFs + NMF programs), parallel sparse effectors, amortized encoder, optional ATAC mask. | `[NEW]` `gene_program_core.py`. | **Gate 3:** Strictly beat `Embedding-Ridge + Mean-Shift` on `pdsSc`, `nmaeSc`, `fidSc`, `reachSc` on held-out contexts/targets. |

**Automated Verification Suite (`scripts/analysis/tests/`):**

1. `test_steady_state_ext.py`: `get_edge_dS` / `get_edges_dS` vs. full `entropy()` (`< 1e-10`), `active` masking invariance, asymmetric `0 -> 1` orientation, `parallel=True` race-freedom.
2. `test_linear_response_ext.py`: 3-GEMV Sherman–Morrison & Woodbury moves vs. `np.linalg.inv` (`< 1e-10`), non-factorizable $T_{ik}^{(c)}$ with $T_{kk}=0$, pole-guard rejection, quantized-MDL & `NestedBlockState` delta-entropy (`< 1e-12`), OpenMP vs. serial bit-for-bit reproducibility, and exact 4-node detailed-balance posterior enumeration.
3. `test_pt_mixing_and_recovery.py`: $N = 20\text{--}40$ asymmetric multi-context recovery checking $\hat{R} \le 1.05$, ESS $\ge 200$, PT swap rates $\in [0.2, 0.5]$, and out-of-context skill vs. Zero and Adjoint-L1.
4. `test_sde_rollout_and_metrics.py`: Factor-of-2 CIR stationary variance check ($D_{\text{state}}\mu_\infty / \gamma$), partial $\eta_k \in (0, 1)$, IFT finite-difference gradient check (`< 1e-7`), and `cell-eval2` unit tests.
5. Regression checks: existing `test_evaluation_metrics.py` and `test_gene_expr_inference.py` remain unchanged and passing.

---

## Open Questions Before Starting Stage 0

1. **Primary objective:** Are we targeting a competitive **Arc Virtual Cell Challenge 2026 entry** (prioritizing Stages 0, 1, 3 + residual transport + encoder), a **methodological follow-up paper to `InferenceBio`** (prioritizing Stages 1–2 Bayesian causal recovery & posterior mixing), or both?
2. **Compute & target dataset:** Should Stages 0–2 run on the local 8-core CPU machine using a curated Perturb-seq subset (e.g., Replogle K562 vs. RPE1 or an Arc Virtual Cell Atlas slice), or is GPU HPC available (justifying a PyTorch/JAX rollout backend alongside Numba)?
3. **External priors & embeddings:** Which biological priors (ENCODE ChIP-seq, ATAC-seq gating, STRING) and gene embeddings (ESM2, GO, scGPT) should be included in Stage 0 baselines and Stages 2–3?
4. **Scope of the `predict_knockout.jl` factor-of-2 fix:** Should `D_base = 2 * D_state` become the default in `predict_knockout.jl` (with a legacy flag to reproduce old manuscript runs), or stay strictly inside the new `sde_rollout.py`?
