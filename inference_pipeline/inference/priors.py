"""
Calibrated sparse external biological prior potentials (H0, H1, H2) for directed
regulatory inference.

Convention
----------
- W[target, source] encodes edge source -> target, diag(W) = 0.
- S_assay[target, source] in {-1, 0, +1}:
    0  : no binding/interaction call
   +1  : positive (activating) call
   -1  : negative (inhibiting) call
- Returned potential tensor P[target, source, s_idx] gives the negative
  log-likelihood ratio relative to W[target, source] = 0:
    s_idx = 0 : W < 0
    s_idx = 1 : W == 0  (always 0.0)
    s_idx = 2 : W > 0
"""
import numpy as np


def simulate_unary_assay(W_true, r=0.80, f=0.04, q=0.88, seed=42):
    """
    Simulate noisy unary biological evidence (e.g., ChIP-seq / TF-binding assay):
      - r: true-positive detection probability on true edges (W != 0)
      - f: false-positive call probability on non-edges (W == 0)
      - q: sign accuracy on detected true edges
    """
    rng = np.random.default_rng(seed)
    Wt = np.asarray(W_true, dtype=np.float64)
    N = Wt.shape[0]
    mask = Wt != 0
    hit = rng.random((N, N)) < np.where(mask, r, f)
    true_sign = np.sign(Wt).astype(np.int8)
    flip = np.where(rng.random((N, N)) < q, 1, -1).astype(np.int8)
    rand_sign = rng.choice(np.array([-1, 1], dtype=np.int8), size=(N, N))
    S = np.where(hit, np.where(mask, true_sign * flip, rand_sign), 0).astype(np.int8)
    np.fill_diagonal(S, 0)
    return S


def build_unary_prior_potentials(S_assay, level=0, r=0.80, f=0.04, q=0.88):
    """
    Build exact (N, N, 3) negative log-likelihood ratio tensor relative to W = 0:
      - level == 0 (H0): all zeros (no external prior)
      - level == 1 (H1): unsigned presence likelihood ratio (ignores sign of S)
      - level == 2 (H2): signed presence + sign-consistency likelihood ratio
    """
    S = np.asarray(S_assay, dtype=np.int8)
    N = S.shape[0]
    pot = np.zeros((N, N, 3), dtype=np.float64)
    if level <= 0:
        return pot

    r = float(np.clip(r, 1e-4, 1.0 - 1e-4))
    f = float(np.clip(f, 1e-4, 1.0 - 1e-4))
    q = float(np.clip(q, 1e-4, 1.0 - 1e-4))

    no_call = (S == 0)
    pos_call = (S == 1)
    neg_call = (S == -1)
    any_call = pos_call | neg_call

    # Missed call (S == 0): -log(P(0|edge) / P(0|no edge)) = log((1-f)/(1-r))
    miss_llr = np.log((1.0 - f) / (1.0 - r))
    pot[:, :, 0][no_call] = miss_llr
    pot[:, :, 2][no_call] = miss_llr

    if level == 1:
        # Unsigned call (|S| == 1): -log(r / f) = log(f / r)
        hit_llr = np.log(f / r)
        pot[:, :, 0][any_call] = hit_llr
        pot[:, :, 2][any_call] = hit_llr
    else:
        # Signed call (H2): P(+1 | +edge) = r*q, P(+1 | -edge) = r*(1-q), P(+1 | no edge) = f/2
        match_llr = -np.log((r * q) / (0.5 * f))
        mismatch_llr = -np.log((r * (1.0 - q)) / (0.5 * f))
        pot[:, :, 2][pos_call] = match_llr
        pot[:, :, 0][pos_call] = mismatch_llr
        pot[:, :, 0][neg_call] = match_llr
        pot[:, :, 2][neg_call] = mismatch_llr

    # Enforce zero diagonal
    idx = np.arange(N)
    pot[idx, idx, :] = 0.0
    return pot


def calibrate_unary_rates_on_seen(S_assay, W_seen_est, seen_targets, alpha=1.0):
    """
    Estimate (r, f, q) strictly from seen columns (never touching unseen targets)
    using Beta/Dirichlet-smoothed counts.
    """
    S = np.asarray(S_assay, dtype=np.int8)
    W = np.asarray(W_seen_est, dtype=np.float64)
    N = S.shape[0]
    seen = np.asarray(seen_targets, dtype=int)
    mask = np.zeros((N, N), dtype=bool)
    mask[:, seen] = True
    np.fill_diagonal(mask, False)

    e_true = (W != 0) & mask
    e_false = (W == 0) & mask
    call = (S != 0) & mask

    tp = float((e_true & call).sum())
    fn = float((e_true & (~call)).sum())
    fp = float((e_false & call).sum())
    tn = float((e_false & (~call)).sum())
    r_hat = (tp + alpha) / (tp + fn + 2.0 * alpha)
    f_hat = (fp + alpha) / (fp + tn + 2.0 * alpha)

    sign_ok = float(((np.sign(S) == np.sign(W)) & e_true & call).sum())
    sign_tot = tp
    q_hat = (sign_ok + 2.0 * alpha) / (sign_tot + 4.0 * alpha)

    return float(np.clip(r_hat, 0.05, 0.99)), float(np.clip(f_hat, 0.002, 0.5)), float(np.clip(q_hat, 0.5, 0.99))
