"""Forward-only editing primitives for one affine layer y = W h + b, restricted to selected output rows.

Adaptations of established NLP editing methods to robot-policy coordination contrasts (see docs/03_METHOD.md):
targets are physically defined contrasts or concepts, never values obtained by gradient descent, and nothing is
trained. Column convention: W is m x d; keys/activations are d x n. All solves in float64.

- alphaedit:  AlphaEdit (Fang et al., 2410.02355) null-space constrained update, applied as dW = Delta P where
              P projects onto the null space of the protected keys K0 (so dW K0 = 0 up to the eigen threshold).
- memit:      MEMIT/EMMET-style batched ridge with covariance-weighted soft preservation,
              dW = R K^T (lam * K0 K0^T / n0 + K K^T)^-1  (Meng et al., 2210.07229).
- rank_one:   ROME-style rank-one remapping of one key k* (Meng et al., 2202.05262),
              dW = (v* - W k*) (C^-1 k*)^T / (k*^T C^-1 k*), with C the second moment of normal keys.
- leace:      LEACE least-squares concept erasure (Belrose et al., 2306.03819) of a binary concept z from the
              layer input, folded into the selected rows: h -> h - Wz^+ P Wz (h - mu), Wz = Sigma^-1/2,
              P = orthogonal projector onto span(Wz Sigma_hz).
- emmet:      EMMET-style equality-constrained batched edit (Gupta et al., 2403.14236): minimise ||dW K0|| subject
              to (W + dW) U = V on r principal target key directions U,
              dW = (V - W U) (U^T C0^-1 U)^-1 U^T C0^-1, C0 = K0 K0^T / n0 + ridge I.
- project_out: output-subspace projection folded into the producing layer (direct tensor assignment):
              W' = (I - s Q Q^T) W, b' = (I - s Q Q^T) b, Q = target-contrast output directions orthogonalised
              against the protected output subspace (ours; LEACE-like but in output space, exact for any input).
- neuron:     direct neuron-level programming: input units j with high target-contrast activity and low protected
              activity get their outgoing column scaled, W[:, j] <- (1 - s) W[:, j] (ours).
"""
import numpy as np


def _rows_only(W, rows, dW_rows):
    dW = np.zeros_like(W, dtype=np.float64)
    dW[rows] = dW_rows
    return dW


def nullspace_projector(K0, eig_tol=1e-2):
    """P onto the null space of K0 K0^T (eigenvalues below eig_tol * largest), as in AlphaEdit."""
    G = K0 @ K0.T
    w, V = np.linalg.eigh(G)
    U = V[:, w < eig_tol * max(w.max(), 1e-300)]
    return U @ U.T, int(G.shape[0] - U.shape[1])


def alphaedit(W, rows, K1, R, K0, eig_tol=1e-2):
    """Target keys K1 with desired row residuals R (= desired - W K1 on `rows`); exact preservation of K0."""
    P, prot_rank = nullspace_projector(K0, eig_tol)
    A = K1 @ K1.T @ P + np.eye(W.shape[1])
    dW_rows = np.linalg.solve(A.T, (R @ K1.T @ P).T).T @ P
    return _rows_only(W, rows, dW_rows), {"protected_rank": prot_rank}


def memit(W, rows, K1, R, K0, lam=1.0):
    C0 = K0 @ K0.T / max(K0.shape[1], 1)
    A = lam * C0 + K1 @ K1.T
    dW_rows = np.linalg.solve(A.T, (R @ K1.T).T).T
    return _rows_only(W, rows, dW_rows), {"lambda": lam}


def rank_one(W, rows, k, v_rows, K0, ridge=1e-6):
    C = K0 @ K0.T / max(K0.shape[1], 1)
    C = C + ridge * np.trace(C) / C.shape[0] * np.eye(C.shape[0])
    u = np.linalg.solve(C, k)
    dW_rows = np.outer(v_rows - W[rows] @ k, u) / float(u @ k)
    return _rows_only(W, rows, dW_rows), {"key_norm": float(np.linalg.norm(k))}


def leace(W, b, rows, X, z, ridge=1e-6):
    """Erase binary concept z (n,) from inputs X (d x n) for the selected rows. Returns (dW, db)."""
    mu = X.mean(1, keepdims=True)
    Xc = X - mu
    S = Xc @ Xc.T / X.shape[1]
    S = S + ridge * np.trace(S) / S.shape[0] * np.eye(S.shape[0])
    w, V = np.linalg.eigh(S)
    Wz = V @ np.diag(w ** -0.5) @ V.T                    # whitening
    Wz_inv = V @ np.diag(w ** 0.5) @ V.T
    s_hz = Xc @ (z - z.mean()) / X.shape[1]              # cross-covariance, d
    u = Wz @ s_hz
    u = u / max(np.linalg.norm(u), 1e-300)
    E = Wz_inv @ np.outer(u, u) @ Wz                     # oblique eraser component: h_erased = h - E (h - mu)
    dW_rows = -W[rows] @ E
    db = np.zeros(W.shape[0])
    db[rows] = (W[rows] @ E @ mu).ravel()
    return _rows_only(W, rows, dW_rows), db, {"concept_dims": 1}


def principal(K, r):
    """r leading left singular vectors of K (d x n)."""
    U = np.linalg.svd(K, full_matrices=False)[0]
    return U[:, :max(1, min(r, U.shape[1]))]


def emmet(W, rows, U, V_rows, K0, ridge=1e-3):
    """Equality-constrained batched edit on key directions U (d x r): (W + dW)[rows] U = V_rows exactly
    (up to the ridge on C0), minimising the preservation error ||dW K0||."""
    C0 = K0 @ K0.T / max(K0.shape[1], 1)
    C0 = C0 + ridge * max(np.trace(C0) / C0.shape[0], 1e-8) * np.eye(C0.shape[0])   # floor: all-zero keys
    Ci_U = np.linalg.solve(C0, U)
    M = U.T @ Ci_U
    dW_rows = (V_rows - W[rows] @ U) @ np.linalg.solve(M, Ci_U.T)
    return _rows_only(W, rows, dW_rows), {"constraints": int(U.shape[1]), "cond_UtC0iU": float(np.linalg.cond(M))}


def project_out(W, b, rows, Yt, Yp, k=2, strength=1.0, protect_energy=0.99):
    """Remove k target-contrast output directions (Yt: |rows| x n) after orthogonalising them against the protected
    output subspace (Yp, leading directions holding `protect_energy` of its energy)."""
    Up, sp, _ = np.linalg.svd(Yp, full_matrices=False)
    q = int(np.searchsorted(np.cumsum(sp ** 2) / max((sp ** 2).sum(), 1e-300), protect_energy) + 1)
    Up = Up[:, :min(q, Up.shape[1] - 1)] if Up.shape[1] > 1 else Up[:, :0]
    R = Yt - Up @ (Up.T @ Yt)
    kept = float(np.linalg.norm(R) ** 2 / max(np.linalg.norm(Yt) ** 2, 1e-300))
    Q = principal(R, k)
    Pm = strength * Q @ Q.T
    dW = np.zeros_like(W, dtype=np.float64)
    db = np.zeros(W.shape[0])
    dW[rows] = -Pm @ W[rows]
    db[rows] = -Pm @ b[rows]
    return dW, db, {"directions": int(Q.shape[1]), "protected_dims": int(Up.shape[1]),
                    "target_energy_outside_protected": round(kept, 4)}


def neuron(W, dK_target, dK_protect, K_normal, k=16, strength=1.0, eps=1e-8):
    """Select k input units by selectivity = rms(target contrast) / (rms(protected contrast) + 0.1 std(normal) +
    floor), scale their outgoing columns by (1 - strength). The floor (0.1 x median denominator over units) keeps
    near-silent units (e.g. dead ReLUs, whose ratio is 0/0) from ranking first."""
    a = np.sqrt((dK_target ** 2).mean(1))
    p = np.sqrt((dK_protect ** 2).mean(1)) if dK_protect.size else np.zeros_like(a)
    den = p + 0.1 * K_normal.std(1)
    score = a / (den + 0.1 * np.median(den) + eps)
    units = np.argsort(-score)[:k]
    dW = np.zeros_like(W, dtype=np.float64)
    dW[:, units] = -strength * W[:, units]
    return dW, {"units": units.tolist(), "selectivity": [round(float(score[j]), 3) for j in units],
                "target_share": round(float(a[units].sum() / max(a.sum(), 1e-300)), 4)}
