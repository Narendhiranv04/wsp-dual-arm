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
