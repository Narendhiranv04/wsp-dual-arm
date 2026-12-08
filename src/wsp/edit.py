"""Protected contrast editing of one affine layer y = W h + b (docs/03_METHOD.md, section C).

Column convention: W is m x d, activations are d x n column stacks. Everything is solved in
float64 with thin SVDs; no gradients, no optimizer, no randomness. These are known linear-algebra
building blocks (least squares / null-space projection), not a novel contribution.
"""
from dataclasses import dataclass, field

import numpy as np


def svd_basis(A, rtol=1e-10):
    """Orthonormal basis of span(A) (d x r) and all singular values; rank uses s > rtol * s_max."""
    A = np.asarray(A, dtype=np.float64)
    if A.size == 0:
        return np.zeros((A.shape[0], 0)), np.zeros(0)
    U, s, _ = np.linalg.svd(A, full_matrices=False)
    r = int(np.sum(s > rtol * max(s[0], 1e-300))) if s.size else 0
    return U[:, :r], s


def project_out(U, X):
    """P X with P = I - U U^T, applied in factorized form (never materializes d x d)."""
    return X - U @ (U.T @ X)


@dataclass
class EditReport:
    dW: np.ndarray                 # m x d update (zero outside `rows`)
    rows: np.ndarray               # output rows that were allowed to change
    protected_rank: int
    protected_sv: np.ndarray       # singular values of H_p
    editable_rank: int
    editable_sv: np.ndarray        # singular values of Z = P H_c
    target_residual: float         # ||(W + dW) H_c - C_desired||_F on edited rows
    target_residual_before: float  # same with dW = 0
    protected_residual: float      # ||dW H_p||_F (0 up to round-off for the exact projector)
    rel_norm: float                # ||dW||_F / ||W||_F
    n_changed: int                 # scalar parameters with dW != 0
    infeasible: bool               # no editable direction exists (Z == 0) while D != 0
    notes: list = field(default_factory=list)
    status: str = ""               # already_satisfied | full | partial | infeasible


def contrast_edit(W, Hc, C_desired, Hp=None, rows=None, ridge=0.0, rtol=1e-10, clean=1e-12):
    """Minimum-norm edit with dW H_p = 0 and dW H_c ~= C_desired - W H_c.

    Hc: d x n paired activation differences h(x~) - h(x).  C_desired: m x n desired output contrasts
    (every listed row is a constraint; to leave a row free, exclude it via `rows`).
    Hp: d x k protected activation columns (states and/or contrasts that must not move).
    ridge = 0: dW = D Z^+ P.   ridge > 0: dW = D (Z^T Z + ridge I)^-1 Z^T P (dual form).
    Rank decisions are relative to the scale of H_c (not of Z), so a numerically empty editable
    space is reported as rank 0. Entries |dW| <= clean * max|dW| are float64 round-off and are zeroed;
    all residuals are computed after that cleanup.
    """
    W = np.asarray(W, dtype=np.float64)
    Hc = np.atleast_2d(np.asarray(Hc, dtype=np.float64))
    C = np.asarray(C_desired, dtype=np.float64).reshape(W.shape[0], Hc.shape[1])
    rows = np.arange(W.shape[0]) if rows is None else np.asarray(rows)
    Hp = np.zeros((W.shape[1], 0)) if Hp is None else np.atleast_2d(np.asarray(Hp, np.float64))
    Up, sp = svd_basis(Hp, rtol)
    Z = project_out(Up, Hc)
    D = C[rows] - W[rows] @ Hc
    scale = np.linalg.norm(Hc, 2) if Hc.size else 0.0
    sz = np.linalg.svd(Z, compute_uv=False)
    zrank = int(np.sum(sz > rtol * max(scale, 1e-300)))
    notes = []
    if ridge > 0:
        G = Z.T @ Z + ridge * np.eye(Z.shape[1])
        dW_rows = np.linalg.solve(G, D.T).T @ Z.T
    else:
        U, s, Vt = np.linalg.svd(Z, full_matrices=False)
        keep = s > rtol * max(scale, 1e-300)
        Zpinv = (Vt[keep].T / s[keep]) @ U[:, keep].T      # n x d
        dW_rows = D @ Zpinv
    dW_rows = project_out(Up, dW_rows.T).T                  # right-multiply by P (exact protection)
    satisfied = np.linalg.norm(D) <= 1e-10 * max(np.linalg.norm(C[rows]), 1.0)
    if satisfied:                                           # nothing requested: do not fit noise
        dW_rows = np.zeros_like(dW_rows)
    if dW_rows.size and np.abs(dW_rows).max() > 0:
        dW_rows[np.abs(dW_rows) <= clean * np.abs(dW_rows).max()] = 0.0
    dW = np.zeros_like(W)
    dW[rows] = dW_rows
    res = float(np.linalg.norm((W[rows] + dW_rows) @ Hc - C[rows]))
    res0 = float(np.linalg.norm(D))
    infeasible = zrank == 0 and not satisfied
    if infeasible:
        notes.append("desired contrast lies entirely in the protected span: the only feasible edit is zero")
    elif res > 1e-8 * max(res0, 1.0):
        notes.append("ridge shrinkage: target deliberately not met exactly" if ridge > 0 else
                     "D is not in the row space of Z: least-squares fit, target not met exactly")
    if Up.shape[1] == W.shape[1]:
        notes.append("protected activations span all of R^d")
    tol = 1e-8 * max(res0, 1.0)
    status = ("already_satisfied" if satisfied else "infeasible" if infeasible
              else "full" if res <= tol else "partial")
    return EditReport(dW, rows, Up.shape[1], sp, zrank, sz, res, res0,
                      float(np.linalg.norm(dW @ Hp)) if Hp.size else 0.0,
                      float(np.linalg.norm(dW) / max(np.linalg.norm(W), 1e-300)),
                      int(np.count_nonzero(dW)), bool(infeasible), notes, status)


def to_bfloat16(x):
    """Round float values to bfloat16 precision (round-to-nearest-even), returned as float32."""
    b = np.asarray(x, dtype=np.float32).view(np.uint32).astype(np.uint64)
    b = (b + 0x7FFF + ((b >> 16) & 1)) & 0xFFFF0000
    return b.astype(np.uint32).view(np.float32)


def cast(x, dtype):
    """Simulate storing weights in a lower precision ('float16' | 'bfloat16' | 'float32')."""
    if dtype == "bfloat16":
        return to_bfloat16(x).astype(np.float64)
    return np.asarray(x, dtype=dtype).astype(np.float64)


UNIT_ROUNDOFF = {"float32": 2.0**-24, "float16": 2.0**-11, "bfloat16": 2.0**-8}


def cast_check(W, dW, H, dtype):
    """Change of protected outputs caused by storing W and W + dW in `dtype`.

    Returns (max |fl(W+dW) H - fl(W) H|, elementwise bound 2u (|W|+|W+dW|)|H|, n_changed_after_cast).
    The bound is a first-order rounding bound, so we compare against it, not against exact zero;
    1e-15 absolute slack covers float64 round-off in evaluating the drift itself.
    """
    u = UNIT_ROUNDOFF[dtype]
    W0, W1 = cast(W, dtype), cast(W + dW, dtype)
    diff = np.abs((W1 - W0) @ H)
    bound = 2 * u * (np.abs(W) + np.abs(W + dW)) @ np.abs(H)
    return float(diff.max(initial=0.0)), float(bound.max(initial=0.0)), int(np.count_nonzero(W1 != W0)), \
        bool(np.all(diff <= bound + 1e-15))
