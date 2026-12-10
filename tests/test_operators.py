"""Property tests for the forward-only editing primitives (synthetic data only)."""
import numpy as np

from wsp import operators as O


def _setup(seed=0, m=6, d=24, n1=5, n0=10):
    g = np.random.default_rng(seed)
    return g.standard_normal((m, d)), g.standard_normal((d, n1)), g.standard_normal((d, n0)), np.array([3, 4, 5])


def test_alphaedit_preserves_protected_keys_and_rows():
    W, K1, K0, rows = _setup()
    R = -W[rows] @ K1
    dW, info = O.alphaedit(W, rows, K1, R, K0)
    assert np.abs(dW @ K0).max() < 1e-8 and info["protected_rank"] == K0.shape[1]
    assert np.all(dW[[0, 1, 2]] == 0)
    before, after = np.linalg.norm(W[rows] @ K1), np.linalg.norm((W + dW)[rows] @ K1)
    assert after < before


def test_memit_tradeoff_with_lambda():
    W, K1, K0, rows = _setup()
    R = -W[rows] @ K1
    fits, drifts = [], []
    for lam in (1e-3, 1e3):
        dW, _ = O.memit(W, rows, K1, R, K0, lam)
        fits.append(np.linalg.norm((W + dW)[rows] @ K1))
        drifts.append(np.linalg.norm(dW @ K0))
    assert fits[0] < fits[1] and drifts[0] > drifts[1]


def test_rank_one_hits_target_on_key():
    W, K1, K0, rows = _setup()
    k = K1.mean(1)
    dW, _ = O.rank_one(W, rows, k, np.zeros(len(rows)), K0)
    assert np.allclose((W + dW)[rows] @ k, 0, atol=1e-9) and np.linalg.matrix_rank(dW) == 1


def test_leace_removes_linear_concept_from_selected_rows():
    g = np.random.default_rng(1)
    d, n = 12, 4000
    z = (g.random(n) < 0.5).astype(float)
    X = g.standard_normal((d, n)) + np.outer(g.standard_normal(d), z) * 2
    W, b = g.standard_normal((5, d)), np.zeros(5)
    rows = np.array([1, 2])
    dW, db, _ = O.leace(W, b, rows, X, z)
    Y = (W + dW) @ X + (b + db)[:, None]
    cov = (Y - Y.mean(1, keepdims=True)) @ (z - z.mean()) / n
    assert np.abs(cov[rows]).max() < 1e-8               # erased rows carry no linear information about z
    assert np.allclose(dW[[0, 3, 4]], 0)


def test_emmet_projection_neuron():
    import numpy as np
    from wsp import operators as O
    rng = np.random.default_rng(1)
    W, b = rng.normal(size=(6, 10)), rng.normal(size=6)
    K0 = rng.normal(size=(10, 40))
    U = O.principal(rng.normal(size=(10, 5)), 2)
    V = 0.5 * W[[0, 1, 2]] @ U
    dW, info = O.emmet(W, [0, 1, 2], U, V, K0, ridge=1e-9)
    assert np.allclose((W + dW)[[0, 1, 2]] @ U, V, atol=1e-6) and not dW[3:].any()
    # projection: protected outputs unchanged when orthogonal to the removed directions
    Yp = np.zeros((3, 4)); Yp[0] = 1.0
    Yt = np.zeros((3, 4)); Yt[1] = 1.0
    dW, db, info = O.project_out(W, b, [0, 1, 2], Yt, Yp, k=1)
    assert np.allclose(dW[0], 0) and np.allclose(dW[1], -W[1]) and info["target_energy_outside_protected"] == 1.0
    dT, dP = np.zeros((10, 8)), np.zeros((10, 8)); dT[3] = 5.0; dP[4] = 5.0
    dW, info = O.neuron(W, dT, dP, rng.normal(size=(10, 30)), k=1)
    assert info["units"] == [3] and np.allclose(dW[:, 3], -W[:, 3]) and not np.delete(dW, 3, 1).any()


def test_neuron_ignores_silent_units():
    import numpy as np
    from wsp import operators as O
    rng = np.random.default_rng(0)
    K = rng.normal(size=(20, 50)); K[:5] = 0.0                      # 5 dead units
    dT = rng.normal(size=(20, 30)) * 0.1; dT[:5] = 1e-9; dT[7] *= 20  # unit 7 is target-selective
    dP = rng.normal(size=(20, 30)) * 0.1; dP[:5] = 0.0
    _, info = O.neuron(np.ones((4, 20)), dT, dP, K, k=1)
    assert info["units"] == [7]
