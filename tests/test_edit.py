"""Operator-level tests for the protected contrast edit (synthetic matrices only)."""
import numpy as np
import pytest

from wsp.edit import UNIT_ROUNDOFF, cast, cast_check, contrast_edit, to_bfloat16


def rand(seed, *shape):
    return np.random.default_rng(seed).standard_normal(shape)


def test_method_doc_worked_example():
    W = np.array([[0.5, 0.5, 0.0]])
    hn, hd = np.array([1.0, 1, 0]), np.array([1.0, 0, 1])
    r = contrast_edit(W, (hd - hn)[:, None], np.zeros((1, 1)), Hp=hn[:, None])
    np.testing.assert_allclose(r.dW, [[1 / 6, -1 / 6, 1 / 3]], atol=1e-15)
    np.testing.assert_allclose([(W + r.dW) @ hn, (W + r.dW) @ hd], [[1.0], [1.0]], atol=1e-15)
    assert r.editable_rank == 1 and r.protected_rank == 1


def test_exact_when_consistent_and_protection_exact():
    W, Hp, Hc, C = rand(0, 6, 32), rand(1, 32, 20), rand(2, 32, 4), rand(3, 6, 4)
    r = contrast_edit(W, Hc, C, Hp)
    assert r.protected_rank == 20 and r.editable_rank == 4
    assert r.target_residual < 1e-12 * r.target_residual_before and r.status == "full"
    done = contrast_edit(W + r.dW, Hc, C, Hp)                     # re-requesting a met contrast
    assert done.status == "already_satisfied" and done.n_changed == 0
    assert np.linalg.norm(r.dW @ Hp) < 1e-12 * np.linalg.norm(W)


def test_minimum_norm_among_exact_solutions():
    W, Hp, Hc, C = rand(4, 3, 10), rand(5, 10, 4), rand(6, 10, 2), rand(7, 3, 2)
    r = contrast_edit(W, Hc, C, Hp)
    N = np.linalg.svd(np.hstack([Hp, Hc]).T)[2][6:].T          # directions invisible to Hp and Hc
    for k in range(3):                                            # adding them keeps feasibility
        alt = r.dW + rand(10 + k, 3, 4) @ N.T
        assert np.linalg.norm(alt) > np.linalg.norm(r.dW)


def test_least_squares_when_target_outside_editable_space():
    W, Hp, Hc, C = rand(8, 2, 6), rand(9, 6, 4), rand(10, 6, 5), rand(11, 2, 5)
    r = contrast_edit(W, Hc, C, Hp)                               # 5 targets, editable rank <= 2
    assert r.editable_rank == 2 and r.target_residual > 1e-3 and r.status == "partial"
    assert np.linalg.norm(r.dW @ Hp) < 1e-12
    Z = Hc - Hp @ np.linalg.lstsq(Hp, Hc, rcond=None)[0]
    D = C - W @ Hc
    best = np.linalg.norm(D - D @ np.linalg.pinv(Z, rcond=1e-10) @ Z)   # optimum given protection;
    # rcond matters: numpy's default keeps ~1e-16 noise singular values of Z and divides by them
    assert r.target_residual == pytest.approx(best, rel=1e-9)


@pytest.mark.parametrize("extra", [0, 4])
def test_infeasible_when_contrast_inside_protected_span(extra):
    Hc = rand(12, 12, 3)
    Hp = np.hstack([Hc @ rand(13, 3, 3), rand(14, 12, extra)]) if extra else np.eye(12)
    r = contrast_edit(rand(15, 4, 12), Hc, rand(16, 4, 3), Hp)
    assert r.infeasible and r.status == "infeasible" and r.editable_rank == 0 and r.n_changed == 0
    assert r.target_residual == r.target_residual_before


def test_ridge_shrinks_and_converges_to_pinv():
    W, Hp, Hc, C = rand(17, 5, 20), rand(18, 20, 8), rand(19, 20, 3), rand(20, 5, 3)
    exact = contrast_edit(W, Hc, C, Hp)
    norms = []
    for lam in (1e-9, 1e-2, 1e-1, 1.0):
        r = contrast_edit(W, Hc, C, Hp, ridge=lam)
        assert np.linalg.norm(r.dW @ Hp) < 1e-10
        norms.append(np.linalg.norm(r.dW))
    np.testing.assert_allclose(contrast_edit(W, Hc, C, Hp, ridge=1e-9).dW, exact.dW, atol=1e-6)
    assert all(a > b for a, b in zip(norms, norms[1:]))


def test_row_mask_leaves_other_rows_untouched():
    W, Hc, C = rand(21, 4, 8), rand(22, 8, 2), rand(23, 4, 2)
    r = contrast_edit(W, Hc, C, rows=[1, 3])
    assert np.all(r.dW[[0, 2]] == 0) and r.n_changed > 0


def test_deterministic_bitwise():
    args = (rand(24, 4, 16), rand(25, 16, 3), rand(26, 4, 3), rand(27, 16, 6))
    assert contrast_edit(*args).dW.tobytes() == contrast_edit(*args).dW.tobytes()


def test_bfloat16_emulation_matches_torch():
    torch = pytest.importorskip("torch")
    x = rand(28, 1000) * 10.0 ** rand(29, 1000)
    ref = torch.tensor(x, dtype=torch.float32).to(torch.bfloat16).to(torch.float64).numpy()
    np.testing.assert_array_equal(to_bfloat16(x).astype(np.float64), ref)


@pytest.mark.parametrize("dtype", ["float32", "float16", "bfloat16"])
def test_low_precision_drift_is_bounded_not_zero(dtype):
    W, Hp, Hc, C = rand(30, 6, 32), rand(31, 32, 20), rand(32, 32, 4), rand(33, 6, 4)
    r = contrast_edit(W, Hc, C, Hp)
    drift, bound, changed, ok = cast_check(W, r.dW, Hp, dtype)
    assert ok and drift > 0 and changed == W.size              # dense edit: not exact after casting
    assert np.max(np.abs(cast(W, dtype) - W) / np.abs(W)) <= UNIT_ROUNDOFF[dtype] * (1 + 1e-12)
