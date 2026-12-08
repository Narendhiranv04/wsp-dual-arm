"""Synthetic dual-arm policy: suppress spurious coupling, keep necessary coupling and local skill."""
import numpy as np
import pytest

from wsp import toy
from wsp.edit import cast_check, contrast_edit

TOL = 1e-12


@pytest.fixture(scope="module")
def problem():
    return toy.build_problem()


def test_baseline_has_both_dependencies():
    s = toy.summarize(toy.W0)
    for k in ("ind_vR_per_Lhold", "ind_vL_per_Rhold", "hand_vR_per_Lhold", "hand_vL_per_Rhold"):
        assert s[k] == pytest.approx(-0.8)
    assert s["release_change_if_receiver_held"] == pytest.approx(-1.0)
    assert s["local_max_response_to_Rhold"] == 0.0


def test_protected_edit_selectively_removes_spurious_coupling(problem):
    Hc, C, Hp = problem
    r = contrast_edit(toy.W0, Hc, C, Hp)
    assert (r.protected_rank, r.editable_rank, r.n_changed) == (7, 2, 2)
    np.testing.assert_allclose(r.editable_sv[:2], np.sqrt(0.3), atol=1e-12)
    W1 = toy.W0 + r.dW
    before, after = toy.summarize(toy.W0), toy.summarize(W1)
    assert abs(after["ind_vR_per_Lhold"]) < TOL and abs(after["ind_vL_per_Rhold"]) < TOL
    for k in ("hand_vR_per_Lhold", "hand_vL_per_Rhold", "release_change_if_receiver_held",
              "local_max_response_to_Rhold"):
        assert after[k] == pytest.approx(before[k], abs=TOL)
    np.testing.assert_allclose(after["local_actions"], before["local_actions"], atol=TOL)
    np.testing.assert_allclose(after["ind_normal_actions"], before["ind_normal_actions"], atol=TOL)


def test_held_out_probe_actions_and_contrasts(problem):
    """Every held-out probe: protected contexts unchanged, independent contrasts zeroed per arm."""
    W1 = toy.W0 + contrast_edit(toy.W0, *problem).dW
    t0, t1 = toy.dependency_table(toy.W0), toy.dependency_table(W1)
    for ctx in ("hand", "local"):
        for (a, d, c0, y0), (_, _, c1, y1) in zip(t0[ctx], t1[ctx]):
            np.testing.assert_allclose(c1, c0, atol=TOL)
            np.testing.assert_allclose(y1, y0, atol=TOL)
    for (a, d, c0, y0), (_, _, c1, y1) in zip(t0["ind"], t1["ind"]):
        other, own = (1, 0) if a == "L" else (0, 1)
        assert abs(c1[other]) < TOL and c1[own] == pytest.approx(c0[own], abs=TOL)
        np.testing.assert_allclose(y1, y0, atol=TOL)              # unperturbed actions unchanged


def test_unconstrained_edit_damages_necessary_coupling(problem):
    Hc, C, Hp = problem
    r = contrast_edit(toy.W0, Hc, C)                              # same targets, no protection
    s = toy.summarize(toy.W0 + r.dW)
    assert abs(s["ind_vL_per_Rhold"]) < TOL                       # target met ...
    assert s["hand_vL_per_Rhold"] == pytest.approx(-0.4)          # ... but handover waiting halved
    assert np.linalg.norm(r.dW @ Hp) > 0.1


def test_individual_action_target_is_not_a_relational_target():
    xs, target, current = toy.single_state_problem()
    r = contrast_edit(toy.W0, xs, target)                         # fix one action value only
    assert r.target_residual < TOL
    s = toy.summarize(toy.W0 + r.dW)
    assert s["ind_normal_actions"][0, 0] == pytest.approx(1 + 0.24 / 1.18)   # normal action moved
    assert s["ind_vL_per_Rhold"] < -0.6                           # dependence largely remains
    s2 = toy.summarize(toy.W0 + contrast_edit(toy.W0, xs, target, toy.build_problem()[2]).dW)
    assert abs(s2["ind_vL_per_Rhold"]) < TOL                      # with protection: this direction only
    assert s2["ind_vR_per_Lhold"] == pytest.approx(-0.8)


def test_infeasible_if_target_states_are_protected():
    Hc, C, Hp = toy.build_problem(protect_target=True)
    r = contrast_edit(toy.W0, Hc, C, Hp)
    assert r.infeasible and r.n_changed == 0


@pytest.mark.parametrize("dtype", ["float32", "float16", "bfloat16"])
def test_toy_edit_survives_casting(problem, dtype):
    Hc, C, Hp = problem
    r = contrast_edit(toy.W0, Hc, C, Hp)
    drift, bound, changed, ok = cast_check(toy.W0, r.dW, Hp, dtype)
    assert ok and changed == 2
