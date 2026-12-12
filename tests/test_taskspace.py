import numpy as np

from wsp import taskspace as TS


def _trace(T, hz=50, hold=None):
    """Right gripper moves 0.1 m/s along x except during the hold; left stays still; box lifted at 20, dropped at 40."""
    tr, x = [], 0.0
    for t in range(T):
        if not (hold and hold[0] <= t < hold[0] + hold[1]):
            x += 0.1 / hz
        z = 0.02 + (0.05 if 20 <= t < 40 else 0.0)
        tr.append({"left": np.array([0.0, 0.3, 0.2]), "right": np.array([x, -0.3, 0.2]), "R_left": np.eye(3),
                   "R_right": np.eye(3), "box": np.array([0.0, 0.0, z])})
    return tr


def test_metrics_motion_drops_and_stages():
    T, hz = 100, 50
    st = [0] * 10 + [1] * 10 + [2] * 20 + [3] * 30 + [4] * 30
    m = TS.metrics(_trace(T, hz), st, hz)
    assert m["success"] and abs(m["time_success_s"] - 70 / hz) < 1e-9
    assert m["stationary_left_outside_hold"] == 1.0 and m["stationary_right_outside_hold"] < 0.05
    assert abs(m["path_right"] - 0.1 / hz * 70) < 1e-6          # moves t -> t+1 for t = 0..69 (success at 70)
    assert m["box_drops"] == 1 and abs(m["box_max_height"] - 0.05) < 1e-9
    assert m["t_stage3_s"] == 40 / hz and m["rel_angle_at_contact_deg"] == 0.0


def test_metrics_hold_window():
    T, hz, hold = 100, 50, (30, 20)
    st = [0] * 60 + [3] * 10 + [4] * 30
    m = TS.metrics(_trace(T, hz, hold), st, hz, hold=hold)
    assert m["stationary_right_hold"] > 0.9 and m["path_right_hold"] < 0.1 / hz * 2
    assert m["release_to_contact_s"] == (60 - 50) / hz and m["release_to_success_s"] == (70 - 50) / hz


def test_explained_by_flags_slowdown_only():
    row = lambda s, t: {"seed": s, "nominal": {"time_success_s": t, "stationary_left_outside_hold": 0.2,
                                              "stationary_right_outside_hold": 0.2, "path_left": 1.0, "path_right": 1.0,
                                              "box_drops": 0}}
    res = {"original": [row(s, 4.0) for s in range(5)], "edited": [row(s, 5.0) for s in range(5)]}
    f = TS.explained_by(res)
    assert f["slowdown"]["flag"] and not f["stationary_arm"]["flag"] and not f["degraded_progress"]["flag"]
    assert f["gain_explained"]
