"""SYNTHETIC dual-arm policy for testing the compiler. Not a robot policy, not empirical evidence.

Observation x = [c_ind, c_hand, c_local, pL, pR, g]: one-hot context (independent reaching,
handover, left-arm-local task), each arm's progress in [0, 1], receiver-secure flag g.
Policy: h = relu(A x) (9 units, hand-written), y = W h with outputs [vL, vR, relL]
(left/right progress velocity, left gripper release command).

Baseline behaviour, by construction:
  * independent context: each arm slows when the OTHER arm lags (spurious cross-arm dependence);
  * handover context: the same lag features make the giver wait for the receiver (necessary here,
    by our synthetic task contract) and the giver releases only if the receiver is secure (event);
  * local context: the left arm moves on its own progress only; the right arm is idle.
The shared lag units (3, 4) carry both the spurious and the necessary dependence; context-gated
lag units (6, 7) exist in the representation but are unused by W. Whether real policies contain
such an editable split is exactly what P2 must test; here it is assumed.
"""
import numpy as np

OUT = ("vL", "vR", "relL")
UNITS = ("ind", "hand", "local", "lagL", "lagR", "secure", "lagL_ind", "lagR_ind", "remainL")
A = np.array([
    # c_ind c_hand c_local pL   pR   g
    [1, 0, 0, 0, 0, 0],      # 0 ind
    [0, 1, 0, 0, 0, 0],      # 1 hand
    [0, 0, 1, 0, 0, 0],      # 2 local
    [0, 0, -1, -1, 1, 0],    # 3 lagL: left behind right (not in local ctx)
    [0, 0, -1, 1, -1, 0],    # 4 lagR: right behind left (not in local ctx)
    [0, 1, 0, 0, 0, 1],      # 5 secure (bias -1): receiver secure during handover
    [0, -1, -1, -1, 1, 0],   # 6 lagL_ind: lagL gated to the independent context
    [0, -1, -1, 1, -1, 0],   # 7 lagR_ind
    [0, 0, 1, -1, 0, 0],     # 8 remainL: remaining local distance
], dtype=np.float64)
A_BIAS = np.array([0, 0, 0, 0, 0, -1, 0, 0, 0], dtype=np.float64)
W0 = np.zeros((3, 9))
W0[0, [0, 1, 2, 4, 8]] = [1.0, 0.6, 0.4, -0.8, 0.5]   # vL: slows when right lags (unit 4)
W0[1, [0, 1, 3]] = [1.0, 0.6, -0.8]                   # vR: slows when left lags (unit 3)
W0[2, 5] = 1.0                                        # relL: release iff receiver secure
PARK = 0.5                                            # idle right-arm progress in the local task


def obs(ctx, pL, pR, g=0.0):
    c = {"ind": (1, 0, 0), "hand": (0, 1, 0), "local": (0, 0, 1)}[ctx]
    return np.array([*c, pL, pR, g], dtype=np.float64)


def hidden(x):
    return np.maximum(A @ x + A_BIAS, 0.0)


def act(W, x):
    return W @ hidden(x)


def hold(x, arm, delay):
    """Physically: one arm is held, so its progress lags by `delay`. For the handover receiver
    (right arm), being held before grasp also means it is not yet secure."""
    x = x.copy()
    x[3 if arm == "L" else 4] -= delay
    assert x[3] >= 0 and x[4] >= 0, "a held arm cannot have negative progress"
    if arm == "R" and x[1] == 1:
        x[5] = 0.0
    return x


def pair_contrast(W, x, arm, delay):
    """C(i <- j): action difference under an arm-j hold, at the same randomness (deterministic here)."""
    return act(W, hold(x, arm, delay)) - act(W, x)


def grid(ctx, ps=(0.4, 0.6, 0.8), delays=(0.1, 0.3), g=1.0):
    """Normal states and paired holds of both arms. Kept small and away from the relu kinks."""
    return [(obs(ctx, p, p, g), arm, d) for p in ps for d in delays for arm in ("L", "R")]


def build_problem(ps=(0.4, 0.6, 0.8), delays=(0.1, 0.3), protect_target=False):
    """Hc, C_desired (independent pairs) and protected columns Hp, all from calibration states."""
    ind = grid("ind", ps, delays)
    Hc = np.stack([hidden(hold(x, a, d)) - hidden(x) for x, a, d in ind], 1)
    C = np.zeros((3, Hc.shape[1]))
    for k, (x, a, d) in enumerate(ind):        # desired: the held arm's own response is kept,
        base = pair_contrast(W0, x, a, d)      # the other arm's response is removed
        C[0 if a == "L" else 1, k] = base[0 if a == "L" else 1]
        C[2, k] = base[2]
    prot = [hidden(x) for x, _, _ in ind]                                   # normal ind states
    prot += [hidden(y) for x, a, d in grid("hand", ps, delays) for y in (x, hold(x, a, d))]
    prot += [hidden(obs("local", p, PARK)) for p in ps]
    prot += [hidden(hold(obs("local", p, PARK), "R", 0.2)) for p in ps]
    if protect_target:                          # infeasibility probe: protect what we try to edit
        prot += [hidden(hold(x, a, d)) for x, a, d in ind]
    return Hc, C, np.stack(prot, 1)


def single_state_problem(p=0.6, delay=0.3):
    """Individual-action target: make vL(held-right state) equal vL(normal state). One column."""
    x = obs("ind", p, p)
    xh = hold(x, "R", delay)
    return hidden(xh)[:, None], act(W0, x)[:, None], act(W0, xh)


def dependency_table(W, ps=(0.45, 0.6, 0.75), delays=(0.05, 0.2, 0.35), g=1.0):
    """Held-out probe states (values not used for calibration). Mean signed contrasts per family."""
    out = {}
    for ctx in ("ind", "hand", "local"):
        rows = []
        for p in ps:
            x = obs(ctx, p, p if ctx != "local" else PARK, g)
            for d in delays:
                for arm in (("L", "R") if ctx != "local" else ("R",)):
                    c = pair_contrast(W, x, arm, d)
                    rows.append((arm, d, c, act(W, x)))
        out[ctx] = rows
    return out


def summarize(W):
    """Compact numbers: cross-arm response per unit delay, event gating, local actions."""
    t = dependency_table(W)
    cross = lambda ctx, arm: np.mean([c[1 if a == "L" else 0] / d for a, d, c, _ in t[ctx] if a == arm])
    gate = np.mean([c[2] for a, d, c, _ in t["hand"] if a == "R"])
    local = np.array([act(W, obs("local", p, PARK)) for p in (0.45, 0.6, 0.75)])
    normal = np.array([act(W, obs("ind", p, p)) for p in (0.45, 0.6, 0.75)])
    lres = np.max([np.abs(c).max() for a, d, c, _ in t["local"]])
    return {"ind_vR_per_Lhold": cross("ind", "L"), "ind_vL_per_Rhold": cross("ind", "R"),
            "hand_vR_per_Lhold": cross("hand", "L"), "hand_vL_per_Rhold": cross("hand", "R"),
            "local_max_response_to_Rhold": lres,
            "release_change_if_receiver_held": gate, "local_actions": local, "ind_normal_actions": normal}
