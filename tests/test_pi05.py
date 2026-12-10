"""pi0.5 adapter bookkeeping (CPU, no weights): pair storage ids and pair-major localization columns."""
import numpy as np

from wsp import pi05 as PI


def test_pairs_roundtrip_offsets(tmp_path):
    files = []
    for s in range(2):
        smp = [{"img": np.full((3, 3, 4, 4), 10 * s + i, np.uint8), "tok": np.arange(5) + i, "mask": np.ones(5, bool)}
               for i in range(3)]
        meta = [{"seed": s, "t": 50, "lagging_arm": "left", "lag": 30, "stage": 1, "resp": 0.1, "other_rows": [8, 9],
                 "base_id": 0, "cf_id": k} for k in (1, 2)]
        f = str(tmp_path / f"p{s}.npz")
        PI.save_pairs(f, meta, smp, ("seed", "t", "lagging_arm", "lag", "stage", "resp", "other_rows"))
        files.append(f)
    meta, A = PI.load_pairs(files)
    assert list(A["base_tok"]) == [0, 0, 3, 3] and list(A["cf_tok"]) == [1, 2, 4, 5]
    assert len(A["pos"]) == 6 and A["pos"].img[4, 0, 0, 0, 0] == 11


def test_site_columns_pair_major():
    steps, B, T, d = 3, 4, 10, 2                       # two batches of 2 pairs, hook order batch-major then step
    full = np.random.default_rng(0).normal(size=(B, steps, T, d))
    keep = [full[j:j + 2, s] for j in (0, 2) for s in range(steps)]
    X = PI.site_columns(keep, steps)
    per = steps * len(range(T)[PI.SITE_TOKENS])
    assert X.shape == (d, B * per)
    assert np.allclose(X[:, per:2 * per], full[1][:, PI.SITE_TOKENS].reshape(-1, d).T)
