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


def test_export_invariance_streams_and_detects(tmp_path):
    import torch
    from safetensors.torch import save_file
    from wsp import robotwin_pi05 as RP
    a = {"w": torch.zeros(3, 2), "b": torch.ones(2)}
    d = np.full((3, 2), 0.25)
    save_file(a, str(tmp_path / "a.safetensors"))
    save_file({"w": a["w"] + torch.from_numpy(d).float(), "b": a["b"]}, str(tmp_path / "ok.safetensors"))
    r = RP.invariance(str(tmp_path / "a.safetensors"), str(tmp_path / "ok.safetensors"), {"w": d})
    assert r["changed"] == ["w"] and r["same_keys"] and r["max_delta_error"] < 1e-6 and len(r["sha256"]) == 64
    save_file({"w": a["w"] + torch.from_numpy(d).float(), "b": a["b"] + 1}, str(tmp_path / "bad.safetensors"))
    r = RP.invariance(str(tmp_path / "a.safetensors"), str(tmp_path / "bad.safetensors"), {"w": d})
    assert r["changed"] == ["b", "w"]                     # a tensor outside the edit changed: invariance fails


def test_replay_profile_counters_observe_only():
    """Replay with a tiny fake pi0.5 (needs lerobot + transformers, as on the server): outputs are bit-identical with
    profiling on and off, and the prefix-cache counters are exact (hits, computed, full-cache evictions)."""
    import pytest
    torch = pytest.importorskip("torch")
    pytest.importorskip("lerobot")
    from types import SimpleNamespace as NS
    from wsp import perf as PF, pi05 as PI

    class Expert:
        def __init__(self):
            self.paligemma = NS(model=NS(language_model=NS(config=NS(_attn_implementation="sdpa"))))
            self.w = torch.linspace(-1, 1, 8).reshape(2, 4)

        def forward(self, attention_mask, position_ids, past_key_values, inputs_embeds, use_cache):
            e = inputs_embeds[0]                                   # [B, S, 4]
            k = (e @ self.w.T).unsqueeze(1)                        # [B, 1 head, S, 2]
            return None, NS(layers=[NS(keys=k, values=k * 0.5), NS(keys=-k, values=k + 1)])

    class Model:
        def __init__(self):
            self.paligemma_with_expert = Expert()

        def embed_prefix(self, images, img_masks, tok, mask):
            e = torch.cat([images[0].flatten(1)[:, :8].reshape(-1, 2, 4), tok.float().reshape(-1, 1, 1).expand(-1, 1, 4)], 1)
            return e, torch.ones(e.shape[:2], dtype=torch.bool), torch.zeros(e.shape[:2], dtype=torch.bool)

        def _prepare_attention_masks_4d(self, m):
            return m

        def denoise_step(self, prefix_pad_masks, past_key_values, x_t, timestep):
            k = past_key_values.layers[0].keys.mean(dim=(1, 2, 3))
            return x_t * 0.1 + k[:, None, None] + timestep[:, None, None]

    m = Model()
    pol = NS(model=m, config=NS(num_inference_steps=3, chunk_size=5, max_action_dim=3, image_features=["cam"],
                                output_features={"action": NS(shape=(2,))}),
             parameters=lambda: iter([m.paligemma_with_expert.w]),
             _preprocess_images=lambda x: ([x["cam"]], [None]))
    tk, mk = PI._keys()
    rng = np.random.default_rng(0)
    run = lambda: PI.replay(pol, [0, 1, 1, 2], PI.Store(rng.integers(0, 255, (3, 1, 3, 4, 4), dtype=np.uint8),
                                                         np.arange(3)[:, None], np.ones((3, 1), bool), 5, max_cached=2))
    PF.ON, PF.STATS.clear()
    off = run()
    PF.ON = True
    rng = np.random.default_rng(0)
    on = run()
    PF.ON = False
    assert np.array_equal(off, on) and on.shape == (4, 5, 2)
    # 3 unique ids > max_cached 2: computed without hits; replay_samples counts all 4 rows
    assert PF.STATS["prefix_requested"] == 3 and PF.STATS["prefix_computed"] == 3 and PF.STATS["replay_samples"] == 4
    assert PF.STATS["prefix_full_evictions"] == 0 and PF.STATS["prefix_overflow_calls"] == 1   # empty cache: overflow
    assert PF.STATS["kv_h2d_bytes"] > 0 and PF.STATS["denoise_s"] >= 0
