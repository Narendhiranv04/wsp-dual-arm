"""GPU compatibility smoke tests (P0b-S). Usage: python smoke_gpu.py {torch|jax|sapien} [out_dir]

Each test prints versions, PASS/FAIL lines and a final JSON summary. No project imports, so it can run
inside any isolated environment. Results are diagnostics, not research evidence.
"""
import json
import sys
import time

import numpy as np

R = {}


def check(name, ok, detail=""):
    R[name] = bool(ok)
    print(f"{'PASS' if ok else 'FAIL'} {name} {detail}", flush=True)


def rel_err(a, b):
    return float(np.linalg.norm(a - b) / max(np.linalg.norm(b), 1e-300))


def smoke_torch():
    import torch
    print("torch", torch.__version__, "cuda", torch.version.cuda, "cudnn", torch.backends.cudnn.version())
    print("arch_list", torch.cuda.get_arch_list(), "available", torch.cuda.is_available())
    cap = torch.cuda.get_device_capability(0)
    print("device", torch.cuda.get_device_name(0), "capability", cap)
    check("arch_in_build", f"sm_{cap[0]}{cap[1]}" in torch.cuda.get_arch_list())
    g = np.random.default_rng(0)
    A, B = g.standard_normal((512, 512)), g.standard_normal((512, 512))
    ref = A @ B
    for dt, tol in ((torch.float32, 1e-3), (torch.float16, 1e-2), (torch.bfloat16, 5e-2)):
        try:
            out = (torch.tensor(A, dtype=dt, device="cuda") @ torch.tensor(B, dtype=dt, device="cuda"))
            torch.cuda.synchronize()
            e = rel_err(out.double().cpu().numpy(), ref)
            check(f"matmul_{str(dt)[6:]}", e < tol and out.is_cuda, f"rel_err={e:.2e}")
        except Exception as ex:  # report the exact error, keep going
            check(f"matmul_{str(dt)[6:]}", False, repr(ex)[:300])
    try:
        M = torch.tensor(g.standard_normal((256, 128)), dtype=torch.float32, device="cuda")
        U, S, Vh = torch.linalg.svd(M, full_matrices=False)
        e = rel_err((U @ torch.diag(S) @ Vh).cpu().numpy(), M.cpu().numpy())
        s_ref = np.linalg.svd(M.cpu().numpy().astype(np.float64), compute_uv=False)
        check("svd_fp32", e < 1e-5 and rel_err(S.cpu().numpy(), s_ref) < 1e-5, f"recon={e:.2e}")
    except Exception as ex:
        check("svd_fp32", False, repr(ex)[:300])
    try:
        torch.manual_seed(0)
        layer = torch.nn.TransformerEncoderLayer(256, 8, 1024, batch_first=True)
        net = torch.nn.TransformerEncoder(layer, 4).cuda().eval()
        x = torch.randn(8, 64, 256, device="cuda")
        with torch.no_grad():
            y32 = net(x)
            with torch.autocast("cuda", dtype=torch.bfloat16):
                y16 = net(x)
        torch.cuda.synchronize()
        e = rel_err(y16.float().cpu().numpy(), y32.cpu().numpy())
        check("transformer_fwd", torch.isfinite(y32).all().item() and y32.is_cuda and e < 5e-2,
              f"bf16_vs_fp32={e:.2e}")
    except Exception as ex:
        check("transformer_fwd", False, repr(ex)[:300])
    R["peak_alloc_MiB"] = round(torch.cuda.max_memory_allocated() / 2**20, 1)


def smoke_jax():
    import jax
    import jax.numpy as jnp
    print("jax", jax.__version__, "backend", jax.default_backend(), "devices", jax.devices())
    check("gpu_backend", jax.default_backend() == "gpu" and jax.devices()[0].platform == "gpu")
    g = np.random.default_rng(0)
    A, B = g.standard_normal((512, 512)), g.standard_normal((512, 512))
    f = jax.jit(lambda a, b: jnp.tanh(a @ b) + 1.0)
    for dt, tol in ((jnp.float32, 1e-3), (jnp.bfloat16, 5e-2)):
        try:
            out = f(jnp.asarray(A, dt), jnp.asarray(B, dt)).block_until_ready()
            dev = list(out.devices())[0]
            e = rel_err(np.asarray(out, np.float64), np.tanh(A @ B) + 1.0)
            check(f"jit_{jnp.dtype(dt).name}", e < tol and dev.platform == "gpu", f"rel_err={e:.2e} on {dev}")
        except Exception as ex:
            check(f"jit_{jnp.dtype(dt).name}", False, repr(ex)[:300])
    try:
        st = jax.devices()[0].memory_stats() or {}
        R["peak_bytes_MiB"] = round(st.get("peak_bytes_in_use", 0) / 2**20, 1)
    except Exception:
        pass


def smoke_sapien(out_dir):
    import sapien
    print("sapien", sapien.__version__)
    scene = sapien.Scene()
    scene.set_timestep(1 / 250)
    scene.add_ground(0)
    b = scene.create_actor_builder()
    b.add_box_collision(half_size=[0.05, 0.05, 0.05])
    b.add_box_visual(half_size=[0.05, 0.05, 0.05], material=[1.0, 0.0, 0.0])
    box = b.build(name="box")
    box.set_pose(sapien.Pose([0, 0, 0.5]))
    scene.set_ambient_light([0.5, 0.5, 0.5])
    scene.add_directional_light([0, 0.5, -1], [0.5, 0.5, 0.5])
    cam = scene.add_camera("cam", 320, 240, 1.0, 0.01, 10.0)
    cam.set_entity_pose(sapien.Pose([-0.6, 0, 0.3], [0.9659258, 0, 0.258819, 0]))   # look down at origin
    t0 = time.time()
    for _ in range(500):
        scene.step()
    z = float(box.get_pose().p[2])
    check("physics_settles", abs(z - 0.05) < 5e-3, f"z={z:.4f} after 2 s, {time.time() - t0:.2f}s wall")
    contacts = scene.get_contacts()
    check("contacts", len(contacts) > 0, f"n={len(contacts)}")
    scene.update_render()
    cam.take_picture()
    rgba = np.asarray(cam.get_picture("Color"))
    rgb = (np.clip(rgba[..., :3], 0, 1) * 255).astype(np.uint8)
    red = (rgb[..., 0] > 120) & (rgb[..., 1] < 80) & (rgb[..., 2] < 80)
    check("render_valid", rgb.shape == (240, 320, 3) and rgb.std() > 5 and red.sum() > 50,
          f"shape={rgb.shape} std={rgb.std():.1f} red_px={int(red.sum())}")
    if out_dir:
        with open(f"{out_dir}/sapien_smoke.ppm", "wb") as fh:
            fh.write(b"P6 320 240 255\n" + rgb.tobytes())


if __name__ == "__main__":
    which = sys.argv[1]
    try:
        {"torch": smoke_torch, "jax": smoke_jax}.get(which, lambda: smoke_sapien(sys.argv[2] if len(sys.argv) > 2 else ""))()
    except Exception as ex:
        check(f"{which}_import_or_setup", False, repr(ex)[:400])
    print("SUMMARY", json.dumps(R))
