"""GPU compatibility smoke tests (P0b-S/P0b-T). Usage: python smoke_gpu.py {torch|jax|sapien|nvcc|ext} [out_dir]

Each test prints versions, PASS/FAIL lines and a final JSON summary. No project imports, so it can run
inside any isolated environment. Results are diagnostics, not research evidence.
"""
import json
import os
import subprocess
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


CU = r"""#include <cstdio>
__global__ void saxpy(int n, float a, const float* x, float* y) {
  int i = blockIdx.x * blockDim.x + threadIdx.x; if (i < n) y[i] = a * x[i] + y[i]; }
int main() { const int n = 1 << 20; float *x, *y; cudaMallocManaged(&x, n * 4); cudaMallocManaged(&y, n * 4);
  for (int i = 0; i < n; i++) { x[i] = 1.0f; y[i] = (float)i; }
  saxpy<<<(n + 255) / 256, 256>>>(n, 2.0f, x, y); cudaError_t e = cudaDeviceSynchronize();
  double err = 0; for (int i = 0; i < n; i++) { double d = y[i] - (2.0 + i); err += d < 0 ? -d : d; }
  int dev; cudaDeviceProp p; cudaGetDevice(&dev); cudaGetDeviceProperties(&p, dev);
  printf("status=%s sm=%d%d abs_err=%g\n", cudaGetErrorString(e), p.major, p.minor, err); return e != cudaSuccess; }
"""


def smoke_nvcc(out_dir):
    """Compile a CUDA kernel for sm_120 only (no PTX fallback), run it, inspect the embedded SASS arch."""
    src, exe = os.path.join(out_dir, "saxpy.cu"), os.path.join(out_dir, "saxpy")
    with open(src, "w") as fh:
        fh.write(CU)
    print(subprocess.run(["nvcc", "--version"], capture_output=True, text=True).stdout.strip().splitlines()[-1])
    c = subprocess.run(["nvcc", "-gencode", "arch=compute_120,code=sm_120", "-o", exe, src],
                       capture_output=True, text=True)
    check("nvcc_compile_sm120", c.returncode == 0, c.stderr.strip()[:300])
    if c.returncode == 0:
        arch = subprocess.run(["cuobjdump", "--list-elf", exe], capture_output=True, text=True).stdout
        check("binary_is_sm120_only", "sm_120" in arch and "compute_" not in arch, arch.strip()[:200])
        r = subprocess.run([exe], capture_output=True, text=True)
        check("kernel_runs_correctly", r.returncode == 0 and "abs_err=0" in r.stdout, r.stdout.strip())


def smoke_ext():
    """Compiled CUDA extensions used by RoboTwin: pytorch3d KNN vs FP64 reference; cuRobo FK + batched IK."""
    import torch
    from pytorch3d.ops import knn_points
    g = torch.Generator(device="cuda").manual_seed(0)
    p1, p2 = torch.rand(2, 2048, 3, device="cuda", generator=g), torch.rand(2, 4096, 3, device="cuda", generator=g)
    _, idx, _ = knn_points(p1, p2, K=4)
    D64 = torch.cdist(p1.double(), p2.double()).pow(2)
    err = (D64.gather(-1, idx) - D64.topk(4, largest=False).values).abs().max().item()
    check("pytorch3d_knn_cuda", err == 0.0 and idx.is_cuda, f"max fp64 kth-dist gap={err:.1e}")
    from curobo.types.base import TensorDeviceType
    from curobo.types.math import Pose
    from curobo.types.robot import RobotConfig
    from curobo.util_file import get_robot_configs_path, join_path, load_yaml
    from curobo.wrap.reacher.ik_solver import IKSolver, IKSolverConfig
    import warp as wp                                          # cuRobo's mesh world uses wp.torch.*
    wp.init()
    dev = wp.torch.device_from_torch(torch.device("cuda:0"))   # as cuRobo passes it
    check("warp_torch_interop", str(dev).startswith("cuda"), f"warp {wp.config.version} -> {dev}")
    ta = TensorDeviceType()
    rc = RobotConfig.from_dict(load_yaml(join_path(get_robot_configs_path(), "franka.yml"))["robot_cfg"], ta)
    ik = IKSolver(IKSolverConfig.load_from_robot_config(rc, None, rotation_threshold=0.05, position_threshold=0.005,
                  num_seeds=20, self_collision_check=False, self_collision_opt=False, tensor_args=ta, use_cuda_graph=False))
    q = ik.sample_configs(64)
    st = ik.fk(q)
    gp, gq = st.ee_position.clone(), st.ee_quaternion.clone()      # fk reuses its output buffers
    res = ik.solve_batch(Pose(gp, gq))
    ok = res.success.view(-1)
    pe = (ik.fk(res.solution[:, 0].clone()).ee_position.clone() - gp).norm(dim=-1)
    check("curobo_ik_cuda", int(ok.sum()) == 64 and pe[ok].max().item() < 0.005,
          f"success={int(ok.sum())}/64 max_pos_err={pe[ok].max().item():.1e} m")
    R["peak_alloc_MiB"] = round(torch.cuda.max_memory_allocated() / 2**20, 1)


if __name__ == "__main__":
    which = sys.argv[1]
    out = sys.argv[2] if len(sys.argv) > 2 else ""
    try:
        {"torch": smoke_torch, "jax": smoke_jax, "ext": smoke_ext, "nvcc": lambda: smoke_nvcc(out or ".")}.get(
            which, lambda: smoke_sapien(out))()
    except Exception as ex:
        check(f"{which}_import_or_setup", False, repr(ex)[:400])
    print("SUMMARY", json.dumps(R))
