# 04 — Blackwell server, local Qwen and reproducible inference

## First do a read-only preflight
Use the SSH target from the private kickoff prompt / local environment, never add it to the public repository. On the authorized server inspect identity, OS, GPU driver and memory, current GPU processes, CPU/RAM, storage and quotas. Typical read-only commands: `hostname`, `id`, `uname -a`, `nvidia-smi`, `nvidia-smi --query-gpu=name,memory.total,memory.free,driver_version --format=csv`, `df -hT`, `lsblk -o NAME,SIZE,FSTYPE,MOUNTPOINTS`, `findmnt`, `free -h`, `nproc`, `quota -s` (if available), `command -v python`, `command -v nvcc`, `command -v llama-server`. Do not list other users' private data. Locate the large partition (~4 TB reported by owner, exact mount/free space unknown), verify it is actually mounted, writable by this user and allowed for project use. Do not guess `/data`, change permissions, remount or install drivers. If unreachable, stop with concrete error, don't work around access controls. No credential prompts saved to files.

After P0a approval choose a project-exclusive directory on the approved mount, e.g. `$WSP_WORK_ROOT` (absolute value configured locally). Keep these outside the tracked repo: `upstream/`, `envs/`, `cache/`, `models/`, `datasets/`, `runs/`, `patches/`. They are external research data, not additional root dirs in Git. Create only required folders on demand. Route HF_HOME, HF_HUB_CACHE, TORCH_HOME, XDG_CACHE_HOME, pip/uv cache, temp, and model-serving caches to this project space; audit disk changes. Use a user-owned venv or conda env per incompatible policy/simulator stack outside repo. Keep shared lab workloads intact. No sudo, Docker daemon access, global config edits, or killing others' jobs. Preserve a space reserve and check archive extraction peak size before downloads. Pin exact package/repo revisions, record GPU capability and smoke test Blackwell-compatible Torch/CUDA before installing full stack. `torch.cuda.is_available()` alone is insufficient; run a tiny actual GPU op and native simulator rendering/inference.

## Open-weight reasoning model: required Qwen3.8-27B
Use the official base/instruct lineage `Qwen/Qwen3.8-27B` and a traceable GGUF quantization. Candidate [bartowski/Qwen3.8-27B-GGUF](https://huggingface.co/bartowski/Qwen3.8-27B-GGUF) lists Q5_K_M (~20.92 GB reported) and Q6_K (verify exact current file size/hash). [Official model](https://huggingface.co/Qwen/Qwen3.8-27B), [GGML distribution](https://huggingface.co/ggml-org/Qwen3.8-27B-GGUF). Verify license and upstream base, file name, revision and checksum; use only trusted model files, no unofficial code execution. Do not substitute Qwen3.5, a fine-tuned uncensored variant or a cloud API. Start with Q5_K_M; Q6_K is an optional quality/memory ablation after measuring. Do not download both up front. Model weights are not total VRAM; KV cache, context, CUDA allocations and policy runtime must fit. If vision input is needed, validate the model-specific multimodal projector and backend separately; text-only structured diagnostics are sufficient for first gate.

### Serving choice
Prefer a pinned CUDA-enabled `llama.cpp` build and `llama-server` for direct control of the GGUF, context, GPU layers and chat template. See [server documentation](https://github.com/ggml-org/llama.cpp/tree/master/tools/server). Confirm support for Qwen3.8 model architecture and correct template/tool schema in the actual release/build. Avoid downloading binary or building against incompatible driver; use user-owned install and approved dependency sources. Start on loopback, not public interfaces. Example template (flags verified against pinned binary before running):

```bash
llama-server -m "$QWEN_GGUF" --host 127.0.0.1 --port 8080 -ngl 99 -c 4096
```

Measure actual VRAM, speed, prompt formatting, JSON/schema adherence, and reproducibility. Use modest context first (4–8k) and increase only if supported by resource budget. OpenAI-compatible endpoint is normally `http://127.0.0.1:8080/v1`; if agent runs on laptop, use authenticated SSH local port forwarding to remote loopback, no external port exposure. If a port is taken, choose a project-specific port; never stop other services. Ollama is an acceptable alternative if its exact model import/quantization and template support are verified; no need for both. Use Python HTTP/OpenAI SDK with explicit local base URL; no paid APIs, LiteLLM, LangChain or external telemetry needed. Avoid implicit provider fallback. A local service has no per-request fee, but consumes GPU/time/storage.

### One GPU, two distinct models
Qwen is a reasoning agent, ACT and π0.5 are target robot policies. They need not coexist in GPU memory. If this is a 48 GB Blackwell as previously expected, still verify hardware. Schedule serial stages: policy rollout/activation capture → unload/release own policy process → Qwen reads small sanitized summaries and proposes experiment → unload own Qwen process → policy edit and validation. Avoid concurrency until actual memory profiling establishes headroom, including renderer. Record exact GPU peak for each stage. Raw tensors and large videos stay local; Qwen receives bounded diagnostic data only. Never modify Qwen's own weights as part of this project. No reasoning agent at robot inference time after edit.

## Agent interface and guardrails
A bounded local tool loop, not an unrestricted shell autonomous agent. Start with schema-constrained JSON proposals; implement validated function dispatch only if needed. Candidate actions: inspect named modules/shapes, compare contrasts, rank/probe features, request permitted activation patch, propose one of approved edit operators with budget, request development evaluation, read summary. Python validates shapes, ranges, checkpoint hash, allowed layer, data split, budget, safety and path scope. No arbitrary eval/exec, no agent reading final test data, no direct network calls, no shell credentials, no agent writing files outside project. Do not trust LLM statements without data. Invalid JSON gets at most one repair attempt; reject unsupported edits. Human approval before expensive actions. Log prompt/model revision, quant, context, decoding parameters, token counts, calls, rejected proposals, deterministic compiler decisions and outcomes. Cap initial agent experiment to 5 proposals per failure, matched forward/rollout budget, no unlimited iterative search. Baseline operator must run with agent disabled. Use local JSON or small structured tables rather than streaming enormous activations.

## Policy integration
Read RoboTwin's ACT guide and official π0.5 co-training archive. Choose one verified upstream revision and native evaluation path per policy. If checkpoint and deployment expect different versions/layouts, check upstream documentation and exact config; don't silently swap robot embodiment or normalize incorrectly. The release currently lists `cotrain_ckpt/Pi_05/RoboTwin-lerobot_v30-aloha_agilex-joint-0.tar.gz` in dataset history; recheck archive contents, integrity, size, extraction paths and required compatible inference stack before download. If backend exposes only inference, implement minimal writable hook using compatible native library or conversion with parity test. For ACT, use only existing public checkpoints; if none is compatible, the combination is reported inadmissible (no training).

External dependencies are pinned, stored outside repository, not modified unless minimal project patch tracked and counted toward LOC. Use stable references in config. Raw logs, checkpoints, credentials, model caches and private SSH details go outside Git, and `.gitignore` covers accidental spill. Public GitHub status does not mean research data should be published. No pushing unless explicitly authorized.

## Measured Blackwell compatibility (P0b-S, 2026-12-09)
Single 48 GB Blackwell GPU, compute capability 12.0 (sm_120), driver supporting CUDA 13.2. Isolated uv environments in the project work root; all caches/temp redirected there; no sudo or system changes. Smoke test: `scripts/smoke_gpu.py {torch|jax|sapien}`. Peak VRAM sampled with `nvidia-smi` (includes CUDA context). Raw logs stay outside Git.

| Component | Version tested | Status | Evidence / caveat |
|---|---|---|---|
| PyTorch, RoboTwin pin | 2.4.1+cu121 (Py 3.10) | **FAIL (observed)** | Built for sm_50–sm_90 only. Every kernel raises `CUDA error: no kernel image is available for execution on the device`, yet `torch.cuda.is_available()` returns True. |
| PyTorch, RoboTwin candidate | 2.7.1+cu128 (Py 3.10) | **PASS** | sm_120 in build; matmul FP32/FP16/BF16 rel. err 1.8e-7/3.6e-4/2.9e-3; 4-layer transformer forward (BF16 vs FP32 2.2e-3); peak 538 MiB. Deviation from the 2.4.1 pin. |
| PyTorch, openpi pin | 2.10.0+cu128 (Py 3.11) | **PASS** | Same results; peak 538 MiB. |
| torch SVD on GPU | both versions above | **PASS with caveat** | Default CUDA driver `gesvdj` gives reconstruction error 2.1e-5 (FP32); `gesvd` 2.0e-6, `gesvda` 4.4e-8, FP64 3.2e-14. Edit solves must use FP64 (or an explicit driver), never the default FP32 SVD. |
| JAX, openpi pin | 0.5.3 (`jax[cuda12]`, Py 3.11) | **PASS** | GPU backend, JIT FP32 and BF16 executed on `cuda:0`; peak 512 MiB. Default FP32 matmul precision is reduced (rel. err 2.9e-4; `highest` gives 4.1e-7): pin `jax_default_matmul_precision` for parity tests. |
| SAPIEN | 3.0.0b1 (Py 3.10, with torch 2.7.1) | **PASS** | Headless Vulkan render (valid 320×240 image of a lit box), physics settles box on ground (z = 0.0500), contacts reported; peak 182 MiB. Needed `setuptools<80` (`pkg_resources`), which a uv venv lacks. |
| llama.cpp prerequisites | v1.1.1 source | **UNVERIFIED (planned)** | Needs CMake ≥3.18 (≥3.24 for native arch), CUDA toolkit ≥12.8 (adds `120a-real`), gcc 13.3 present. No nvcc/CMake on server. Plan: user-space CUDA 12.8 from conda-forge (micromamba) + CMake from PyPI. |
| RoboTwin CUDA extensions | pytorch3d (stable), cuRobo v0.7.8 | **UNVERIFIED** | The installer builds them from source: they also need a CUDA 12.8 toolkit matching torch cu128. |

Disk measured: three test environments 4.8 + 6.6 + 7.7 GB, Python builds 0.18 GB; work root ~20 GB total. The pinned 2.4.1 environment is diagnostic only and can be deleted. Measured download speeds vary by source (≈0.2 MB/s from GitHub release assets; ≈1–4.5 MB/s from PyPI, PyTorch and Hugging Face), so large downloads need hours and must be planned. The openpi test environment is a minimal resolution, not the locked one (numpy 2.4.6 vs lock 1.26.4; nvcc 12.9.86 vs 12.9.41); the real π0.5 stack must use `uv sync --frozen`.

## Measured toolkit and simulator stack (P0b-T/P1a, 2026-12-09)
User-space CUDA 12.8 toolkit from conda-forge via micromamba 2.10.0 (`cuda-nvcc 12.8.93`, dev libraries, `cuda-cuobjdump`, CMake 4.5.1, ninja); host compiler is the system gcc 13.3. The 2.4.1 diagnostic environment was deleted after preserving its record. Smoke tests: `scripts/smoke_gpu.py {nvcc|ext}`.

| Component | Version | Status | Evidence / caveat |
|---|---|---|---|
| nvcc → sm_120 | 12.8.93 | **PASS** | saxpy compiled with `-gencode arch=compute_120,code=sm_120`; cuobjdump shows only sm_120 SASS; executes with abs. error 0. |
| pytorch3d | source @ 75ebeea | **PASS** | Built against torch 2.7.1+cu128; KNN matches an FP64 reference exactly. Build needs `CPATH`/`LIBRARY_PATH` → `targets/x86_64-linux/{include,lib}` (conda-forge layout). |
| cuRobo | v0.7.8 (d64c4b0) | **PASS** | Built from source; IK on the bundled Franka: 64/64 solved, max position error 1.4e-5 m. |
| NVIDIA Warp | 1.11.1 | **PASS (pinned)** | Warp ≥1.13 removed `warp.torch`, which cuRobo v0.7.8 imports: an unpinned install (1.19) broke every expert planner call. |
| RoboTwin 2.0 | 1170211 (XPolicyLab e17e8b0) | **PASS** | Expert collection on ALOHA-AgileX and dual Franka for three tasks; peak VRAM 5.0–7.7 GB per process. |
| SAPIEN denoiser | OIDN 2.0.1 (bundled) | **FAIL (observed)** | `OIDN Error: unsupported device type: CUDA` on Blackwell; frames equal undenoised ray tracing (32 spp, grainy). OptiX denoiser works (high-frequency noise 0.0054 → 0.0002). Decision needed before policy data is generated. |

Recorded deviations from upstream RoboTwin: torch 2.4.1 → 2.7.1+cu128 (torchvision 0.22.1); `setuptools<80`; `warp-lang==1.11.1`; excluded `azure`, `azure-ai-inference`, `openai`, `wandb` (only used by an optional description agent) and the pip package `ffmpeg` (binary from conda-forge instead); upstream install-time sed patches applied as-is (including mplib's removed `or collide` check); background textures (≈11 GB, only for `random_background`) not downloaded. Embodiment and object assets are pinned to a Hugging Face dataset revision with verified hashes.

Disk measured (work root ≈40 GB): RoboTwin env 9.1 GB, openpi env 7.8 GB, CUDA toolkit 4.1 GB, ffmpeg 0.6 GB, upstream sources and unpacked assets 7.0 GB, asset archives 3.7 GB, caches 7.4 GB (uv's cache still holds the deleted env's wheels), 18 expert demos 0.46 GB.

### Pretrained-only stack additions (2026-12-09)
- `envs/duobench` (Py 3.12): torch 2.10.0+cu128, LeRobot at commit `c8ce413d` (the checkpoints' training commit, shallow-fetched), DuoBench `e57e72c`, rcs-core 0.7.4, MuJoCo 3.10. Deviation: rcs-core pins `gymnasium<0.30` while LeRobot declares `>=1.1.1`; we override to 0.29.1. LeRobot's policy, processor and factory code never import gymnasium directly (it is pulled in only by the env registry), so policy numerics are unaffected. DuoBench/RCS assets are read from the source checkout and the work root, never the home directory.
- llama.cpp v1.1.1 (tag `731c011`, commit `1579b02`) built with the user-space CUDA 12.8 toolkit for `120a-real` (needed `cuda-nvml-dev` and an rpath to the toolkit libraries). Model: `bartowski/Qwen3.8-27B-GGUF` Q5_K_M at revision `87410e7` (20.9 GB, base `Qwen/Qwen3.8-27B`, Apache-2.0, GGUF architecture `qwen35`); no official Qwen GGUF exists and `ggml-org` publishes only Q8_0.
- GPT-OSS via the Groq API: **dropped (owner decision, 2026-12-10)** because the free tier's daily token cap (~200k/day) throttled sessions to a few calls per hour; the partial session `aloha_groq_g12_v1` (3 candidates) is kept as a record. GPT-OSS comparisons use a local GPT-OSS-120B GGUF (backend `gptoss`, see below). Historical notes: `openai/gpt-oss-120b` (fallback `openai/gpt-oss-20b`) on the Groq free tier, OpenAI-compatible, tool calling verified. Measured limits: 1,000 requests/day and 8,000 tokens/minute. Hosted by a third party: only compact summaries and tensor metadata are sent, never checkpoints, credentials or server details. The key lives outside Git. Groq rejects Python's default user agent, and returns malformed final tool calls as `tool_use_failed`, which the client logs and handles.

### π0.5 on Franka (P1a investigation)
The released RoboTwin π0.5 checkpoint (`RoboTwin-lerobot_v30-aloha_agilex-joint-0`, Orbax/JAX, step 29999, 12.4 GB) is ALOHA-AgileX only; no Franka or dual-Franka π0.5 RoboTwin checkpoint was found. openpi pads actions to 32 dims, so 16-D dual-Franka fits the model, but adapting it would need fine-tuning, which is now prohibited. Franka coverage therefore comes from other public checkpoints (see `02_BENCHMARK.md`, checkpoint inventory).

Local reasoning models (measured 2026-12-10, same llama.cpp build, `-c 32768 -np 1 --seed 0 -fa on --jinja`, loopback):

| Model | Placement | GPU memory | Host memory | Prompt tok/s (8.4k) | Gen tok/s | Tool-call test (10 cases) |
|---|---|---|---|---|---|---|
| Qwen3.8-27B Q5_K_M (`bartowski` @87410e7, primary) | all layers on GPU | 21.7 GB | not measured | not measured | not measured | 10/10 |
| GPT-OSS-120B MXFP4_MOE (`bartowski` @8d64014, 63.4 GB, sha256 verified) | all 36 layers' MoE experts in host RAM (`--n-cpu-moe 36`), 8 threads | 3.9 GB peak | 63 GB resident (1.3 GB anonymous; the rest the memory-mapped experts) | 193 | 9.0 | 10/10 (calls, JSON, schema, arguments; final answers 4/4) |
| same, 6 layers' experts on GPU (`--n-cpu-moe 30`) | | 13.6 GB | 52 GB | 188 | 7.4–10.4 | not run |

GPT-OSS-120B runs beside the 27B server and the simulators on the 48 GB GPU; moving experts to the GPU does not speed it up (the CPU expert path dominates), so the all-CPU-experts setting is used. Its generation is ~9 tok/s, but it emits far fewer tokens per call than the 27B (~0.5k vs ~4.5k completion tokens per call in the session audit). Reasoning effort is set per request (`chat_template_kwargs.reasoning_effort = medium`). Qwen3.8-27B Q8_0 (29.1 GB weights) and Nemotron-3.5-Lightning-30B-A3B NVFP4 (21.6 GB weights, vLLM 0.27.1 installed in a separate environment) cannot run beside the 27B and the simulators on this GPU; they were not served (Q8_0 only as a later CPU-only comparison if needed). The tool-call test is a 10-case, 4-tool script (enum, nested objects, lookup, multi-turn, no-tool and schema-trap cases); requests to the shared server were sent only when it was idle.

RoboTwin client stalls (2026-12-11). Long RoboTwin probes stalled repeatedly with the client blocked forever after connecting. Cause: the XPolicyLab websocket server pings every 20 s with a 20 s timeout; during long blocking client work (expert checks, physics) the pong is late, the server closes the connection, and when the client reconnects the server still holds the old (closing, not yet closed) connection and answers every request with the retryable error "Another connection is serving this evaluation", which the client retries silently. Fix (server overrides only; the policy and its inference are unchanged): `ws_ping_interval_s=60.0 ws_ping_timeout_s=3600.0`. The probe clients also record every seed they start and skip (and log) a seed on which a previous run hung, under a stall watchdog that restarts and resumes the run; seeds skipped for infrastructure reasons are re-queued, never dropped on outcome.

RoboTwin probe stalls are not seed-specific (2026-12-11): seeds 200036 and 200037 completed normally in the left-arm probe and stalled in the right-arm probe; every stall occurs during scene setup and the upstream expert eligibility check, before the policy is queried, so a stall cannot depend on the policy's outcome. `robotwin_hold --resume` now retries a stalled seed once and skips it (recorded with a note) only after a second stall; seeds skipped by the earlier rule (left: 200055, 200062, 200070–200072) remain skipped in the completed left-arm file.

Mid-episode RoboTwin stalls (2026-12-12, lift_pot dose run): 4 watchdog restarts in 2 h, now also mid-episode (seed 200024, step ~131, after policy queries), with ~9 GB GPU memory free. At a stall the client's main thread waits in `poll` and the server in `epoll`, with nothing logged on either side, although XPolicyLab's websocket client has a 120 s request timeout, so the wait may not be the policy request. ptrace is restricted on the server (py-spy cannot attach), so the clients now register `faulthandler` on SIGUSR1 and the watchdog sends SIGUSR1 (all-thread Python stacks into the log) before it restarts a stalled run.
Incident (same day): a manual SIGUSR1 meant to dump the stalled client's stacks reached a client started before the handler was deployed, whose default SIGUSR1 action terminated it (exit 138 at 16:30, during its second hang on seed 200024); the watchdog read this as a clean exit and stopped. The queued edit control was stopped before it started, and the dose run was resumed (`--resume`: completed scenes kept; 200024 recorded as hung twice). Signals are now sent only by the watchdog, to clients that register the handler.
Root cause of the RoboTwin stalls (stack dump at the next stall): the client was blocked in SAPIEN camera readback (`camera.get_picture("Color")` in `env.get_obs`); a standalone render of the same call once failed with `vk::Device::waitForFences: ErrorDeviceLost`. Upstream RoboTwin hardcodes ray tracing (32 spp, depth 8) with the OIDN denoiser, and OIDN fails on this GPU on every frame. Check (`lift_pot` seed 200003, all four cameras): renders are deterministic and bit-identical with OIDN and with the denoiser off (mean |diff| 0.0; identical local noise), so the denoiser has no effect here. The clients now set it to 'none' at import (`robotwin_hold._upstream`, used by `robotwin_pairs` too): observations are exactly unchanged, so all earlier RoboTwin data stay comparable; whether this removes the stalls is being measured on the running dose and control runs.
OIDN hypothesis falsified (2026-12-12, 17:22). After the denoiser was switched off, a restarted client produced no OIDN errors at all but hung again in the same call, `camera.get_picture("Color")` in `get_obs`. The stall therefore lies in SAPIEN's Vulkan render readback on the shared GPU, not in the denoiser. The denoiser stays off because it is a no-op here. Hangs strike at random points in long multi-episode seeds: seeds 200016, 200017, 200024, 200036 and 200037 each hung once or twice, and 200016 then completed. Restarting the whole seed after a hang discarded competent scenes (a 16-episode dose seed hung twice and was skipped). The recovery is now finer-grained:
- every finished episode of a seed is cached in `<out>.partial` (success, executed commands, release step), so a restart resumes inside the seed;
- a seed is skipped only after 4 starts;
- seeds earlier skipped after 2 hangs are retried;
- the watchdog acts after 6 min without log output instead of 15 min, with at least 30 attempts.

Skipping is infrastructural and independent of outcome, so it cannot select scenes by result. Episodes are independent samples (π0.5 flow noise is not seeded per episode by the server), so resuming within a seed does not change the estimator.
Device loss (2026-12-12, 18:41–18:42). Two consecutive RoboTwin clients aborted about 40 s after start with `vk::Device::waitIdle: ErrorDeviceLost` (exit 134). At the time the shared GPU ran at 100% utilisation and 85 °C: two agent sessions, two LLM servers and the RoboTwin server and client. The next client rendered normally. Hangs in camera readback and device losses are two faces of the same Vulkan instability on the shared GPU.

The watchdog had two defects, both fixed:
- it restarted only on stalls, so a crash ended the run as if finished;
- it read "finished" from any `client exit 0` line anywhere in the accumulated log.

It now restarts on a crash (last exit code of the current run ≠ 0), gives up after 6 consecutive crashes, and treats only the current run's last exit line as completion. The per-episode cache makes each restart lose at most one episode.
Cause of the 18:41–18:58 failures: GPU memory exhaustion (47.8 of 48.9 GB in use). The device losses began about 10 min after a second agent session started concurrently with RoboTwin: GPT-OSS-120B server 3.9 GB plus its ACT lab 4.3 GB. Alongside them ran the Qwen llama.cpp server (21.7 GB), the Qwen v4 lab (5.1 GB), the π0.5 policy server (7.9–8.6 GB) and the SAPIEN client (4.7 GB). The symptoms:
- six dose clients lost the Vulkan device within about 40 s of starting;
- the PyTorch π0.5 server's CUDA-graph capture failed at the second policy query (`cudaErrorStreamCaptureInvalidated`).

Budget rule from now on: a RoboTwin π0.5 job (~13 GB) runs only when no second LLM server shares the GPU. The RoboTwin queue now waits for the GPT-OSS session to end; Qwen and its lab may run alongside. The watchdog's exit-code parsing is fixed: a progress line on the same output line was read as the code.

**π0.5 CUDA-graph capture failures under shared-GPU load (2026-12-13).** With the Qwen server (21.7 GB), one ACT agent session (5.5 GB), the π0.5 policy server (8.0 GB) and the SAPIEN client (4.8 GB), the GPU uses 40.1 of 48.9 GB. Intermittently, the policy server's `torch.compile` (max-autotune) CUDA-graph capture fails at the second query of a fresh server (step 50) with `cudaErrorStreamCaptureInvalidated`.

The watchdog restarts the server, and the run resumes from the per-episode cache. A seed that fails 4 starts is recorded as non-eligible and skipped. This exclusion is an infrastructure failure, independent of the outcome. So far it has hit seed 202043 (lift_pot ×0.25) and seed 202020 (lift_pot ×0.5). Concurrent work otherwise ran for 47 min without a failure.

openpi offers `pytorch_compile_mode: max-autotune-no-cudagraphs`. It is not switched during a running condition, because restarts would mix executors within one condition. If adopted for the next probes, a seed-level action-parity check (with vs without CUDA graphs) is run first and the change is recorded here.

**RoboTwin π0.5 handover_mic hangs (2026-12-13).** From 13:15 the right-arm coordination probe hung after connecting to the policy server at most restarts (watchdog restarts every ~7 min); seeds that hang 4 starts are skipped as infrastructure exclusions. Pausing (SIGSTOP) the two concurrent ACT jobs for 10 min did not stop the restarts (one more at 14:10) while episodes kept completing, so GPU contention from the ACT lanes is not the cause. The probe progresses (19 → 21 seeds in 10 min); the jobs were resumed. The hang pattern matches the earlier, unexplained client readback hangs (OIDN hypothesis falsified), now on a 600-step task.

**Resource decisions (owner, 2026-12-14).**
- **Qwen3.8-27B server stopped.** It was idle once the agent sessions finished. It was stopped gracefully, freeing 21.7 GB (GPU 36.4 → 15.0 GB), to prioritise the π0.5 pick_dual_bottles stage 2.
  - **Restart.** A restart script on the server reproduces the exact launch command (same GGUF, port, context, flash attention, seed, single slot).
  - **Session state.** The server is stateless (no slot-save path). Agent session state lives in each session directory and resumes with `wsp.cli g1 --resume`.
  - **When.** Restart it whenever agentic investigation is needed.
- **GPT-OSS v3b sessions deferred**, not discarded, until the prioritised RoboTwin experiments finish. Neither the agentic contribution nor the localisation advantage is established yet.

**Second RoboTwin stream: stability trial (2026-12-14).** The rule of one RoboTwin client at a time was precautionary. The device losses of 2026-12-12 happened at 47.8 of 48.9 GB in use. With the Qwen server stopped:
- the pick_dual_bottles discovery captures run on a second server and client pair (port 6135), in parallel with the calibration captures;
- a monitor stops the second stream at the first Vulkan device loss or exit 134 in either log;
- the captures then fall back to running sequentially (they resume per seed).

The hang and restart rates of both streams are compared with the single-stream rate before any further parallel RoboTwin use.

**Host-RAM incident (2026-12-14 14:22).** Running the two arms' G4S composes in parallel exceeded host RAM, and the kernel OOM killer stopped the left compose at 8 of 22 unit edits. Each π0.5 compose holds about 48–60 GB of host RAM (calibration pairs plus model) on a 125 GB shared host. The parallel start had checked GPU headroom only.

**Rule:**
- One π0.5 compose at a time.
- A compose starts only with at least 70 GB of host RAM available.
- An export waits for at least 30 GB available, one at a time. Its reload check now streams one tensor at a time with a chunked sha256, so its peak is about one model (13–26 GB); it was about 40 GB with two full reloads.

**New order** (protocol unchanged; the unit-edit cache is the only compose output G4S.2 uses):
1. The right compose runs until its unit-edit cache is written, then stops.
2. The left compose runs.
3. The right compose re-runs from its cache to produce its pre-registered allocation report.

**Lost work:** about 3 h of left compute; no results.

**Priority guard (2026-12-14).**
- **Pause:** place_dual_shoes stage 1 runs on its own stream. It is paused when the pick_dual_bottles left-arm unit edits are cached, so that the left arm's G4S.2 stream fits under the GPU guard.
- **Resume:** it resumes per seed when both pick_dual_bottles arms are done.

**Three GPU workloads were unstable (2026-12-15 02:50).** In its first hour, the right-arm G4S.2 probe stream ran alongside the left compose and place_dual_shoes stage 1.
- **Probe stream:** its policy server failed CUDA-graph capture 3 times (cuDNN `DEVICE_ALLOCATION_FAILED`, then `cudaErrorStreamCaptureInvalidated`). It also had 2 render stalls.
- **Stage 1:** it was render-stalled about 90% of the time: about 7 watchdog restarts an hour, about 1 seed an hour, and seed 200115 skipped after 4 hangs. These stalls began before the probe stream started.

**Rule (replaces the guard above):**
- Stage 1 now waits until both pick_dual_bottles G4S.2 arms are done.
- It then resumes each arm per seed, up to the registered 20 competent scenes, with a 60-start watchdog.
- Its competent count at the pause: left 10 of 37 seeds, right 6 of 18.
- Nothing is re-scored and no criterion changes.
- The same rule applies to the composes: at most one RoboTwin stream while a compose runs.
  - The left compose is stopped once its unit-edit cache is written, as the right one was.
  - Both pre-registered allocation reports (reported, never used) are re-run from their caches after both G4S.2 arms and stage 1 are done.

**Stall-cause test (2026-12-15 03:07–03:44).** The left compose was suspended with SIGSTOP; its state and memory were kept.
- **Result:** the right-arm FD probe stream had 0 render stalls in 37 min, against 5–6 per hour with the compose running. A probe took 4.2 min, against 8–30 min.
- **Compose is the cause:** GPU compute from a running compose makes SAPIEN camera readback (`get_rgb`) hang.
- **Separate fault:** the policy server's CUDA-graph capture failure (cuDNN `DEVICE_ALLOCATION_FAILED`) also occurred with the GPU nearly empty. It is an intermittent startup fault, not memory pressure, and the watchdog clears it in about 1.5 min.

**Rules:**
- A compose never runs alongside a RoboTwin stream.
- `g4s2 fit` (about 50 GB host RAM, for the calibration pairs) never runs alongside a compose, which holds about 57 GB even when suspended.

**Serial schedule (schedS6, 03:50):**
1. The right-arm FD probes finish with the compose suspended.
2. The right driver is held after its last probe run, and a responses preview is computed from the same files.
3. The left compose runs alone until its unit-edit cache is written.
4. The right driver resumes (responses, fit, selection, and so on), and the left arm's G4S.2 starts.

## Computational-efficiency audit (owner directive 2026-12-15)

The protocol, sample sizes, controls, thresholds and physics are unchanged, and nothing trains. An optimisation is adopted only after it passes numerical and behavioural parity on its own.

**Implemented and deployed (09:30–10:30, not interrupting the running compose):**

1. **Resumable compose.**
   - Each unit edit is written atomically (temporary file, fsync, rename) to `units_….parts/<tensor>.npz` as it finishes.
   - Each part carries a fingerprint of task, arm, phases, protocol, sign, checkpoint files, calibration and held-out pair metadata, and the code that computes it.
   - A resumed run reuses only parts whose fingerprint matches, and the final cache is written atomically. Tests show that a run failing at tensor 3 keeps tensors 1–2, and that the resumed result equals an uninterrupted run array for array.
2. **`_linear` result cache.** The linear response sweep (22 tensors × ±ε × base and counterfactual replays on all calibration pairs) is stored with a sha256 fingerprint. It covers the target, protocol, ε, checkpoint, pair metadata and arrays, image store, unit-edit bytes and code. `g4s2 fit` repeats compose's sweep with identical inputs and now reuses it. Any input difference recomputes.
3. **Passive profiling.** This uses `wsp.perf`, switched on by `runs/.profile_on` and written to `runs/profiles/`. It records prefix-KV hits, computations, full-cache evictions and overflows, KV host-to-device bytes and time, denoising time, device-to-host time, CUDA and host peak memory, per-tensor unit-edit time and `_linear` time. Timers synchronise the GPU only while profiling. Replay was bit-identical with profiling on and off (server CPU, LeRobot 0.5.2 and transformers 5.5.4 code paths, fake model).
4. **Export timing.** `manifest.json` records load, edit, save and invariance times.
5. **Resource log.** `runs/admit/pi05_robotwin/resources.csv` samples every 30 s: GPU utilisation, VRAM, host MemAvailable and per-process GPU memory by role.

**First measurements.**
- The running compose holds 55.8 GB of host RAM, with a 72.4 GB peak (VmHWM).
- It runs one CPU thread at about 100% while GPU utilisation is 0%. In this phase it is CPU-bound, not GPU-bound.
- The BLAS cap is 6 threads per job, so the busy single thread is not a BLAS solve.
- py-spy cannot attach to a running process here (`ptrace_scope` = 1, no sudo). Later runs are profiled from the inside.

**Scheduling (item 5).**
- No lab GPU compute (compose, `fit`) runs beside a RoboTwin stream.
- schedS7 holds chainS5's left-arm start until the right `fit` ends.
- schedS8 pauses any right-arm RoboTwin stream while the left `fit` runs. It sends SIGSTOP to the watchdog and its process group. Before resuming it touches the log, so the pause is not counted as a stall, and the episode continues where it stopped.

**Report tool** (`python -m wsp.perf report --resources … --logs … --profiles …`). It gives GPU utilisation and memory overall and for each set of co-running roles, the host-RAM floor, time lost to watchdog events, and the profile counters. Time lost is counted as follows:
- **Stall:** its age plus the restart gap.
- **Crash:** the whole failed attempt, from its server start to the next server start.

Measured so far:
- **Right-arm FD probes (01:39–06:59):** 106 min lost (6 stalls, 25 startup capture crashes), about 33% of the stage's wall time. The stalls all fell in the window when a compose was running.
- **place_dual_shoes stage 1:** 3.5 h lost on the left arm and 2.6 h on the right, to 52 render stalls in total, all with a compose running.

**Right `g4s2 fit` profile (13:43–18:22, alone on the GPU; `runs/profiles/20261215T134305_238892.json`).** It was the first sweep with these inputs, so it missed the `_linear` cache once and has written it.

| Stage | Wall time | Share |
|---|---|---|
| Whole process | 16,736 s (4.65 h) | 100% |
| `_linear` sweep (100 replay calls, 102,180 replayed rows) | 16,384 s | 98% |
| – denoising (10 flow steps, batch 1) | 10,731 s | 64% |
| – prefix KV recomputation | 5,532 s | 33% |
| – KV host-to-device copies (1.82 TB) | 404 s | 2.4% |

- **Resources:** GPU utilisation averaged 60.6% (p90 96.6%), VRAM peaked at 9.9 GB, host RSS at 31.7 GB, and free host RAM never fell below 93 GB.
- **Compose, for comparison:** GPU utilisation 21.3% on average over 4.2 h. Compose is CPU-bound.
- **Prefix KV cache:** it hit 1.9% of the time (1,280 hits out of 66,490 requests) and was fully cleared 89 times. The calibration split's working set is 1,442 unique samples (334 base and 1,108 counterfactual) against a cap of 1,200. Every call that alternates between base and counterfactual rows therefore overflows and clears.
- **Repeated identical forward passes:** a base call replays 1,108 rows that cover only 334 distinct samples. Each row's output depends only on its sample id (batch 1, one fixed noise tensor for every row), so 70% of base-call denoising repeats identical evaluations.
- **Dominant bottleneck:** this lab-replay sweep is the dominant measured bottleneck of an arm, together with render stalls when lab compute overlaps RoboTwin, which are now removed by scheduling. The sweep holds the GPU exclusively for hours, because no RoboTwin stream may run beside it.

**Candidates tested before adoption (`perf.opt`, `perf.parity`).**
- **Two candidates:**
  - Size the prefix KV cache to the split's working set: `prefix_max_cached` 1,600, about 28 GB of host RAM.
  - Replay each distinct sample once in hook-free output replays and gather the rows (`unique_outputs`).
- **Expected effect:** prefix work falls to one computation per sample (about 2 min instead of 92), and denoising falls by about 35% (1,442 instead of 2,216 rows per base and counterfactual pair). Together that is about 2.1 h instead of 4.65 h per sweep.
- **Not adopted:** batched replay. It is within 0.0046 of native, but that is comparable to the measured drift per unit edit (0.004–0.036). It would need its own protocol version.
- **Switch:** both candidates are off unless `runs/.replay_opt` exists. That file is read each time a setting is used.
- **Parity gate (schedS9):** it holds the left `fit` at start, after schedS8 has paused the right stream. `perf.parity` then recomputes 2 of the right arm's 22 columns (g, D, P, T and P0) on the production path with both candidates on, and compares them with the right fit's cached result from the original code. The switch is written only if every array is bit-identical. Otherwise the original path stays.
- **Unit tests:** the switch, and unique-sample replay giving identical rows with one replay per distinct sample.

**Policy-server CUDA-graph capture failures (item 4, measured 2026-12-15).**
- **What happens:** the openpi server's `torch.compile` capture fails at its first inference (cuDNN allocation during capture, then `cudaErrorStreamCaptureInvalidated`).
- **Frequency:** across all pick_dual_bottles and lift_pot rt_watch logs, it hit 33–60% of server starts: 25 of 75 in the right-arm FD probes, 3 of 5 at the start of right-arm selection, and 13 of 29 in the lift_pot controls.
- **Not caused by co-running workloads:** it occurred with only one stream and no compose running.
- **Cost per failure:** about 2–2.5 min, made up of client scene setup and 50 steps (about 40 s), the 30 s watchdog pause and the server reload (about 55 s).
- **Fixes not adopted mid-experiment:** changing the server's compile mode could change the served actions between runs that are compared within an experiment. It is a candidate only for a new experiment, after behavioural parity.
- **Watchdog change adopted:** a capture failure is still restarted within the attempt budget, but no longer counts toward rt_watch's 6-consecutive-crash give-up. At these rates six failures in a row are plausible over a long run, and a give-up would leave a partial run. The watchdog logs the event as `policy-server capture failure`, and `perf.infra_loss` counts it as a crash.

**Two-stream instability and right-arm priority (2026-12-15, 18:22–19:45).**
- **Two streams, no lab compute (18:22–19:25):** the left reference run had 5 render stalls and 3 client crashes in 62 min. The right selection runs had 2 stalls and 4 capture failures in 34 min.
- **Pause:** schedS10 paused the left stream at 19:25 (SIGSTOP, as schedS8 does).
- **Hold:** the right arm passed selection at 19:31. Per owner item 6, schedS11 keeps the left stream paused until the right arm finishes (ARM_DONE or a pre-registered STOP), then resumes it with its log touched.
- **schedS8 false trigger:** at 18:34 schedS8 matched a short-lived process whose command line contained its pattern, and it exited. While the left arm is held, its fit cannot start beside a right stream. Future watchers match the interpreter path anchored at the start and require the process to persist.
- **Capture-failure streak:** the right fresh-replication run then failed at capture on 6 consecutive server starts (19:31–19:45), all on the same inductor-compiled partition (a cuDNN call, `CUDNN_STATUS_INTERNAL_ERROR_DEVICE_ALLOCATION_FAILED` during CUDA-graph recording). Under the old rt_watch rule this would have given up the run.
- **Single stream vs two streams (validation, 20:02–22:06):** with the left arm held, the right arm's validation runs (original right-held, original left-held, edited right-held) had 2 stalls and 0 capture failures in 2 h over 5 server starts. Over the two-stream hour before, the streams had 7 stalls and 7 crashes.
- **schedS12 (coverage rule):** see docs/03, G4S.2 step 5.

**Workload interleaving (owner 2026-12-16; resource classes in `05_ROADMAP.md`).**
- **GPU job queue (`gpuq`):** jobs carry a class, R (a RoboTwin stream), L (lab GPU compute) or Q (local LLM serving). The queue runs the lowest-numbered job when no GPU job of any class is running, external ones included: arm drivers, RoboTwin client or server, fit, compose, parity, offline replay, llama-server. It waits 120 s before a start, so a driver between two of its runs is not overrun. The place_dual_shoes stage-1 resume and the pick_dual_bottles compose allocation re-runs, which used to wait on fixed conditions and could have started together, are now queue jobs.
- **Queue order (2026-12-16, 01:00):**
  1. 20 G4S.3-R1, the right arm (R);
  2. 25 part B agent pair 6 (Q);
  3. 30 place_dual_shoes stage 1 resume (R);
  4. 35/45/55/65 part B pairs 7–10 (Q);
  5. 80 compose allocation (L).

  A part B job starts the local Qwen server, runs the map and no-patch sessions of one pair, and stops the server on exit. The agents' ACT tools run on the GPU, as in pairs 1–5, so the pooled arms share one backend. Agent sessions alternate with R jobs instead of waiting for the π0.5 arms to finish.
- **Two lab jobs at once:** during a fit window, a second class-L job may run beside it (no rendering) if MemAvailable is at least 70 GB (schedS13: PRES-1 offline analysis and the G4S.3-R1 offline gates).
- **Class-C backend:**
  - ACT runs on the CPU (`WSP_DEVICE=cpu`, `CUDA_VISIBLE_DEVICES=`), with MuJoCo rendering through Mesa EGL (`__EGL_VENDOR_LIBRARY_FILENAMES=…/50_mesa.json`). It creates no GPU context, so it can run beside a RoboTwin stream.
  - Measured on Gym-ALOHA transfer_cube: about 14 s per episode at batch 1, 27 s with 4 BLAS threads beside other work.
  - CPU rendering and inference are not bit-identical to GPU, so a CPU backend is admitted per task by re-measuring competence on the screening seeds. Every CPU experiment runs original and edited policies on the same backend.
  - **Admission rule:** CPU success rate at least the GPU rate minus 0.10 on screening seeds 0–49. For ALOHA transfer_cube the rule was written after 25 of the 50 CPU episodes had been seen (23 successes). For DuoBench it was written before any CPU episode.
  - **Gym-ALOHA transfer_cube: admitted.** CPU 42/50 against GPU 40/50, 0.84 vs 0.80. The CPU failures were seeds 7, 17, 29, 38, 42, 44, 46 and 49. Two separate processes gave identical episodes on seeds 0–3.
  - **DuoBench FR3, carry_pot and transfer_gate:** admission running (GPU 33/50 and 20/50).
  - **Load:** three CPU jobs (DuoBench admission and two COMP-1 processes) bring the 24-core host to a load of about 20. RoboTwin stalls are watched in this window. Mesa llvmpipe starts one render thread per core in each process by default, which oversubscribes the host. New class-C jobs set `LP_NUM_THREADS=2` (ADAPT-1 onwards); the three jobs already running were left as started. First RoboTwin stall beside them: 01:50, 40 min after they started, in line with the single-stream rate (2 in 2 h). A guard (`cpu_guard`) pauses the DuoBench admission (SIGSTOP) if the left probes reach 3 stalls. Two more stalls followed, at 02:32 and 02:43: 3 in about 95 min, roughly twice the single-stream rate. The guard paused the DuoBench admission at 02:44.
  - `duo_resume` restarts it (SIGCONT, progress kept) after 10 minutes with no RoboTwin client or policy server, for example in the left fit window.
  - **Stall record beside class-C jobs (left G4S.2 probes):**
    - **Before (no class-C job):** 0 stalls in 13 probes, about 2 h.
    - **Uncapped jobs, 00:53–03:52:** 7 stalls, at 01:50, 02:32, 02:43, 02:59, 03:09, 03:24 and 03:39. The DuoBench job was paused from 02:44.
    - **Capped COMP-1 sealed test, from 03:53 (host load 6–7):** 3 stalls, at 04:19, 04:35 and 04:44.
    - **Reading:** stalls began when class-C jobs began. They did not fall when the host load fell from about 24 to about 6. Load is therefore not the mechanism; something else these jobs share with the SAPIEN renderer may be (Mesa/EGL, memory bandwidth), or the onset is a coincidence.
    - **Open: a no-class-C control.** When the R stream restarts after the left fit, its first 2 h run with no class-C job, and its stall rate is compared with these windows. Until then, the DuoBench admission stays paused outside R-free windows.
  - Rule from this point: an uncapped llvmpipe job does not run beside an R stream. Class-C jobs beside R set `LP_NUM_THREADS=2` and BLAS threads to 4, at most three jobs.
