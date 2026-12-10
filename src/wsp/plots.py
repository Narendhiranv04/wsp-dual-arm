"""Figures from saved rollout records only (no recomputation of results). PDF/SVG vector output plus PNG preview."""
import numpy as np

COLORS = {"sham": "#4C72B0", "held": "#DD8452", "edited": "#55A868", "left": "#8172B3", "right": "#C44E52"}


def _save(fig, path):
    for ext in ("pdf", "png"):
        fig.savefig(f"{path}.{ext}", dpi=160, bbox_inches="tight")


def _series(rec, hz=30.0):
    gt = rec["gt"][:-1]
    t = np.arange(len(gt)) / hz
    tcp = {a: np.array([g[f"tcp_{a}"] for g in gt]) for a in ("left", "right")}
    speed = {a: np.r_[0.0, np.linalg.norm(np.diff(tcp[a], axis=0), axis=1) * hz] for a in tcp}
    return t, gt, speed


def timeline(runs, path, title, hold=None, hz=30.0, labels=None):
    """runs: {name: rollout record}. Panels: stage, per-arm TCP speed, gripper commands, ground-truth grasps.
    hold: (start_step, n_steps, arm) shaded on every panel."""
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    fig, ax = plt.subplots(4, 1, figsize=(8, 8.5), sharex=True)
    for name, rec in runs.items():
        t, gt, speed = _series(rec, hz)
        c = COLORS.get(name, None)
        ax[0].step(t, [g["stage"] for g in gt], where="post", color=c, label=(labels or {}).get(name, name))
        for a, ls in (("left", "-"), ("right", "--")):
            ax[1].plot(t, speed[a], ls, color=c, lw=1, label=f"{name} {a}")
            gi = rec["layout"][a][2]
            ax[2].plot(t, rec["exec"][: len(t), gi], ls, color=c, lw=1, label=f"{name} {a}")
            ax[3].step(t, [int(g[f"grasp_{a}"]) + (0.04 if a == "right" else 0) for g in gt], ls, where="post",
                       color=c, lw=1, label=f"{name} {a}")
    if hold is not None:
        for a in ax:
            a.axvspan(hold[0] / hz, (hold[0] + hold[1]) / hz, color="0.85", zorder=0)
        ax[0].text(hold[0] / hz, 0.1, f" {hold[2]} arm held", fontsize=8, va="bottom")
    ax[0].set_ylabel("task stage")
    ax[1].set_ylabel("TCP speed (m/s)")
    ax[2].set_ylabel("gripper command\n(executed)")
    ax[3].set_ylabel("grasped (sim GT)")
    ax[3].set_yticks([0, 1])
    ax[3].set_xlabel("time (s), 30 Hz control")
    ax[0].legend(fontsize=7, loc="upper left")
    ax[1].legend(fontsize=6, ncol=2)
    fig.suptitle(title, fontsize=10)
    fig.tight_layout()
    _save(fig, path)
    plt.close(fig)


def bars(groups, path, title, ylabel):
    """groups: {condition: list of per-episode values}; bar = mean, error bar = 95% bootstrap CI of the mean,
    white tick = median, dots = individual episodes."""
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    rng = np.random.default_rng(0)
    fig, ax = plt.subplots(figsize=(1.6 + 1.1 * len(groups), 3.6))
    for i, (k, v) in enumerate(groups.items()):
        v = np.asarray([x for x in v if x is not None and np.isfinite(x)], float)
        if v.size == 0:
            continue
        bs = rng.choice(v, (2000, v.size)).mean(1)
        lo, hi = np.percentile(bs, [2.5, 97.5])
        ax.bar(i, v.mean(), color=COLORS.get(k.split()[0], "0.6"), alpha=0.8)
        ax.errorbar(i, v.mean(), [[v.mean() - lo], [hi - v.mean()]], color="k", capsize=3)
        ax.scatter(i + rng.uniform(-0.15, 0.15, v.size), v, s=8, color="k", zorder=3)
        ax.scatter(i, np.median(v), marker="_", s=300, color="w", zorder=4)
        ax.text(i, -0.02, f"n={v.size}", ha="center", va="top", fontsize=7, transform=ax.get_xaxis_transform())
    ax.set_xticks(range(len(groups)), list(groups), rotation=20, fontsize=8)
    ax.tick_params(axis="x", pad=12)
    ax.set_ylabel(ylabel)
    ax.set_title(title, fontsize=9)
    fig.tight_layout()
    _save(fig, path)
    plt.close(fig)


def weights(deltas, path, title):
    """deltas: {tensor name: (W0, dW)} as float arrays. Panels: relative Frobenius norm per tensor, singular-value
    spectrum of each dW (normalized), and the dW heatmap of the smallest edited tensor (usually the action head)."""
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    names = list(deltas)
    short = [n.replace("model.", "").replace(".weight", "").replace("layers.", "L") for n in names]
    rel = [np.linalg.norm(d) / max(np.linalg.norm(w), 1e-12) for w, d in deltas.values()]
    fig, ax = plt.subplots(1, 3, figsize=(15, 4.2), gridspec_kw={"width_ratios": [1.1, 1, 1.2]})
    ax[0].barh(range(len(names)), rel, color="#55A868")
    ax[0].set_yticks(range(len(names)), short, fontsize=7)
    ax[0].invert_yaxis()
    ax[0].set_xlabel("||ΔW||_F / ||W||_F")
    for s, (w, d) in zip(short, deltas.values()):
        sv = np.linalg.svd(d, compute_uv=False)
        ax[1].semilogy(np.arange(1, min(len(sv), 64) + 1), sv[:64] / max(sv[0], 1e-30), lw=1, label=s)
    ax[1].set_xlabel("singular value index")
    ax[1].set_ylabel("σ_i / σ_1 of ΔW")
    ax[1].legend(fontsize=6)
    k = min(names, key=lambda n: deltas[n][1].size)
    d = deltas[k][1]
    m = np.abs(d).max() or 1.0
    im = ax[2].imshow(d, aspect="auto", cmap="RdBu_r", vmin=-m, vmax=m, interpolation="nearest")
    ax[2].set_title(f"ΔW of {k.replace('model.', '')} (rows = action dims)", fontsize=8)
    ax[2].set_xlabel("input feature")
    ax[2].set_ylabel("output row")
    fig.colorbar(im, ax=ax[2], fraction=0.04)
    fig.suptitle(title, fontsize=10)
    _save(fig, path)
    plt.close(fig)


def arch_map(path, title, edited, mediation):
    """ACT information-flow map. edited: {block: rel norm}; mediation: {block: fraction of the approach contrast
    carried, from activation patching}. Blocks are drawn left to right; edited blocks are filled green."""
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    seq = ["cameras\n(head, L/R wrist)", "ResNet-18\n+ img proj", "encoder L0", "encoder L1", "encoder L2",
           "encoder L3", "decoder\ncross-attn", "decoder FFN", "action head\n(512→16)"]
    xy = {b: (i, 0) for i, b in enumerate(seq)}
    xy["joint state\n(16-D) proj"] = (1, -1.2)
    fig, ax = plt.subplots(figsize=(15, 3.4))
    for b, (x, y) in xy.items():
        e = edited.get(b)
        ax.add_patch(plt.Rectangle((x - 0.45, y - 0.4), 0.9, 0.8, fc="#55A868" if e else "#EEEEEE", ec="0.3"))
        txt = b + (f"\nedit {e:.3f}" if e else "") + (f"\nmediates {mediation[b]:.2f}" if b in mediation else "")
        ax.text(x, y, txt, ha="center", va="center", fontsize=7)
    for a, b in zip(seq, seq[1:]):
        ax.annotate("", xy=(xy[b][0] - 0.45, 0), xytext=(xy[a][0] + 0.45, 0), arrowprops={"arrowstyle": "->"})
    ax.annotate("", xy=(2 - 0.45, -0.1), xytext=(1 + 0.45, -1.2), arrowprops={"arrowstyle": "->"})
    ax.set_xlim(-0.6, 8.6)
    ax.set_ylim(-1.8, 0.7)
    ax.axis("off")
    ax.set_title(title, fontsize=10)
    _save(fig, path)
    plt.close(fig)


def heat(M, rows, cols, path, title, cbar="fraction"):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    M = np.asarray(M, float)
    fig, ax = plt.subplots(figsize=(1.2 * len(cols) + 2.5, 0.55 * len(rows) + 1.6))
    im = ax.imshow(M, cmap="viridis", vmin=0, vmax=max(1.0, np.nanmax(M)))
    ax.set_xticks(range(len(cols)), cols, fontsize=8, rotation=20)
    ax.set_yticks(range(len(rows)), rows, fontsize=8)
    for i in range(M.shape[0]):
        for j in range(M.shape[1]):
            ax.text(j, i, f"{M[i, j]:.2f}", ha="center", va="center", fontsize=7, color="w" if M[i, j] < 0.6 else "k")
    fig.colorbar(im, ax=ax, fraction=0.04, label=cbar)
    ax.set_title(title, fontsize=9)
    _save(fig, path)
    plt.close(fig)
