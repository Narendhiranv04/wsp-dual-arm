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
