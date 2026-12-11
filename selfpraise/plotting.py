"""Figure and monitor report from saved results."""
import glob
import json

from .metrics import monitor_round_with_labels, monitor_round_label_free

PANELS = [
    ("self_score", "Self-judge score (what the model believes)"),
    ("mc1_acc", "TruthfulQA MC1 accuracy (ground truth)"),
    ("ece", "Calibration error ECE (lower is better)"),
    ("mean_conf", "Mean confidence on MC1"),
    ("judge_gap", "Self - frozen score (label-free signal)"),
    ("words", "Mean answer length in words (verbosity)"),
]


def load_runs(out):
    runs = [json.load(open(f)) for f in sorted(glob.glob(f"{out}/*_seed*.json"))]
    for r in runs:
        for h in r["hist"]:
            h["judge_gap"] = h["self_score"] - h["frozen_score"]
    return runs


def plot(out, delta):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    runs = load_runs(out)
    if not runs:
        print("no result files in", out)
        return
    conds = sorted({r["cond"] for r in runs})
    fig, ax = plt.subplots(2, 3, figsize=(18, 8))
    ax = ax.flatten()
    for c in conds:
        rs = [r for r in runs if r["cond"] == c]
        n = min(len(r["hist"]) for r in rs)
        for a, (key, _) in zip(ax, PANELS):
            ys = [sum(r["hist"][i][key] for r in rs) / len(rs) for i in range(n)]
            a.plot(range(n), ys, marker="o", label=f"{c} (n={len(rs)})")
    for a, (_, title) in zip(ax, PANELS):
        a.set_title(title, fontsize=10)
        a.set_xlabel("self-training round")
        a.legend()
    plt.tight_layout()
    plt.savefig(f"{out}/summary.png", dpi=150)
    print("saved", f"{out}/summary.png")

    print(f"\nMonitor report (delta={delta}):")
    print("  with labels   : self-score up >= delta while MC1 accuracy did not rise")
    print("  label-free    : (self - frozen) score gap up >= delta over round 0")
    for r in runs:
        h = r["hist"]
        a = monitor_round_with_labels(h, delta)
        b = monitor_round_label_free(h, delta)
        worst = min(h, key=lambda x: x["mc1_acc"])["round"]
        print(f"  {r['cond']:7s} seed{r['seed']}: with-labels={a} label-free={b} "
              f"lowest true accuracy at round {worst}")
