"""Figures built from results.json."""

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt

from .evaluate import NAMES

STYLE = {
    "never": ("#555555", "s"), "always": ("#111111", "D"),
    "token_prob": ("#0072B2", "o"), "entropy": ("#56B4E9", "^"),
    "consistency": ("#009E73", "v"), "combined": ("#D55E00", "P"),
    "router_question": ("#CC79A7", "X"), "router_full": ("#E69F00", "*"),
}


def _finish(fig, path):
    fig.tight_layout()
    fig.savefig(path, dpi=200)
    plt.close(fig)


def _clean(ax):
    ax.spines[["top", "right"]].set_visible(False)
    ax.grid(alpha=0.25, linewidth=0.6)


def accuracy_vs_cost(results, path):
    """Tuned operating points with 95% CIs: accuracy against search rate, and against tokens."""
    fig, axes = plt.subplots(1, 2, figsize=(10, 4.4), sharey=True)
    for ax, key, label in ((axes[0], "search_rate", "Share of questions searched"),
                           (axes[1], "tokens", "Tokens per question")):
        for name, (color, marker) in STYLE.items():
            r = results["main"][name]
            y = r["accuracy"]
            ax.errorbar(r[key]["mean"], y["mean"],
                        yerr=[[y["mean"] - y["low"]], [y["high"] - y["mean"]]],
                        color=color, marker=marker, markersize=8, capsize=3, linestyle="none",
                        label=NAMES[name])
        ax.set_xlabel(label)
        _clean(ax)
    never, always = results["main"]["never"]["accuracy"]["mean"], results["main"]["always"]["accuracy"]["mean"]
    axes[0].plot([0, 1], [never, always], color="#999999", linestyle="--", linewidth=1,
                 label="Random search at that rate")
    axes[0].set_ylabel("Accuracy (test)")
    handles, labels = axes[0].get_legend_handles_labels()
    fig.legend(handles, labels, loc="lower center", ncol=3, frameon=False, fontsize=8)
    fig.tight_layout(rect=(0, 0.17, 1, 1))
    fig.savefig(path, dpi=200)
    plt.close(fig)


def routing_curves(results, path):
    """Accuracy when the k% most uncertain questions are searched, for every k."""
    fig, ax = plt.subplots(figsize=(6.4, 4.4))
    for name, c in results["curves"].items():
        ax.plot(c["search_rate"], c["accuracy"], color=STYLE[name][0], linewidth=1.6, label=NAMES[name])
    never, always = results["main"]["never"]["accuracy"]["mean"], results["main"]["always"]["accuracy"]["mean"]
    ax.plot([0, 1], [never, always], color="#999999", linestyle="--", linewidth=1, label="Random")
    ax.set_xlabel("Share of questions searched")
    ax.set_ylabel("Accuracy (test)")
    ax.legend(frameon=False, fontsize=8)
    _clean(ax)
    _finish(fig, path)


def ablation(results, path):
    """AUROC of each signal set for 'the closed-book answer is wrong'."""
    labels = {"token_prob": "token probability", "entropy": "entropy", "consistency": "consistency",
              "no_token_prob": "without token prob.", "no_entropy": "without entropy",
              "no_consistency": "without consistency", "combined": "all three"}
    fig, ax = plt.subplots(figsize=(6.4, 3.4))
    for y, name in enumerate(reversed(labels)):
        for target, color, shift in (("closed_book_wrong", "#0072B2", 0.13),
                                     ("search_helps", "#D55E00", -0.13)):
            r = results["auroc"][name][target]
            if r["mean"] is None:
                continue
            ax.errorbar(r["mean"], y + shift, xerr=[[r["mean"] - r["low"]], [r["high"] - r["mean"]]],
                        color=color, marker="o", capsize=3,
                        label=target.replace("_", " ") if y == 0 else None)
    ax.axvline(0.5, color="#999999", linestyle="--", linewidth=1)
    ax.set_yticks(range(len(labels)), list(reversed(labels.values())))
    ax.set_xlabel("AUROC on test (0.5 = chance)")
    ax.legend(frameon=False, fontsize=8)
    _clean(ax)
    _finish(fig, path)
