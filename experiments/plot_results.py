"""Figures for RESULTS.md: DEV beta sweep, E5 forgetting curve,
dev2 retrieval-rank distribution."""
import json
import os
from collections import defaultdict

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

RES = "/data/alchemical-rabbit/bdh-attention/results"

plt.rcParams.update({"font.size": 9, "figure.dpi": 110})


def beta_sweep():
    bdh, dct = defaultdict(list), defaultdict(list)
    kl = defaultdict(list)
    for line in open(os.path.join(RES, "e1_dev.jsonl")):
        r = json.loads(line)
        (bdh if "bdh" in r["cond"] else dct)[r["beta"]].append(r["em_all"])
        kl[(r["cond"], r["beta"])].append(r["mean_kl_first"])
    fig, axes = plt.subplots(1, 2, figsize=(7.5, 2.8))
    xs = sorted(bdh)
    axes[0].plot(xs, [sum(bdh[x]) / len(bdh[x]) for x in xs], "o-",
                 label="winKV+bdh")
    axes[0].plot(xs, [sum(dct[x]) / len(dct[x]) for x in xs], "s-",
                 label="winKV+dict")
    axes[0].set_xlabel(r"boost $\beta$")
    axes[0].set_ylabel("EM(all), DEV")
    axes[0].set_title("Recall under the 512-token budget")
    axes[0].legend()
    axes[0].grid(alpha=0.3)
    axes[1].plot(xs, [sum(kl[("winKV+bdh", x)]) for x in xs], "o-",
                 label="bdh channel KL")
    axes[1].set_xlabel(r"boost $\beta$")
    axes[1].set_ylabel("mean KL(boosted‖base)")
    axes[1].set_title("Channel is live, recall is not")
    axes[1].legend()
    axes[1].grid(alpha=0.3)
    fig.tight_layout()
    fig.savefig(os.path.join(RES, "fig_beta_sweep.png"),
                bbox_inches="tight")
    plt.close(fig)


def forgetting():
    d = defaultdict(list)
    for line in open(os.path.join(RES, "e5.jsonl")):
        r = json.loads(line)
        d[(r["filler"], r["cond"])].append(r["em_all"])
    fig, ax = plt.subplots(figsize=(4.2, 2.8))
    for cond, style in (("fullKV", "o-"), ("winKV", "s-"),
                        ("winKV+bdh", "^-")):
        xs = sorted({f for f, c in d if c == cond})
        ax.plot(xs, [sum(d[(x, cond)]) / len(d[(x, cond)]) for x in xs],
                style, label=cond)
    ax.set_xscale("log")
    ax.set_xlabel("filler tokens after the facts")
    ax.set_ylabel("EM(all)")
    ax.set_title("Forgetting curve (512-token budget)")
    ax.legend()
    ax.grid(alpha=0.3)
    fig.tight_layout()
    fig.savefig(os.path.join(RES, "fig_forgetting.png"),
                bbox_inches="tight")
    plt.close(fig)


def retrieval_ranks():
    ranks = {}
    for line in open(os.path.join(RES, "e1_dev2.jsonl")):
        r = json.loads(line)
        if r.get("kind") == "retrieval":
            ranks[r["probe"]] = [x["rank"] for x in r["diag"]
                                 if x["rank"] is not None]
    fig, ax = plt.subplots(figsize=(4.2, 2.8))
    labels = list(ranks.keys())
    ax.boxplot([ranks[l] for l in labels], tick_labels=labels)
    ax.set_yscale("log")
    ax.set_ylabel("target rank in pure Hebbian read-out")
    ax.set_title("The memory retrieves (median rank 1)")
    fig.tight_layout()
    fig.savefig(os.path.join(RES, "fig_retrieval_ranks.png"),
                bbox_inches="tight")
    plt.close(fig)


if __name__ == "__main__":
    beta_sweep()
    forgetting()
    retrieval_ranks()
    print("figures written to results/fig_*.png")
