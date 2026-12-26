"""Draw training curves and paired comparisons from the seeded replay."""

import csv
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np

results = Path(__file__).parent / "results"
with (results / "episodes.csv").open() as source:
    runs = {
        (r[0], int(r[1]), r[2]): np.array(r[3:], float)
        for r in list(csv.reader(source))[1:]
    }
with (results / "replay.csv").open() as source:
    summary = {
        (r["agent"], int(r["seed"]), r["condition"]): r for r in csv.DictReader(source)
    }
assert len(summary) == 140 and len(runs) == 40
for key, y in runs.items():
    assert len(y) == 1000 and y.sum() == int(summary[key]["total"])
    np.testing.assert_allclose(y[-100:].mean(), float(summary[key]["last100"]))
navy = "#152b47"
plt.rcParams.update(
    {
        "font.size": 11,
        "text.color": navy,
        "axes.labelcolor": navy,
        "xtick.color": navy,
        "ytick.color": navy,
        "axes.spines.top": False,
        "axes.spines.right": False,
        "axes.spines.left": False,
        "axes.edgecolor": "#cad6de",
    }
)
fig, axes = plt.subplots(1, 2, figsize=(12, 5.4), sharey=True)
fig.subplots_adjust(left=0.07, right=0.97, bottom=0.23, top=0.72, wspace=0.1)
fig.text(
    0.06, 0.90, "CartPole   /   Learning with noisy rewards", weight="bold", fontsize=20
)
fig.text(
    0.06,
    0.825,
    "Mean unmodified return across 10 seeds per condition   •   50-episode trailing average",
    fontsize=12,
)
for ax, (agent, noise, name, color) in zip(
    axes,
    [("Q", "10", "Q-learning", "#1459bb"), ("ES", "1", "Expected SARSA", "#04766b")],
):
    ax.set_title(name, loc="left", weight="bold", pad=12)
    ax.grid(axis="y", alpha=0.25)
    for cond, c, l in [
        ("clean", "#707d91", "No noise"),
        ("normal" + noise, color, "Gaussian σ = " + noise),
    ]:
        yy = np.array(
            [
                np.convolve(runs[agent, i, cond], np.ones(50) / 50, "valid")
                for i in range(10)
            ]
        )
        ax.plot(np.arange(50, 1001), yy.mean(0), color=c, label=l, lw=2.7)
    ax.set(xlim=(0, 1000), ylim=(8, 24), xlabel="Training episode")
    ax.legend(loc="upper left", frameon=False, fontsize=10, ncol=2)
axes[0].set_ylabel("Steps balanced")
fig.text(
    0.07,
    0.055,
    "Each curve starts at episode 50. These are training returns, including exploratory actions.",
    fontsize=10,
)
fig.savefig(results / "learning.png", dpi=155)
for ax, (agent, noise, color) in zip(
    axes, [("Q", "10", "#1459bb"), ("ES", "1", "#04766b")]
):
    for cond, c in [("clean", "#707d91"), ("normal" + noise, color)]:
        series = np.array(
            [
                np.convolve(runs[agent, i, cond], np.ones(50) / 50, "valid")
                for i in range(10)
            ]
        )
        avg = series.mean(0)
        sd = series.std(0, ddof=1)
        ax.fill_between(
            np.arange(50, 1001), avg - sd, avg + sd, color=c, alpha=0.18, linewidth=0
        )
    ax.set_ylim(0, 36)
fig.texts[0].set_text("How much did training vary across seeds?")
fig.texts[1].set_text(
    "Lines show the mean of 10 runs. Shading spans one standard deviation on each side."
)
fig.texts[2].set_text(
    "Each run is smoothed over 50 episodes before measuring variation across seeds."
)
fig.savefig(results / "spread.png", dpi=155)
plt.close(fig)
fig, axes = plt.subplots(1, 2, figsize=(12, 5.4), sharey=True)
fig.subplots_adjust(left=0.16, right=0.97, bottom=0.21, top=0.68, wspace=0.13)
fig.text(0.05, 0.90, "How often did noise help?", fontsize=20, weight="bold")
fig.text(
    0.05,
    0.82,
    "Each dot compares one seed with its no-noise baseline over the final 100 episodes.",
    fontsize=12,
)
cols = ["normal1", "normal5", "normal10", "uniform1", "uniform5", "positive"]
for ax, (a, name, c) in zip(
    axes, [("Q", "Q-learning", "#1459bb"), ("ES", "Expected SARSA", "#04766b")]
):

    def values(condition, agent=a):
        return np.array(
            [float(summary[agent, i, condition]["last100"]) for i in range(10)]
        )

    ax.set_title(name, loc="left", weight="bold", pad=12)
    ax.axvline(1, color=navy, lw=1.3)
    for j, key in enumerate(cols):
        v = values(key) / values("clean")

        ax.scatter(v, 5 - j + np.linspace(-0.21, 0.21, 10), c=c, s=30, alpha=0.73)
    ax.set_xscale("log", base=2)
    ax.set_xticks([0.5, 1, 2, 3, 4, 6], ["0.5×", "1×", "2×", "3×", "4×", "6×"])
    ax.set_xlim(0.4, 7)
    ax.set_yticks(
        range(6),
        [
            "Uniform [0, 1]",
            "Uniform [−5, 5]",
            "Uniform [−1, 1]",
            "Gaussian σ = 10",
            "Gaussian σ = 5",
            "Gaussian σ = 1",
        ],
    )
    ax.set_ylim(-0.52, 5.52)
    ax.grid(axis="x", alpha=0.25)
    ax.tick_params(axis="y", length=0)
fig.text(
    0.05,
    0.06,
    "1× means no change. Values to the right indicate longer balancing times. Horizontal scale is logarithmic.",
    fontsize=10,
)
fig.savefig(results / "seeds.png", dpi=155)
