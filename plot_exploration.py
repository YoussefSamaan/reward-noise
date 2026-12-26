"""Plot the first 3,000 steps of existing coursework replays."""
import csv
from pathlib import Path
from statistics import mean
import matplotlib.pyplot as plt

results = Path(__file__).resolve().parent / "results"
with (results / "replay.csv").open() as file:
    pairs = {(r["agent"], r["condition"], int(r["seed"])): int(r["pairs3000"])
             for r in csv.DictReader(file)}

plt.rcParams.update({"svg.hashsalt": "coverage", "font.size": 12, "text.color": "#132846"})
fig, axes = plt.subplots(1, 2, figsize=(10, 5.75), sharey=True)
fig.subplots_adjust(top=.75, bottom=.2, wspace=.15)
fig.suptitle("Early exploration in CartPole", fontsize=21, weight="bold", y=.96)
fig.text(.5,.84,"Distinct state–action pairs in the first 3,000 steps  ·  Each line follows one seed",ha="center")
for ax, agent, name, color in zip(axes, ("Q","ES"), ("Q-learning","Expected SARSA"), ("#2453bc","#087a70")):
    runs = [(pairs[agent,"clean",i], pairs[agent,"normal10",i]) for i in range(10)]
    a,b = map(mean,zip(*runs))
    print(name,a,b,b/a,sum(y>x for x,y in runs))
    for run in runs:
        ax.plot([0,1],run,"o-",color=color,alpha=.52,lw=1.6,ms=5)
    ax.set_title(f"{name}   {b/a:.2f}×",weight="bold",color=color,pad=10)
    ax.set_xticks([0,1],[f"No noise\nMean {a:.1f}",f"Gaussian σ = 10\nMean {b:.1f}"])
    ax.set_xlim(-.25,1.25)
    ax.set_ylim(bottom=0)
    ax.tick_params(length=0,pad=9,labelcolor="#344865")
    ax.grid(axis="y",color="#e2e8f0")
    ax.set_axisbelow(True)
    ax.spines[:].set_visible(False)
fig.savefig(results/"exploration.svg",metadata={"Date":None})
