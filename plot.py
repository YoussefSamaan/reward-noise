"""Render the report figure with Python's standard library."""
import csv
from pathlib import Path
from html import escape

results = Path(__file__).parent / "results"
ink, muted, teal, plum = "#172e46", "#526880", "#007468", "#824484"
svg = ['<svg xmlns="http://www.w3.org/2000/svg" viewBox="0 0 800 460" width="800" height="460">',
       '<rect width="800" height="460" fill="#f8fafc" rx="16"/>']


def label(x, y, value, size=18, color=ink, weight=400, anchor="start"):
    svg.append(f'<text x="{x}" y="{y}" font-family="Arial,sans-serif" font-size="{size}" '
               f'fill="{color}" font-weight="{weight}" text-anchor="{anchor}">{escape(str(value))}</text>')


def line(x1, y1, x2, y2, color="#dce4eb", width=1):
    svg.append(f'<path d="M{x1} {y1} L{x2} {y2}" stroke="{color}" stroke-width="{width}"/>')


def dot(x, y, radius, color):
    svg.append(f'<circle cx="{x}" cy="{y}" r="{radius}" fill="{color}"/>')


from statistics import mean

with (results / "cartpole.csv").open() as source:
    runs = list(csv.DictReader(source))
label(32, 43, "CartPole  /  Return after training", 27, ink, 700)
label(32, 77, "Each dot represents one seed. The horizontal line marks the mean.", 18, muted)
for panel, (agent, title, color) in enumerate([
    ("q-learning", "Q-learning", teal), ("expected-sarsa", "Expected SARSA", plum)
]):
    left = 66 + panel * 378
    label(left, 121, title, 21, color, 700)
    for tick in range(0, 121, 30):
        y = 360 - tick * 1.8
        line(left, y, left + 320, y)
        label(left - 9, y + 5, tick, 15, muted, anchor="end")
    for index, sigma in enumerate([0, 1, 5, 10]):
        group = {int(row["seed"]): float(row["mean_clean_return"]) for row in runs
                 if row["algorithm"] == agent and float(row["sigma"]) == sigma}
        assert set(group) == set(range(5))
        x = left + 40 + index * 80
        for seed, value in group.items():
            dot(x + (seed - 2) * 10, 360 - value * 1.8, 4.5, color)
        avg = mean(group.values())
        line(x - 28, 360 - avg * 1.8, x + 28, 360 - avg * 1.8, ink, 3)
        label(x, 385, f"σ {sigma}", 16, muted, anchor="middle")
        label(x, 411, f"{avg:.2f}", 18, color, 700, "middle")
label(32, 444, "σ = training reward noise SD      ·      Return = mean steps over 20 clean episodes", 16, muted)
(results / "returns.svg").write_text("\n".join(svg + ["</svg>"]), encoding="utf-8")
