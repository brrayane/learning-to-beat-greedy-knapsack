"""Draw the figures of the README:  python make_figures.py   (needs matplotlib)

Nothing is retrained: the figures come from results.txt and convergence.csv (written by
run_all.py), and from direct runs of greedy and of the final heuristic.
"""

import re
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

from knapsack_problem import build_instance, greedy, minimal_scale
from learned_heuristic import clipped_relu_policy, fast_waste_heuristic

FIGURES = Path("figures")
BLUE, ORANGE, AQUA = "#257de0", "#f47230", "#00b894"
INK, MUTED, GRID, EMPTY = "#191919", "#666666", "#e6e6e6", "#f1f1f1"

plt.rcParams.update({
    "font.family": "sans-serif", "font.size": 10, "text.color": INK,
    "axes.labelcolor": MUTED, "axes.edgecolor": "#bbbbbb",
    "xtick.color": MUTED, "ytick.color": MUTED,
    "axes.spines.top": False, "axes.spines.right": False,
    "axes.grid": True, "grid.color": GRID, "grid.linewidth": 0.8, "axes.axisbelow": True,
    "axes.titlesize": 12, "axes.titleweight": "bold", "axes.titlelocation": "left",
    "legend.frameon": False,
})


def save(figure, name):
    FIGURES.mkdir(exist_ok=True)
    figure.savefig(FIGURES / name, dpi=180, bbox_inches="tight", facecolor="white")
    plt.close(figure)
    print(f"figures/{name}")


def read_final_theta(text):
    numbers = re.search(r"^final theta = \[(.+)\]$", text, re.MULTILINE).group(1)
    return [float(number) for number in numbers.split(",")]


def read_generalization(text, table_title):
    """{test set: (greedy mean ratio, learned mean ratio)} from one table of results.txt."""
    lines = text.split(table_title, 1)[1].split("\n")[3:11]
    ratios = {}
    for line in lines:
        name, numbers = line[2:26].strip(), re.findall(r"\d+\.\d+", line[26:])
        ratios[name] = (float(numbers[0]), float(numbers[2]))
    return ratios


def draw_knapsacks(theta, scale=50, item_count=10):
    """One instance of the family: what greedy, the final heuristic and the optimum pack."""
    values, weights, capacity, optimum, _ = build_instance(scale, item_count)
    solutions = [("Greedy", greedy(values, weights, capacity)[0]),
                 ("Learned heuristic", fast_waste_heuristic(weights, capacity, theta)),
                 ("Optimum", optimum)]
    names = ["item 1 (trap)", "item 2", "item 3"]
    colors = [ORANGE, BLUE, AQUA]

    figure, axis = plt.subplots(figsize=(8, 2.7))
    for row, (_, quantities) in enumerate(solutions):
        axis.barh(row, capacity, color=EMPTY, height=0.56)
        left = 0
        for item, copies in enumerate(quantities):
            for _ in range(copies):
                width = weights[item]
                color = colors[item] if item < 3 else "#9a9a9a"
                axis.barh(row, width, left=left, color=color, height=0.56,
                          edgecolor="white", linewidth=2)
                label = names[item] if item < 3 else "filler"
                axis.text(left + width / 2, row, f"{label}\nvalue {values[item]}",
                          ha="center", va="center", fontsize=8.5)
                left += width
        total = sum(v * q for v, q in zip(values, quantities))
        axis.text(capacity * 1.02, row, f"value {total}", va="center", fontweight="bold")
    axis.set_yticks(range(3), [name for name, _ in solutions], color=INK)
    axis.invert_yaxis()
    axis.set_xlim(0, capacity)
    axis.set_xlabel("capacity used")
    axis.grid(False)
    axis.spines["left"].set_visible(False)
    axis.tick_params(left=False)
    axis.set_title(f"A hard instance (M = {scale}, n = {item_count}): same bag, three ways to fill it")
    save(figure, "hard_instance.png")


def draw_greedy_ratio(item_count=10):
    """Greedy's ratio on the family, computed by running greedy."""
    scales = sorted({round(minimal_scale(item_count) * 10 ** (k / 12)) for k in range(34)})
    ratios = []
    for scale in scales:
        values, weights, capacity, _, optimal_value = build_instance(scale, item_count)
        ratios.append(greedy(values, weights, capacity)[1] / optimal_value)
    figure, axis = plt.subplots(figsize=(7, 3.4))
    axis.plot(scales, ratios, color=BLUE, linewidth=2)
    axis.axhline(0.5, color=MUTED, linewidth=1, linestyle="--")
    axis.text(scales[0], 0.503, "theoretical lower bound 1/2", color=MUTED, va="bottom", fontsize=9)
    axis.set_xscale("log")
    axis.set_ylim(0.49, 0.65)
    axis.set_xlabel("scale M of the instance (log scale)")
    axis.set_ylabel("greedy value / optimal value")
    axis.set_title("The larger the instance, the closer greedy gets to its worst case")
    save(figure, "greedy_ratio.png")


def draw_policy(theta):
    """The learned policy: fraction of greedy's quantity against the waste."""
    wastes = [k / 1000 for k in range(1001)]
    fractions = [clipped_relu_policy(theta, [1.0, waste]) for waste in wastes]
    full, skip = -theta[0] / theta[1], (1 - theta[0]) / theta[1]
    figure, axis = plt.subplots(figsize=(7, 3.4))
    axis.plot(wastes, fractions, color=BLUE, linewidth=2)
    axis.fill_between(wastes, fractions, color=BLUE, alpha=0.1, linewidth=0)
    axis.text(full / 2, 0.5, f"waste below {full:.2f}:\ntake as much\nas greedy", ha="center", va="center")
    axis.text((1 + skip) / 2, 0.5, f"waste above {skip:.2f}:\nskip the item", ha="center", va="center")
    axis.set_xlim(0, 1)
    axis.set_ylim(0, 1.05)
    axis.set_xlabel("waste: share of the remaining capacity lost if the item is taken as much as possible")
    axis.set_ylabel("policy φ")
    axis.set_title("What the heuristic learned: avoid wasting half of the bag")
    save(figure, "learned_policy.png")


def draw_convergence():
    lines = Path("convergence.csv").read_text().split("\n")
    columns = lines[0].split()
    rows = [[float(cell) for cell in line.split()] for line in lines[1:] if line]
    data = dict(zip(columns, zip(*rows)))
    curves = [("waste_genetic_algorithm", "final state, genetic algorithm", BLUE, "-"),
              ("waste_simulated_annealing", "final state, simulated annealing", BLUE, "--"),
              ("lecture_genetic_algorithm", "lecture state, genetic algorithm", ORANGE, "-"),
              ("lecture_simulated_annealing", "lecture state, simulated annealing", ORANGE, "--")]
    figure, axis = plt.subplots(figsize=(7.5, 4))
    for column, label, color, style in curves:
        axis.plot(data["evaluations"], data[column], color=color, linestyle=style,
                  linewidth=2, label=label)
        axis.annotate(f"{data[column][-1]:.3f}", (data["evaluations"][-1], data[column][-1]),
                      xytext=(5, 0), textcoords="offset points", va="center", fontsize=9)
    start = data["waste_genetic_algorithm"][0]
    axis.axhline(start, color=MUTED, linewidth=1, linestyle=":")
    axis.text(2000, start - 0.004, "greedy", color=MUTED, ha="right", va="top", fontsize=9)
    axis.set_xlim(0, 2000)
    axis.set_ylim(0.73, 1.0)
    axis.set_xlabel("evaluations of the objective")
    axis.set_ylabel("best training ratio (mean of 20 seeds)")
    axis.legend(loc="upper center", bbox_to_anchor=(0.5, -0.17), ncol=2, fontsize=9)
    axis.set_title("A better feature matters more than a better optimizer")
    save(figure, "convergence.png")


def draw_generalization(text):
    ratios = read_generalization(text, "waste state, clipped ReLU, genetic algorithm (20 trained thetas)")
    figure, axis = plt.subplots(figsize=(7.5, 4))
    for row, (greedy_mean, learned_mean) in enumerate(ratios.values()):
        axis.plot([greedy_mean, learned_mean], [row, row], color="#c4c4c4", linewidth=2, zorder=1)
        axis.scatter(greedy_mean, row, s=75, color=ORANGE, edgecolor="white", linewidth=1.5,
                     zorder=2, label="greedy" if row == 0 else None)
        axis.scatter(learned_mean, row, s=75, color=BLUE, edgecolor="white", linewidth=1.5,
                     zorder=3, label="learned heuristic" if row == 0 else None)
        axis.text(1.03, row, f"{greedy_mean:.3f} → {learned_mean:.3f}", va="center", fontsize=9)
    axis.set_yticks(range(len(ratios)), [name[3:] for name in ratios], color=INK)
    axis.invert_yaxis()
    axis.set_xlim(0.45, 1.02)
    axis.grid(axis="y", visible=False)
    axis.set_xlabel("mean value / optimal value (100 unseen instances per set, 20 trained parameters)")
    axis.legend(loc="upper center", bbox_to_anchor=(0.5, -0.16), ncol=2, fontsize=9)
    axis.set_title("Large gains where greedy fails, small losses elsewhere")
    save(figure, "generalization.png")


def main():
    text = Path("results.txt").read_text(encoding="utf-8", errors="replace")
    theta = read_final_theta(text)
    draw_knapsacks(theta)
    draw_greedy_ratio()
    draw_policy(theta)
    draw_convergence()
    draw_generalization(text)


if __name__ == "__main__":
    main()
