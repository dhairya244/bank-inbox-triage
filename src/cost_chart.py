import json
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt


# Cost chart: cost per 1,000 messages for the three systems, on every data set.
# It only reads the JSON files that client/accept.py already wrote, so it never
# scores anything itself (and never touches the frozen test).
#
#   python src/cost_chart.py      ->  results/cost_chart.png

ROOT = Path(__file__).resolve().parent.parent
LIMIT = 12000  # client's limit, Rs per 1,000 messages

SYSTEMS = ["Keyword router", "TF-IDF + LR", "Word2Vec + BiLSTM"]

# where accept.py saved each result
FILES = {
    "Validation": [
        "results/val/keyword.json",
        "results/val/baseline.json",
        "results/val/neural.json",
    ],
    "Frozen test": [
        "results/final/keyword.json",
        "results/final/baseline.json",
        "results/final/neural.json",
    ],
    "Field A": [
        "results/field/a_keyword.json",
        "results/field/a_baseline.json",
        "results/field/a_neural.json",
    ],
    "Field B": [
        "results/field/b_keyword.json",
        "results/field/b_baseline.json",
        "results/field/b_w2v_lstm.json",
    ],
}


def read_cost(path):
    path = ROOT / path
    if not path.exists():
        return None
    return json.loads(path.read_text(encoding="utf-8"))["cost"]


# 1. Collect the numbers
table = {
    data_set: [read_cost(p) for p in paths]
    for data_set, paths in FILES.items()
}

print(f"{'':14}" + "".join(f"{s:>20}" for s in SYSTEMS))
for data_set, costs in table.items():
    cells = ["missing" if c is None else f"Rs {c:,.0f}" for c in costs]
    print(f"{data_set:14}" + "".join(f"{c:>20}" for c in cells))


# 2. Grouped bars, one group per data set
fig, ax = plt.subplots(figsize=(10, 5))
width = 0.26
colours = ["#9e9e9e", "#4c78a8", "#e45756"]

for i, system in enumerate(SYSTEMS):
    for j, (data_set, costs) in enumerate(table.items()):
        cost = costs[i]
        x = j + (i - 1) * width
        if cost is None:
            ax.text(x, 1500, "no report", ha="center", rotation=90, fontsize=8, color="grey")
            continue
        ax.bar(x, cost, width, color=colours[i], label=system if j == 0 else None)
        ax.text(x, cost * 1.08, f"{cost / 1000:.1f}k", ha="center", fontsize=8)

ax.axhline(LIMIT, color="black", linestyle="--", linewidth=1)
ax.text(len(table) - 0.5, LIMIT * 1.1, "client limit Rs 12,000", ha="right", fontsize=9)

# log scale, otherwise the keyword router hides everything else
ax.set_yscale("log")
ax.set_ylim(1000, 400000)
ax.set_xticks(range(len(table)))
ax.set_xticklabels(table.keys())
ax.set_ylabel("Cost per 1,000 messages (Rs, log scale)")
ax.set_title("What each system costs the bank")
ax.legend(loc="upper left")

out = ROOT / "results" / "cost_chart.png"
fig.tight_layout()
fig.savefig(out, dpi=120)
print(f"saved {out.relative_to(ROOT)}")
