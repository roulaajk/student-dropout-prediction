"""
Plot the accuracy-recall trade-off across rebalancing methods.

Each method is one point. Methods toward the top-right would be strictly
better; the fact that none exist there is the finding.
"""

import matplotlib
matplotlib.use("Agg")

import matplotlib.pyplot as plt
import pandas as pd

RESULTS = "outputs/rebalancing_comparison.csv"
FIGURE = "outputs/figures/accuracy_recall_tradeoff.png"


def main():
    df = pd.read_csv(RESULTS, index_col="Method")

    fig, ax = plt.subplots(figsize=(8, 6))

    ax.scatter(df["Accuracy"], df["Recall"], s=110,
               color="#1f4e79", zorder=3)

    for name, row in df.iterrows():
        ax.annotate(name,
                    (row["Accuracy"], row["Recall"]),
                    xytext=(8, 4), textcoords="offset points",
                    fontsize=9)

    ax.set_xlabel("Accuracy (overall)")
    ax.set_ylabel("Recall (dropout class)")
    ax.set_title("Higher accuracy does not mean finding more at-risk students")
    ax.grid(alpha=0.3, zorder=0)

    fig.tight_layout()
    fig.savefig(FIGURE, dpi=150)
    print(f"Saved {FIGURE}")


if __name__ == "__main__":
    main()
