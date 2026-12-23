import matplotlib.pyplot as plt
import numpy as np
import os

os.makedirs("outputs", exist_ok=True)

models = ["DenseNet121", "EfficientNetB0", "Hybrid"]

accuracy = [87.52, 92.58, 88.92]

precision = [83.39, 92.69, 87.88]
recall = [90.61, 92.81, 89.58]
f1 = [86.27, 92.70, 88.63]


# ============================================================
# GRAPH 1: ACCURACY COMPARISON
# ============================================================

plt.figure(figsize=(9, 6))

bars = plt.bar(models, accuracy)

plt.title("Model Accuracy Comparison", fontsize=16)
plt.xlabel("Model", fontsize=12)
plt.ylabel("Accuracy (%)", fontsize=12)

plt.ylim(0, 100)

for bar, value in zip(bars, accuracy):
    plt.text(
        bar.get_x() + bar.get_width() / 2,
        value + 1,
        f"{value:.2f}%",
        ha="center",
        fontsize=11
    )

plt.grid(axis="y", alpha=0.3)
plt.tight_layout()

plt.savefig(
    "outputs/model_accuracy_comparison.png",
    dpi=300,
    bbox_inches="tight"
)

plt.show()


# ============================================================
# GRAPH 2: PRECISION, RECALL AND F1 COMPARISON
# ============================================================

x = np.arange(len(models))
width = 0.25

plt.figure(figsize=(10, 6))

bars1 = plt.bar(
    x - width,
    precision,
    width,
    label="Precision"
)

bars2 = plt.bar(
    x,
    recall,
    width,
    label="Recall"
)

bars3 = plt.bar(
    x + width,
    f1,
    width,
    label="F1-score"
)

plt.title(
    "Precision, Recall and F1-score Comparison",
    fontsize=16
)

plt.xlabel("Model", fontsize=12)
plt.ylabel("Score (%)", fontsize=12)

plt.xticks(x, models)

plt.ylim(0, 100)

for bars in [bars1, bars2, bars3]:
    for bar in bars:
        value = bar.get_height()

        plt.text(
            bar.get_x() + bar.get_width() / 2,
            value + 1,
            f"{value:.2f}",
            ha="center",
            fontsize=9
        )

plt.legend()

plt.grid(axis="y", alpha=0.3)

plt.tight_layout()

plt.savefig(
    "outputs/model_metrics_comparison.png",
    dpi=300,
    bbox_inches="tight"
)

plt.show()


print("\n======================================")
print("COMPARISON GRAPHS GENERATED")
print("======================================")

print("\nSaved files:")
print("outputs/model_accuracy_comparison.png")
print("outputs/model_metrics_comparison.png")