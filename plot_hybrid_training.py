import pandas as pd
import matplotlib.pyplot as plt
import os

# ============================================
# LOAD TRAINING HISTORY
# ============================================

CSV_PATH = "outputs/lungai_hybrid_training.csv"
OUTPUT_DIR = "outputs"

os.makedirs(OUTPUT_DIR, exist_ok=True)

df = pd.read_csv(CSV_PATH)

# Epoch numbers
epochs = df["epoch"] + 1

# ============================================
# ACCURACY GRAPH
# ============================================

plt.figure(figsize=(8, 5))

plt.plot(
    epochs,
    df["accuracy"] * 100,
    marker="o",
    label="Training Accuracy"
)

plt.plot(
    epochs,
    df["val_accuracy"] * 100,
    marker="o",
    label="Validation Accuracy"
)

plt.xlabel("Epoch")
plt.ylabel("Accuracy (%)")
plt.title("Hybrid Model Training and Validation Accuracy")
plt.xticks(epochs)
plt.legend()
plt.grid(True, alpha=0.3)

plt.tight_layout()

plt.savefig(
    "outputs/hybrid_training_accuracy.png",
    dpi=300
)

plt.close()

# ============================================
# LOSS GRAPH
# ============================================

plt.figure(figsize=(8, 5))

plt.plot(
    epochs,
    df["loss"],
    marker="o",
    label="Training Loss"
)

plt.plot(
    epochs,
    df["val_loss"],
    marker="o",
    label="Validation Loss"
)

plt.xlabel("Epoch")
plt.ylabel("Loss")
plt.title("Hybrid Model Training and Validation Loss")
plt.xticks(epochs)
plt.legend()
plt.grid(True, alpha=0.3)

plt.tight_layout()

plt.savefig(
    "outputs/hybrid_training_loss.png",
    dpi=300
)

plt.close()

print("\nGraphs generated successfully!")

print("\nSaved:")
print("outputs/hybrid_training_accuracy.png")
print("outputs/hybrid_training_loss.png")