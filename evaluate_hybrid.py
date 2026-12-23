import os
import json
import numpy as np
import tensorflow as tf

from tensorflow.keras.models import load_model
from tensorflow.keras.preprocessing.image import ImageDataGenerator
from sklearn.metrics import classification_report, confusion_matrix
import matplotlib.pyplot as plt


# ============================================================
# LungAI - Hybrid Model Evaluation
# ============================================================

print("=" * 70)
print("LungAI - HYBRID MODEL EVALUATION")
print("=" * 70)


# ============================================================
# PATHS
# ============================================================

MODEL_PATH = r"models\lungai_hybrid_final_best.keras"

DATA_PATH = r"data\COVID-19_Radiography_Dataset\COVID-19_Radiography_Dataset"

CLASS_INDEX_PATH = r"models\class_indices_lungai_hybrid.json"


# ============================================================
# CHECK PATHS
# ============================================================

if not os.path.exists(MODEL_PATH):
    print("\nERROR: Model not found:")
    print(MODEL_PATH)
    exit()

if not os.path.exists(DATA_PATH):
    print("\nERROR: Dataset not found:")
    print(DATA_PATH)
    exit()


# ============================================================
# LOAD MODEL
# ============================================================

print("\nLoading best Hybrid model...")

model = load_model(MODEL_PATH)

print("Saved model loaded successfully.")


# ============================================================
# CLASS INDICES
# ============================================================

if os.path.exists(CLASS_INDEX_PATH):

    with open(CLASS_INDEX_PATH, "r") as f:
        class_indices = json.load(f)

else:

    class_indices = {
        "COVID": 0,
        "Lung_Opacity": 1,
        "Normal": 2,
        "Viral Pneumonia": 3
    }

class_names = [
    name
    for name, index in sorted(
        class_indices.items(),
        key=lambda x: x[1]
    )
]

print("\nClass indices:")
print(class_indices)


# ============================================================
# VALIDATION GENERATOR
#
# IMPORTANT:
# This MUST match train_hybrid_final.py
# ============================================================

print("\n" + "=" * 70)
print("PREPARING VALIDATION DATA")
print("=" * 70)


validation_datagen = ImageDataGenerator(
    validation_split=0.20
)


validation_generator = validation_datagen.flow_from_directory(
    DATA_PATH,
    target_size=(224, 224),
    batch_size=32,
    class_mode="categorical",
    subset="validation",
    shuffle=False
)


print("\nValidation images:", validation_generator.samples)

print("\nGenerator class indices:")
print(validation_generator.class_indices)


# ============================================================
# EVALUATE MODEL
# ============================================================

print("\n" + "=" * 70)
print("MODEL EVALUATION")
print("=" * 70)


results = model.evaluate(
    validation_generator,
    verbose=1
)

print("\nEvaluation results:")

for metric_name, value in zip(model.metrics_names, results):
    print(f"{metric_name}: {value:.4f}")


# ============================================================
# GENERATE PREDICTIONS
# ============================================================

print("\n" + "=" * 70)
print("GENERATING PREDICTIONS")
print("=" * 70)


validation_generator.reset()

predictions = model.predict(
    validation_generator,
    verbose=1
)

y_pred = np.argmax(predictions, axis=1)

y_true = validation_generator.classes


# ============================================================
# CLASSIFICATION REPORT
# ============================================================

print("\n" + "=" * 70)
print("CLASSIFICATION REPORT")
print("=" * 70)


report = classification_report(
    y_true,
    y_pred,
    target_names=class_names,
    digits=4
)

print(report)


# ============================================================
# CONFUSION MATRIX
# ============================================================

print("=" * 70)
print("CONFUSION MATRIX")
print("=" * 70)


cm = confusion_matrix(
    y_true,
    y_pred
)

print("\n", cm)


# ============================================================
# PER-CLASS ACCURACY
# ============================================================

print("\n" + "=" * 70)
print("PER-CLASS ACCURACY")
print("=" * 70)


for i, class_name in enumerate(class_names):

    total = cm[i].sum()

    if total > 0:
        accuracy = cm[i, i] / total
    else:
        accuracy = 0

    print(
        f"{class_name:20s}: "
        f"{accuracy * 100:.2f}%"
    )


# ============================================================
# SAVE CONFUSION MATRIX
# ============================================================

os.makedirs("outputs", exist_ok=True)


plt.figure(figsize=(8, 6))

plt.imshow(cm)

plt.title("LungAI Hybrid Model - Confusion Matrix")

plt.xlabel("Predicted Label")
plt.ylabel("True Label")

plt.xticks(
    range(len(class_names)),
    class_names,
    rotation=45,
    ha="right"
)

plt.yticks(
    range(len(class_names)),
    class_names
)


for i in range(len(class_names)):

    for j in range(len(class_names)):

        plt.text(
            j,
            i,
            cm[i, j],
            ha="center",
            va="center"
        )


plt.tight_layout()

cm_path = r"outputs\hybrid_confusion_matrix.png"

plt.savefig(
    cm_path,
    dpi=300
)

plt.close()


print("\nConfusion matrix saved to:")
print(cm_path)


# ============================================================
# COMPLETE
# ============================================================

print("\n" + "=" * 70)
print("HYBRID MODEL EVALUATION COMPLETE")
print("=" * 70)

print("\nModel:")
print(MODEL_PATH)

print("\nValidation images:")
print(validation_generator.samples)

print("\nNext step:")
print("Compare Hybrid model against DenseNet121 baseline.")

print("=" * 70)