import os
import json
import numpy as np
import tensorflow as tf

from tensorflow.keras.preprocessing.image import ImageDataGenerator
from sklearn.metrics import (
    classification_report,
    confusion_matrix,
    accuracy_score,
    precision_score,
    recall_score,
    f1_score
)

# ============================================================
# CONFIGURATION
# ============================================================

DATA_PATH = r"data\COVID-19_Radiography_Dataset\COVID-19_Radiography_Dataset"

MODEL_PATH = r"models\lungai_hybrid_channel_attention_best.keras"

OUTPUT_DIR = "outputs"
os.makedirs(OUTPUT_DIR, exist_ok=True)

IMG_SIZE = (224, 224)
BATCH_SIZE = 32
SEED = 42

CLASS_NAMES = [
    "COVID",
    "Lung_Opacity",
    "Normal",
    "Viral Pneumonia"
]

# ============================================================
# LOAD MODEL
# ============================================================

print("\nLoading Channel Attention model...")

model = tf.keras.models.load_model(
    MODEL_PATH,
    compile=False
)

print("Model loaded successfully.")

# ============================================================
# VALIDATION DATA
# ============================================================

val_datagen = ImageDataGenerator(
    preprocessing_function=None,
    validation_split=0.20
)

val_data = val_datagen.flow_from_directory(
    DATA_PATH,
    target_size=IMG_SIZE,
    batch_size=BATCH_SIZE,
    classes=CLASS_NAMES,
    class_mode="categorical",
    subset="validation",
    shuffle=False,
    seed=SEED
)

print("\nClass indices:")
print(val_data.class_indices)

print("\nValidation images:", val_data.samples)

# ============================================================
# PREDICTION
# ============================================================

print("\nGenerating predictions...")

predictions = model.predict(
    val_data,
    verbose=1
)

y_pred = np.argmax(predictions, axis=1)
y_true = val_data.classes

# ============================================================
# METRICS
# ============================================================

accuracy = accuracy_score(y_true, y_pred)

macro_precision = precision_score(
    y_true,
    y_pred,
    average="macro",
    zero_division=0
)

macro_recall = recall_score(
    y_true,
    y_pred,
    average="macro",
    zero_division=0
)

macro_f1 = f1_score(
    y_true,
    y_pred,
    average="macro",
    zero_division=0
)

print("\n" + "=" * 70)
print("HYBRID + CHANNEL ATTENTION RESULTS")
print("=" * 70)

print(f"Accuracy          : {accuracy * 100:.2f}%")
print(f"Macro Precision   : {macro_precision * 100:.2f}%")
print(f"Macro Recall      : {macro_recall * 100:.2f}%")
print(f"Macro F1-Score    : {macro_f1 * 100:.2f}%")

# ============================================================
# CLASSIFICATION REPORT
# ============================================================

report = classification_report(
    y_true,
    y_pred,
    target_names=CLASS_NAMES,
    digits=4,
    zero_division=0
)

print("\nCLASSIFICATION REPORT")
print("=" * 70)
print(report)

# Save report
report_path = os.path.join(
    OUTPUT_DIR,
    "hybrid_channel_attention_classification_report.txt"
)

with open(report_path, "w") as f:
    f.write("HYBRID + CHANNEL ATTENTION\n")
    f.write("=" * 70 + "\n\n")
    f.write(f"Accuracy: {accuracy * 100:.2f}%\n")
    f.write(f"Macro Precision: {macro_precision * 100:.2f}%\n")
    f.write(f"Macro Recall: {macro_recall * 100:.2f}%\n")
    f.write(f"Macro F1-Score: {macro_f1 * 100:.2f}%\n\n")
    f.write(report)

# ============================================================
# CONFUSION MATRIX
# ============================================================

cm = confusion_matrix(
    y_true,
    y_pred
)

print("\nCONFUSION MATRIX")
print("=" * 70)
print(cm)

cm_path = os.path.join(
    OUTPUT_DIR,
    "hybrid_channel_attention_confusion_matrix.csv"
)

np.savetxt(
    cm_path,
    cm,
    delimiter=",",
    fmt="%d"
)

# ============================================================
# SAVE PREDICTIONS
# ============================================================

pred_path = os.path.join(
    OUTPUT_DIR,
    "hybrid_channel_attention_predictions.csv"
)

with open(pred_path, "w") as f:
    f.write("true_class,predicted_class,predicted_confidence\n")

    for i in range(len(y_true)):
        true_class = CLASS_NAMES[y_true[i]]
        predicted_class = CLASS_NAMES[y_pred[i]]
        confidence = predictions[i][y_pred[i]]

        f.write(
            f"{true_class},{predicted_class},{confidence:.6f}\n"
        )

# ============================================================
# SAVE SUMMARY CSV
# ============================================================

summary_path = os.path.join(
    OUTPUT_DIR,
    "hybrid_channel_attention_metrics.csv"
)

with open(summary_path, "w") as f:
    f.write("Model,Accuracy,Macro Precision,Macro Recall,Macro F1\n")
    f.write(
        f"Hybrid + Channel Attention,"
        f"{accuracy * 100:.2f},"
        f"{macro_precision * 100:.2f},"
        f"{macro_recall * 100:.2f},"
        f"{macro_f1 * 100:.2f}\n"
    )

print("\n" + "=" * 70)
print("FILES SAVED")
print("=" * 70)

print(report_path)
print(cm_path)
print(pred_path)
print(summary_path)

print("\nEvaluation complete.")