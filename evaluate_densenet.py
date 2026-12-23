import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns

from tensorflow.keras.models import load_model
from tensorflow.keras.preprocessing.image import ImageDataGenerator
from tensorflow.keras.applications.densenet import preprocess_input

from sklearn.metrics import (
    confusion_matrix,
    classification_report,
    accuracy_score
)


# ============================================================
# CONFIGURATION
# ============================================================

MODEL_PATH = "models/densenet_v2_best.keras"

DATA_PATH = (
    r"data\COVID-19_Radiography_Dataset"
    r"\COVID-19_Radiography_Dataset"
)

IMG_SIZE = 224
BATCH_SIZE = 32

CLASS_NAMES = [
    "COVID",
    "Lung_Opacity",
    "Normal",
    "Viral Pneumonia"
]


# ============================================================
# LOAD MODEL
# ============================================================

print("\nLoading DenseNet121 model...")

model = load_model(MODEL_PATH)

print("Model loaded successfully.")


# ============================================================
# VALIDATION DATASET
# ============================================================

val_datagen = ImageDataGenerator(
    preprocessing_function=preprocess_input,
    validation_split=0.2
)

val_data = val_datagen.flow_from_directory(
    DATA_PATH,
    target_size=(IMG_SIZE, IMG_SIZE),
    batch_size=BATCH_SIZE,
    subset="validation",
    class_mode="categorical",
    classes=CLASS_NAMES,
    shuffle=False,
    seed=42
)


# ============================================================
# CLASS MAPPING
# ============================================================

print("\nClass Mapping:")

for class_name, index in val_data.class_indices.items():
    print(f"{index} -> {class_name}")


# ============================================================
# GENERATE PREDICTIONS
# ============================================================

print("\nGenerating predictions...")

y_pred = model.predict(
    val_data,
    verbose=1
)

y_pred_classes = np.argmax(
    y_pred,
    axis=1
)

y_true = val_data.classes


# ============================================================
# ACCURACY
# ============================================================

accuracy = accuracy_score(
    y_true,
    y_pred_classes
)

print("\n========================================")
print("MODEL PERFORMANCE")
print("========================================")

print(
    f"\nValidation Accuracy: "
    f"{accuracy * 100:.2f}%"
)


# ============================================================
# CLASSIFICATION REPORT
# ============================================================

print("\n========================================")
print("CLASSIFICATION REPORT")
print("========================================\n")

print(
    classification_report(
        y_true,
        y_pred_classes,
        target_names=CLASS_NAMES,
        digits=4
    )
)


# ============================================================
# CONFUSION MATRIX
# ============================================================

cm = confusion_matrix(
    y_true,
    y_pred_classes
)

print("\n========================================")
print("CONFUSION MATRIX")
print("========================================\n")

print(cm)


# ============================================================
# PLOT CONFUSION MATRIX
# ============================================================

plt.figure(
    figsize=(8, 6)
)

sns.heatmap(
    cm,
    annot=True,
    fmt="d",
    cmap="Blues",
    xticklabels=CLASS_NAMES,
    yticklabels=CLASS_NAMES
)

plt.xlabel("Predicted Label")
plt.ylabel("True Label")
plt.title("DenseNet121 Confusion Matrix")

plt.tight_layout()

plt.show()