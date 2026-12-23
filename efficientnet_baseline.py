import os
import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns

import tensorflow as tf
from tensorflow.keras.models import Model
from tensorflow.keras.layers import Dense, Dropout, GlobalAveragePooling2D
from tensorflow.keras.applications import EfficientNetB0
from tensorflow.keras.preprocessing.image import ImageDataGenerator

from sklearn.metrics import (
    classification_report,
    confusion_matrix,
    accuracy_score
)

# ============================================================
# SETTINGS
# ============================================================

DATA_PATH = r"data\COVID-19_Radiography_Dataset\COVID-19_Radiography_Dataset"

MODEL_PATH = r"models\efficientnetb0_baseline.keras"

OUTPUT_DIR = "outputs"
os.makedirs(OUTPUT_DIR, exist_ok=True)

IMG_SIZE = 224
BATCH_SIZE = 32
EPOCHS = 15

CLASS_NAMES = [
    "COVID",
    "Lung_Opacity",
    "Normal",
    "Viral Pneumonia"
]

# ============================================================
# GPU / CPU SETTINGS
# ============================================================

print("\nTensorFlow version:", tf.__version__)

gpus = tf.config.list_physical_devices("GPU")

if gpus:
    print("GPU detected:", gpus)
else:
    print("Running on CPU.")

# ============================================================
# DATA
# ============================================================

print("\nLoading dataset...")

datagen = ImageDataGenerator(
    validation_split=0.2
)

train_data = datagen.flow_from_directory(
    DATA_PATH,
    target_size=(IMG_SIZE, IMG_SIZE),
    batch_size=BATCH_SIZE,
    class_mode="categorical",
    classes=CLASS_NAMES,
    subset="training",
    shuffle=True,
    seed=42
)

val_data = datagen.flow_from_directory(
    DATA_PATH,
    target_size=(IMG_SIZE, IMG_SIZE),
    batch_size=BATCH_SIZE,
    class_mode="categorical",
    classes=CLASS_NAMES,
    subset="validation",
    shuffle=False,
    seed=42
)

print("\nClass indices:")
print(train_data.class_indices)

print("\nTraining images:", train_data.samples)
print("Validation images:", val_data.samples)

# ============================================================
# BUILD EFFICIENTNETB0
# ============================================================

print("\nBuilding EfficientNetB0...")

base_model = EfficientNetB0(
    weights="imagenet",
    include_top=False,
    input_shape=(224, 224, 3)
)

# Freeze pretrained backbone initially
base_model.trainable = False

x = base_model.output

x = GlobalAveragePooling2D(name="efficientnet_gap")(x)

x = Dense(
    512,
    activation="relu",
    name="efficientnet_dense_512"
)(x)

x = Dropout(
    0.4,
    name="efficientnet_dropout_40"
)(x)

x = Dense(
    256,
    activation="relu",
    name="efficientnet_dense_256"
)(x)

x = Dropout(
    0.3,
    name="efficientnet_dropout_30"
)(x)

output = Dense(
    4,
    activation="softmax",
    name="efficientnet_prediction"
)(x)

model = Model(
    inputs=base_model.input,
    outputs=output,
    name="EfficientNetB0_Baseline"
)

model.summary()

# ============================================================
# COMPILE
# ============================================================

model.compile(
    optimizer=tf.keras.optimizers.Adam(
        learning_rate=0.001
    ),
    loss="categorical_crossentropy",
    metrics=["accuracy"]
)

# ============================================================
# CALLBACKS
# ============================================================

callbacks = [
    tf.keras.callbacks.ModelCheckpoint(
        MODEL_PATH,
        monitor="val_accuracy",
        save_best_only=True,
        mode="max",
        verbose=1
    ),

    tf.keras.callbacks.EarlyStopping(
        monitor="val_accuracy",
        patience=4,
        mode="max",
        restore_best_weights=True,
        verbose=1
    ),

    tf.keras.callbacks.ReduceLROnPlateau(
        monitor="val_loss",
        factor=0.5,
        patience=2,
        verbose=1
    )
]

# ============================================================
# TRAIN
# ============================================================

print("\nStarting EfficientNetB0 training...\n")

history = model.fit(
    train_data,
    validation_data=val_data,
    epochs=EPOCHS,
    callbacks=callbacks
)

# ============================================================
# LOAD BEST MODEL
# ============================================================

print("\nLoading best EfficientNetB0 model...")

model = tf.keras.models.load_model(MODEL_PATH)

# ============================================================
# EVALUATION
# ============================================================

print("\nEvaluating EfficientNetB0...")

val_data.reset()

predictions = model.predict(
    val_data,
    verbose=1
)

y_pred = np.argmax(predictions, axis=1)

y_true = val_data.classes

# ============================================================
# ACCURACY
# ============================================================

accuracy = accuracy_score(
    y_true,
    y_pred
)

print("\n======================================")
print("EFFICIENTNETB0 RESULTS")
print("======================================")

print(
    f"\nAccuracy: {accuracy * 100:.2f}%"
)

# ============================================================
# CLASSIFICATION REPORT
# ============================================================

report = classification_report(
    y_true,
    y_pred,
    target_names=CLASS_NAMES,
    digits=4
)

print("\nClassification Report:\n")
print(report)

report_path = os.path.join(
    OUTPUT_DIR,
    "efficientnet_classification_report.txt"
)

with open(report_path, "w") as f:
    f.write("EfficientNetB0 Classification Report\n\n")
    f.write(report)

# ============================================================
# CONFUSION MATRIX
# ============================================================

cm = confusion_matrix(
    y_true,
    y_pred
)

print("\nConfusion Matrix:\n")
print(cm)

plt.figure(figsize=(8, 6))

sns.heatmap(
    cm,
    annot=True,
    fmt="d",
    xticklabels=CLASS_NAMES,
    yticklabels=CLASS_NAMES
)

plt.xlabel("Predicted")
plt.ylabel("Actual")
plt.title("EfficientNetB0 Confusion Matrix")

plt.tight_layout()

plt.savefig(
    os.path.join(
        OUTPUT_DIR,
        "efficientnet_confusion_matrix.png"
    ),
    dpi=300
)

plt.close()

# ============================================================
# EXTRACT MACRO METRICS
# ============================================================

report_dict = classification_report(
    y_true,
    y_pred,
    target_names=CLASS_NAMES,
    output_dict=True
)

macro_precision = report_dict["macro avg"]["precision"]
macro_recall = report_dict["macro avg"]["recall"]
macro_f1 = report_dict["macro avg"]["f1-score"]

weighted_precision = report_dict["weighted avg"]["precision"]
weighted_recall = report_dict["weighted avg"]["recall"]
weighted_f1 = report_dict["weighted avg"]["f1-score"]

print("\n======================================")
print("MACRO AVERAGE METRICS")
print("======================================")

print(
    f"Precision : {macro_precision * 100:.2f}%"
)

print(
    f"Recall    : {macro_recall * 100:.2f}%"
)

print(
    f"F1-score  : {macro_f1 * 100:.2f}%"
)

# ============================================================
# SAVE METRICS
# ============================================================

metrics_path = os.path.join(
    OUTPUT_DIR,
    "efficientnet_metrics.txt"
)

with open(metrics_path, "w") as f:

    f.write("EfficientNetB0 Baseline Results\n")
    f.write("===============================\n\n")

    f.write(
        f"Accuracy: {accuracy * 100:.2f}%\n"
    )

    f.write(
        f"Macro Precision: {macro_precision * 100:.2f}%\n"
    )

    f.write(
        f"Macro Recall: {macro_recall * 100:.2f}%\n"
    )

    f.write(
        f"Macro F1-score: {macro_f1 * 100:.2f}%\n"
    )

    f.write("\nWeighted Metrics\n")
    f.write(
        f"Precision: {weighted_precision * 100:.2f}%\n"
    )

    f.write(
        f"Recall: {weighted_recall * 100:.2f}%\n"
    )

    f.write(
        f"F1-score: {weighted_f1 * 100:.2f}%\n"
    )

print("\nResults saved to:")
print(report_path)
print(metrics_path)

print("\nEfficientNetB0 evaluation completed.")