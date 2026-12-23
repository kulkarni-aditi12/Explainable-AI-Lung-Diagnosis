import os
import json
import numpy as np
import tensorflow as tf

from tensorflow.keras import layers, Model
from tensorflow.keras.applications import DenseNet121, EfficientNetB0
from tensorflow.keras.preprocessing.image import ImageDataGenerator
from sklearn.metrics import (
    accuracy_score,
    precision_score,
    recall_score,
    f1_score,
    classification_report,
    confusion_matrix
)

# ================================================================
# CONFIGURATION
# ================================================================

DATA_PATH = r"data\COVID-19_Radiography_Dataset\COVID-19_Radiography_Dataset"

MODEL_PATH = r"models\lungai_hybrid_attention_best.keras"

OUTPUT_DIR = r"outputs\branch_attention"
os.makedirs(OUTPUT_DIR, exist_ok=True)

IMG_SIZE = (224, 224)
BATCH_SIZE = 32

VALIDATION_SPLIT = 0.20

CLASS_NAMES = [
    "COVID",
    "Lung_Opacity",
    "Normal",
    "Viral Pneumonia"
]

# ================================================================
# BUILD EXACT BRANCH ATTENTION ARCHITECTURE
# ================================================================

print("=" * 70)
print("BUILDING BRANCH ATTENTION MODEL")
print("=" * 70)

inputs = layers.Input(
    shape=(224, 224, 3),
    name="chest_xray_input"
)

# ------------------------------------------------
# DenseNet121
# ------------------------------------------------

densenet = DenseNet121(
    weights=None,
    include_top=False,
    input_shape=(224, 224, 3)
)

densenet.trainable = False

densenet_input = layers.Rescaling(
    scale=1.0 / 127.5,
    offset=-1,
    name="densenet_preprocessing"
)(inputs)

densenet_features = densenet(
    densenet_input,
    training=False
)

densenet_gap = layers.GlobalAveragePooling2D(
    name="densenet_gap"
)(densenet_features)

densenet_projection = layers.Dense(
    512,
    activation="relu",
    name="densenet_projection"
)(densenet_gap)

densenet_projection = layers.BatchNormalization(
    name="densenet_projection_bn"
)(densenet_projection)

# ------------------------------------------------
# EfficientNetB0
# ------------------------------------------------

efficientnet = EfficientNetB0(
    weights=None,
    include_top=False,
    input_shape=(224, 224, 3)
)

efficientnet.trainable = False

efficientnet_input = layers.Activation(
    "linear",
    name="efficientnet_preprocessing"
)(inputs)

efficientnet_features = efficientnet(
    efficientnet_input,
    training=False
)

efficientnet_gap = layers.GlobalAveragePooling2D(
    name="efficientnet_gap"
)(efficientnet_features)

efficientnet_projection = layers.Dense(
    512,
    activation="relu",
    name="efficientnet_projection"
)(efficientnet_gap)

efficientnet_projection = layers.BatchNormalization(
    name="efficientnet_projection_bn"
)(efficientnet_projection)

# ================================================================
# BRANCH STACK
# ================================================================

branch_features = layers.Lambda(
    lambda tensors: tf.stack(
        tensors,
        axis=1
    ),
    output_shape=(2, 512),
    name="branch_stack"
)([
    densenet_projection,
    efficientnet_projection
])

# ================================================================
# BRANCH SCORES
# ================================================================

branch_scores = layers.Dense(
    1,
    name="branch_scores"
)(branch_features)

# ================================================================
# BRANCH ATTENTION WEIGHTS
# ================================================================

branch_weights = layers.Softmax(
    axis=1,
    name="branch_attention_weights"
)(branch_scores)

# ================================================================
# APPLY ATTENTION
# ================================================================

weighted_branch_features = layers.Multiply(
    name="weighted_branch_features"
)([
    branch_features,
    branch_weights
])

# ================================================================
# FINAL FEATURE FUSION
# ================================================================

fused_features = layers.Lambda(
    lambda x: tf.reduce_sum(
        x,
        axis=1
    ),
    output_shape=(512,),
    name="learned_feature_fusion"
)(weighted_branch_features)

# ================================================================
# CLASSIFICATION HEAD
# ================================================================

fusion_bn = layers.BatchNormalization(
    name="fusion_batch_normalization"
)(fused_features)

fusion_dense_512 = layers.Dense(
    512,
    activation="relu",
    name="fusion_dense_512"
)(fusion_bn)

fusion_dropout_40 = layers.Dropout(
    0.40,
    name="fusion_dropout_40"
)(fusion_dense_512)

fusion_dense_256 = layers.Dense(
    256,
    activation="relu",
    name="fusion_dense_256"
)(fusion_dropout_40)

fusion_dropout_30 = layers.Dropout(
    0.30,
    name="fusion_dropout_30"
)(fusion_dense_256)

outputs = layers.Dense(
    4,
    activation="softmax",
    name="hybrid_prediction"
)(fusion_dropout_30)

# ================================================================
# CREATE MODEL
# ================================================================

model = Model(
    inputs=inputs,
    outputs=outputs,
    name="LungAI_Hybrid_Attention"
)

print("\nModel architecture rebuilt successfully.")

# ================================================================
# LOAD EXISTING WEIGHTS
# ================================================================

print("\nLoading weights from:")
print(MODEL_PATH)

model.load_weights(MODEL_PATH)

print("Weights loaded successfully.")

# ================================================================
# VALIDATION DATA
# ================================================================

print("\n" + "=" * 70)
print("LOADING VALIDATION DATA")
print("=" * 70)

validation_datagen = ImageDataGenerator(
    validation_split=VALIDATION_SPLIT
)

validation_generator = validation_datagen.flow_from_directory(
    DATA_PATH,

    target_size=IMG_SIZE,

    batch_size=BATCH_SIZE,

    class_mode="categorical",

    classes=CLASS_NAMES,

    subset="validation",

    shuffle=False,

    seed=42
)

print("\nValidation images:", validation_generator.samples)

print("\nClass indices:")
print(validation_generator.class_indices)

# ================================================================
# PREDICTIONS
# ================================================================

print("\n" + "=" * 70)
print("GENERATING PREDICTIONS")
print("=" * 70)

validation_generator.reset()

pred_probs = model.predict(
    validation_generator,
    verbose=1
)

y_true = validation_generator.classes

y_pred = np.argmax(
    pred_probs,
    axis=1
)

# ================================================================
# METRICS
# ================================================================

accuracy = accuracy_score(
    y_true,
    y_pred
)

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

# ================================================================
# RESULTS
# ================================================================

print("\n" + "=" * 70)
print("BRANCH ATTENTION RESULTS")
print("=" * 70)

print(f"\nAccuracy        : {accuracy * 100:.2f}%")
print(f"Macro Precision : {macro_precision * 100:.2f}%")
print(f"Macro Recall    : {macro_recall * 100:.2f}%")
print(f"Macro F1        : {macro_f1 * 100:.2f}%")

# ================================================================
# CLASSIFICATION REPORT
# ================================================================

report = classification_report(
    y_true,
    y_pred,
    target_names=CLASS_NAMES,
    digits=4,
    zero_division=0
)

print("\nClassification Report:")
print(report)

# ================================================================
# CONFUSION MATRIX
# ================================================================

cm = confusion_matrix(
    y_true,
    y_pred
)

print("\nConfusion Matrix:")
print(cm)

# ================================================================
# SAVE METRICS
# ================================================================

metrics = {
    "model": "Hybrid + Branch Attention",
    "accuracy": accuracy * 100,
    "macro_precision": macro_precision * 100,
    "macro_recall": macro_recall * 100,
    "macro_f1": macro_f1 * 100
}

with open(
    os.path.join(
        OUTPUT_DIR,
        "branch_attention_metrics.json"
    ),
    "w"
) as f:

    json.dump(
        metrics,
        f,
        indent=4
    )

# ================================================================
# SAVE CLASSIFICATION REPORT
# ================================================================

with open(
    os.path.join(
        OUTPUT_DIR,
        "branch_attention_classification_report.txt"
    ),
    "w"
) as f:

    f.write(report)

# ================================================================
# SAVE CONFUSION MATRIX
# ================================================================

np.savetxt(
    os.path.join(
        OUTPUT_DIR,
        "branch_attention_confusion_matrix.csv"
    ),
    cm,
    delimiter=",",
    fmt="%d"
)

# ================================================================
# SAVE PREDICTIONS
# ================================================================

np.savetxt(
    os.path.join(
        OUTPUT_DIR,
        "branch_attention_predictions.csv"
    ),
    np.column_stack(
        (y_true, y_pred)
    ),
    delimiter=",",
    fmt="%d",
    header="true_class,predicted_class",
    comments=""
)

# ================================================================
# COMPLETE
# ================================================================

print("\n" + "=" * 70)
print("RESULTS SAVED")
print("=" * 70)

print("\nOutput directory:")
print(OUTPUT_DIR)

print("\nFiles:")
print("branch_attention_metrics.json")
print("branch_attention_classification_report.txt")
print("branch_attention_confusion_matrix.csv")
print("branch_attention_predictions.csv")

print("\nDone.")