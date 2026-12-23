# ================================================================
# LungAI - ATTENTION HYBRID MODEL
# DenseNet121 + EfficientNetB0
# Learned Attention-Based Feature Fusion
# ================================================================

import os
import json
import numpy as np
import tensorflow as tf

from tensorflow.keras import layers, Model
from tensorflow.keras.applications import DenseNet121, EfficientNetB0
from tensorflow.keras.preprocessing.image import ImageDataGenerator
from tensorflow.keras.optimizers import Adam
from tensorflow.keras.callbacks import (
    ModelCheckpoint,
    EarlyStopping,
    ReduceLROnPlateau,
    CSVLogger
)
from sklearn.utils.class_weight import compute_class_weight


# ================================================================
# CONFIGURATION
# ================================================================

DATA_PATH = r"data\COVID-19_Radiography_Dataset\COVID-19_Radiography_Dataset"

MODEL_DIR = "models"
OUTPUT_DIR = "outputs"

os.makedirs(MODEL_DIR, exist_ok=True)
os.makedirs(OUTPUT_DIR, exist_ok=True)

IMG_SIZE = (224, 224)
BATCH_SIZE = 32

EPOCHS = 5

VALIDATION_SPLIT = 0.20
LEARNING_RATE = 1e-4

CLASS_NAMES = [
    "COVID",
    "Lung_Opacity",
    "Normal",
    "Viral Pneumonia"
]


# ================================================================
# NEW MODEL FILES
# Existing hybrid model will NOT be overwritten
# ================================================================

BEST_MODEL_PATH = os.path.join(
    MODEL_DIR,
    "lungai_hybrid_attention_best.keras"
)

FINAL_MODEL_PATH = os.path.join(
    MODEL_DIR,
    "lungai_hybrid_attention_stage1.keras"
)

CLASS_INDEX_PATH = os.path.join(
    MODEL_DIR,
    "class_indices_lungai_hybrid_attention.json"
)

LOG_PATH = os.path.join(
    OUTPUT_DIR,
    "lungai_hybrid_attention_training.csv"
)


# ================================================================
# HEADER
# ================================================================

print("=" * 70)
print("LungAI - ATTENTION HYBRID MODEL")
print("DenseNet121 + EfficientNetB0")
print("Learned Attention-Based Feature Fusion")
print("=" * 70)

print("\nTensorFlow version:", tf.__version__)

gpus = tf.config.list_physical_devices("GPU")

if gpus:
    print("GPU detected:", gpus)
else:
    print("Running on CPU.")
    print("Training will take longer on native Windows.")


# ================================================================
# DATA PREPARATION
# ================================================================

print("\n" + "=" * 70)
print("PREPARING DATA")
print("=" * 70)


train_datagen = ImageDataGenerator(
    validation_split=VALIDATION_SPLIT,

    rotation_range=15,
    width_shift_range=0.10,
    height_shift_range=0.10,
    zoom_range=0.15,

    brightness_range=[0.8, 1.2],

    horizontal_flip=True,

    fill_mode="nearest"
)


validation_datagen = ImageDataGenerator(
    validation_split=VALIDATION_SPLIT
)


# ================================================================
# TRAINING GENERATOR
# ================================================================

train_generator = train_datagen.flow_from_directory(
    DATA_PATH,

    target_size=IMG_SIZE,

    batch_size=BATCH_SIZE,

    class_mode="categorical",

    classes=CLASS_NAMES,

    subset="training",

    shuffle=True,

    seed=42
)


# ================================================================
# VALIDATION GENERATOR
# ================================================================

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


print("\nTraining images:", train_generator.samples)
print("Validation images:", validation_generator.samples)

print("\nClass indices:")
print(train_generator.class_indices)


# ================================================================
# SAVE CLASS INDICES
# ================================================================

with open(CLASS_INDEX_PATH, "w") as f:
    json.dump(
        train_generator.class_indices,
        f,
        indent=4
    )

print("\nClass indices saved to:")
print(CLASS_INDEX_PATH)


# ================================================================
# CLASS WEIGHTS
# ================================================================

print("\n" + "=" * 70)
print("CALCULATING CLASS WEIGHTS")
print("=" * 70)

train_labels = train_generator.classes

classes = np.unique(train_labels)

class_weights_array = compute_class_weight(
    class_weight="balanced",
    classes=classes,
    y=train_labels
)

class_weights = {
    int(cls): float(weight)
    for cls, weight in zip(
        classes,
        class_weights_array
    )
}

print("\nClass weights:")

for class_index, weight in class_weights.items():

    print(
        f"{CLASS_NAMES[class_index]:20s}: "
        f"{weight:.4f}"
    )


# ================================================================
# DENSENET121
# ================================================================

print("\n" + "=" * 70)
print("BUILDING DENSENET121")
print("=" * 70)

densenet = DenseNet121(
    weights="imagenet",
    include_top=False,
    input_shape=(224, 224, 3)
)

densenet.trainable = False


# ================================================================
# EFFICIENTNETB0
# ================================================================

print("\n" + "=" * 70)
print("BUILDING EFFICIENTNETB0")
print("=" * 70)

efficientnet = EfficientNetB0(
    weights="imagenet",
    include_top=False,
    input_shape=(224, 224, 3)
)

efficientnet.trainable = False


# ================================================================
# INPUT
# ================================================================

inputs = layers.Input(
    shape=(224, 224, 3),
    name="chest_xray_input"
)


# ================================================================
# DENSENET PREPROCESSING
# ================================================================

densenet_input = layers.Rescaling(
    scale=1.0 / 127.5,
    offset=-1,
    name="densenet_preprocessing"
)(inputs)


# ================================================================
# EFFICIENTNET PREPROCESSING
# ================================================================

efficientnet_input = layers.Activation(
    "linear",
    name="efficientnet_preprocessing"
)(inputs)


# ================================================================
# FEATURE EXTRACTION
# ================================================================

print("\n" + "=" * 70)
print("EXTRACTING FEATURES")
print("=" * 70)

densenet_features = densenet(
    densenet_input,
    training=False
)

efficientnet_features = efficientnet(
    efficientnet_input,
    training=False
)


# ================================================================
# GLOBAL AVERAGE POOLING
# ================================================================

densenet_gap = layers.GlobalAveragePooling2D(
    name="densenet_gap"
)(densenet_features)

efficientnet_gap = layers.GlobalAveragePooling2D(
    name="efficientnet_gap"
)(efficientnet_features)


# ================================================================
# FEATURE PROJECTION
# ================================================================

print("\n" + "=" * 70)
print("PROJECTING FEATURES")
print("=" * 70)


# DenseNet:
# 1024 -> 512

densenet_projection = layers.Dense(
    512,
    activation="relu",
    name="densenet_projection"
)(densenet_gap)

densenet_projection = layers.BatchNormalization(
    name="densenet_projection_bn"
)(densenet_projection)


# EfficientNet:
# 1280 -> 512

efficientnet_projection = layers.Dense(
    512,
    activation="relu",
    name="efficientnet_projection"
)(efficientnet_gap)

efficientnet_projection = layers.BatchNormalization(
    name="efficientnet_projection_bn"
)(efficientnet_projection)


# ================================================================
# STACK BRANCH FEATURES
#
# Shape:
# (batch, 2, 512)
#
# Branch 0 = DenseNet
# Branch 1 = EfficientNet
# ================================================================

print("\n" + "=" * 70)
print("CREATING ATTENTION FUSION")
print("=" * 70)

branch_features = layers.Lambda(
    lambda tensors: tf.stack(
        tensors,
        axis=1
    ),
    name="branch_stack"
)([
    densenet_projection,
    efficientnet_projection
])


# ================================================================
# LEARN BRANCH SCORES
# ================================================================

branch_scores = layers.Dense(
    1,
    name="branch_scores"
)(branch_features)


# ================================================================
# SOFTMAX ATTENTION
# ================================================================

branch_weights = layers.Softmax(
    axis=1,
    name="branch_attention_weights"
)(branch_scores)


# ================================================================
# APPLY ATTENTION WEIGHTS
# ================================================================

weighted_branch_features = layers.Multiply(
    name="weighted_branch_features"
)([
    branch_features,
    branch_weights
])


# ================================================================
# FINAL FUSION
#
# DenseNet weighted features
# +
# EfficientNet weighted features
#
# = 512-dimensional fused representation
# ================================================================

fused_features = layers.Lambda(
    lambda x: tf.reduce_sum(
        x,
        axis=1
    ),
    name="learned_feature_fusion"
)(weighted_branch_features)


# ================================================================
# CLASSIFICATION HEAD
# ================================================================

print("\n" + "=" * 70)
print("BUILDING CLASSIFICATION HEAD")
print("=" * 70)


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
    len(CLASS_NAMES),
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


# ================================================================
# COMPILE
# ================================================================

model.compile(
    optimizer=Adam(
        learning_rate=LEARNING_RATE
    ),

    loss="categorical_crossentropy",

    metrics=[
        "accuracy"
    ]
)


# ================================================================
# MODEL SUMMARY
# ================================================================

print("\n" + "=" * 70)
print("MODEL ARCHITECTURE")
print("=" * 70)

model.summary()


# ================================================================
# CALLBACKS
# ================================================================

checkpoint = ModelCheckpoint(
    BEST_MODEL_PATH,

    monitor="val_loss",

    save_best_only=True,

    save_weights_only=False,

    verbose=1
)


early_stopping = EarlyStopping(
    monitor="val_loss",

    patience=2,

    restore_best_weights=True,

    verbose=1
)


reduce_lr = ReduceLROnPlateau(
    monitor="val_loss",

    factor=0.3,

    patience=1,

    min_lr=1e-7,

    verbose=1
)


csv_logger = CSVLogger(
    LOG_PATH,

    append=False
)


callbacks = [
    checkpoint,
    early_stopping,
    reduce_lr,
    csv_logger
]


# ================================================================
# TRAINING INFORMATION
# ================================================================

print("\n" + "=" * 70)
print("STARTING ATTENTION HYBRID TRAINING")
print("=" * 70)

print("\nMaximum epochs:", EPOCHS)
print("Learning rate:", LEARNING_RATE)
print("Batch size:", BATCH_SIZE)

print("\nBackbones:")
print("DenseNet121    : FROZEN")
print("EfficientNetB0 : FROZEN")

print("\nFeature projection:")
print("DenseNet       : 1024 -> 512")
print("EfficientNet   : 1280 -> 512")

print("\nFusion:")
print("Learned branch attention")
print("DenseNet + EfficientNet")
print("Final fused features: 512")

print("\nClassification head:")
print("BatchNormalization")
print("Dense 512")
print("Dropout 0.40")
print("Dense 256")
print("Dropout 0.30")
print("Dense 4 Softmax")

print("\n" + "-" * 70)


# ================================================================
# TRAIN
# ================================================================

history = model.fit(
    train_generator,

    validation_data=validation_generator,

    epochs=EPOCHS,

    class_weight=class_weights,

    callbacks=callbacks,

    verbose=1
)


# ================================================================
# SAVE FINAL MODEL
# ================================================================

print("\n" + "=" * 70)
print("SAVING ATTENTION HYBRID MODEL")
print("=" * 70)

model.save(
    FINAL_MODEL_PATH
)

print("\nBest model:")
print(BEST_MODEL_PATH)

print("\nFinal model:")
print(FINAL_MODEL_PATH)

print("\nTraining log:")
print(LOG_PATH)


# ================================================================
# TRAINING SUMMARY
# ================================================================

print("\n" + "=" * 70)
print("TRAINING SUMMARY")
print("=" * 70)

train_accuracy = history.history["accuracy"]
val_accuracy = history.history["val_accuracy"]

train_loss = history.history["loss"]
val_loss = history.history["val_loss"]


best_epoch = int(
    np.argmax(val_accuracy)
) + 1


print(
    f"\nBest validation accuracy: "
    f"{max(val_accuracy) * 100:.2f}%"
)

print(
    f"Best epoch: {best_epoch}"
)

print(
    f"Final training accuracy: "
    f"{train_accuracy[-1] * 100:.2f}%"
)

print(
    f"Final validation accuracy: "
    f"{val_accuracy[-1] * 100:.2f}%"
)

print(
    f"Best validation loss: "
    f"{min(val_loss):.4f}"
)


# ================================================================
# VERIFY SAVED MODEL
# ================================================================

print("\n" + "=" * 70)
print("VERIFYING SAVED MODEL")
print("=" * 70)

print("\nLoading best saved model...")

loaded_model = tf.keras.models.load_model(
    BEST_MODEL_PATH
)

print("Saved model loaded successfully.")


print("\nRunning validation check...")

validation_generator.reset()

results = loaded_model.evaluate(
    validation_generator,
    verbose=1
)


print("\nReloaded model results:")

for metric_name, value in zip(
    loaded_model.metrics_names,
    results
):

    print(
        f"{metric_name}: {value:.4f}"
    )


# ================================================================
# COMPLETE
# ================================================================

print("\n" + "=" * 70)
print("LungAI ATTENTION HYBRID TRAINING COMPLETE")
print("=" * 70)

print("\nNext step:")
print("Generate Precision / Recall / F1 and confusion matrix.")

print("\nCompare against:")

print("DenseNet121       : 87.52%")
print("EfficientNetB0    : 92.58%")
print("Current Hybrid    : 88.92%")
print("Attention Hybrid  : NEW RESULT")

print("\nDo not fine-tune yet.")

print("=" * 70)