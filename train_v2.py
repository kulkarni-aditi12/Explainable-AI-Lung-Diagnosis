import os
import json
import numpy as np
import tensorflow as tf

from tensorflow.keras import layers, Model
from tensorflow.keras.applications import DenseNet121, EfficientNetB0
from tensorflow.keras.preprocessing.image import ImageDataGenerator
from tensorflow.keras.callbacks import (
    ModelCheckpoint,
    EarlyStopping,
    ReduceLROnPlateau
)
from sklearn.utils.class_weight import compute_class_weight


# ============================================================
# CONFIG
# ============================================================

DATA_PATH = r"data\COVID-19_Radiography_Dataset\COVID-19_Radiography_Dataset"

MODEL_DIR = "models"
os.makedirs(MODEL_DIR, exist_ok=True)

IMG_SIZE = (224, 224)
BATCH_SIZE = 32
SEED = 42

NUM_CLASSES = 4

CLASS_NAMES = [
    "COVID",
    "Lung_Opacity",
    "Normal",
    "Viral Pneumonia"
]

# ------------------------------------------------------------
# IMPORTANT
# First run only 1 epoch.
# If sanity check passes, change to 8-10.
# ------------------------------------------------------------

EPOCHS = 1

MODEL_PATH = os.path.join(
    MODEL_DIR,
    "hybrid_v2_sanity.keras"
)


# ============================================================
# GPU / CPU INFORMATION
# ============================================================

print("=" * 70)
print("LungAI - HYBRID V2")
print("=" * 70)

print("\nTensorFlow version:", tf.__version__)

gpus = tf.config.list_physical_devices("GPU")

if gpus:
    print("GPU detected:", gpus)
else:
    print("Running on CPU.")


# ============================================================
# DATA GENERATORS
# ============================================================

print("\n" + "=" * 70)
print("PREPARING DATA")
print("=" * 70)

train_datagen = ImageDataGenerator(
    validation_split=0.20,

    rotation_range=15,
    width_shift_range=0.10,
    height_shift_range=0.10,
    zoom_range=0.15,
    brightness_range=[0.8, 1.2],
    horizontal_flip=True
)

val_datagen = ImageDataGenerator(
    validation_split=0.20
)


train_generator = train_datagen.flow_from_directory(
    DATA_PATH,
    target_size=IMG_SIZE,
    batch_size=BATCH_SIZE,
    class_mode="categorical",
    subset="training",
    shuffle=True,
    seed=SEED,
    classes=CLASS_NAMES
)

validation_generator = val_datagen.flow_from_directory(
    DATA_PATH,
    target_size=IMG_SIZE,
    batch_size=BATCH_SIZE,
    class_mode="categorical",
    subset="validation",
    shuffle=False,
    seed=SEED,
    classes=CLASS_NAMES
)


print("\nTraining images:", train_generator.samples)
print("Validation images:", validation_generator.samples)

print("\nClass indices:")
print(train_generator.class_indices)


# ============================================================
# CLASS WEIGHTS
# ============================================================

print("\n" + "=" * 70)
print("CALCULATING CLASS WEIGHTS")
print("=" * 70)

classes = np.unique(train_generator.classes)

weights = compute_class_weight(
    class_weight="balanced",
    classes=classes,
    y=train_generator.classes
)

class_weights = dict(
    zip(classes, weights)
)

print("\nClass weights:")

for index, weight in class_weights.items():
    print(
        f"{CLASS_NAMES[index]:20s}: {weight:.4f}"
    )


# ============================================================
# INPUT
# ============================================================

inputs = layers.Input(
    shape=(224, 224, 3),
    name="chest_xray_input"
)


# ============================================================
# DENSENET BRANCH
# ============================================================

print("\n" + "=" * 70)
print("BUILDING DENSENET121 BRANCH")
print("=" * 70)

densenet_input = layers.Rescaling(
    scale=1.0 / 127.5,
    offset=-1.0,
    name="densenet_preprocessing"
)(inputs)


densenet = DenseNet121(
    weights="imagenet",
    include_top=False,
    input_shape=(224, 224, 3)
)

densenet.trainable = False


densenet_features = densenet(
    densenet_input,
    training=False
)


densenet_gap = layers.GlobalAveragePooling2D(
    name="densenet_gap"
)(densenet_features)


# ============================================================
# EFFICIENTNET BRANCH
# ============================================================

print("\n" + "=" * 70)
print("BUILDING EFFICIENTNETB0 BRANCH")
print("=" * 70)

# EfficientNetB0 in modern tf.keras includes its
# own input rescaling internally.
#
# Therefore we feed it [0,255] pixel values directly.

efficientnet_input = layers.Activation(
    "linear",
    name="efficientnet_preprocessing"
)(inputs)


efficientnet = EfficientNetB0(
    weights="imagenet",
    include_top=False,
    input_shape=(224, 224, 3)
)

efficientnet.trainable = False


efficientnet_features = efficientnet(
    efficientnet_input,
    training=False
)


efficientnet_gap = layers.GlobalAveragePooling2D(
    name="efficientnet_gap"
)(efficientnet_features)


# ============================================================
# FEATURE FUSION
# ============================================================

print("\n" + "=" * 70)
print("CREATING FEATURE FUSION")
print("=" * 70)

fusion = layers.Concatenate(
    name="feature_fusion"
)(
    [
        densenet_gap,
        efficientnet_gap
    ]
)


# ============================================================
# CUSTOM CLASSIFICATION HEAD
# ============================================================

fusion_bn = layers.BatchNormalization(
    name="fusion_batch_normalization"
)(fusion)


dense_512 = layers.Dense(
    512,
    activation="relu",
    name="fusion_dense_512"
)(fusion_bn)


dropout_40 = layers.Dropout(
    0.40,
    name="fusion_dropout_40"
)(dense_512)


dense_256 = layers.Dense(
    256,
    activation="relu",
    name="fusion_dense_256"
)(dropout_40)


dropout_30 = layers.Dropout(
    0.30,
    name="fusion_dropout_30"
)(dense_256)


outputs = layers.Dense(
    NUM_CLASSES,
    activation="softmax",
    name="hybrid_prediction"
)(dropout_30)


# ============================================================
# BUILD MODEL
# ============================================================

model = Model(
    inputs=inputs,
    outputs=outputs,
    name="LungAI_Hybrid_V2"
)


# ============================================================
# COMPILE
# ============================================================

model.compile(
    optimizer=tf.keras.optimizers.Adam(
        learning_rate=1e-4
    ),
    loss="categorical_crossentropy",
    metrics=[
        "accuracy"
    ]
)


# ============================================================
# MODEL SUMMARY
# ============================================================

print("\n" + "=" * 70)
print("MODEL ARCHITECTURE")
print("=" * 70)

model.summary()


# ============================================================
# CALLBACKS
# ============================================================

checkpoint = ModelCheckpoint(
    MODEL_PATH,
    monitor="val_accuracy",
    mode="max",
    save_best_only=True,
    verbose=1
)

early_stopping = EarlyStopping(
    monitor="val_loss",
    patience=3,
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


# ============================================================
# TRAINING
# ============================================================

print("\n" + "=" * 70)
print("STARTING HYBRID V2 SANITY TRAINING")
print("=" * 70)

history = model.fit(
    train_generator,
    validation_data=validation_generator,
    epochs=EPOCHS,
    class_weight=class_weights,
    callbacks=[
        checkpoint,
        early_stopping,
        reduce_lr
    ],
    verbose=1
)


# ============================================================
# SAVE FINAL
# ============================================================

final_path = os.path.join(
    MODEL_DIR,
    "hybrid_v2_sanity_final.keras"
)

model.save(final_path)


# ============================================================
# IMMEDIATE SAVE/LOAD SANITY CHECK
# ============================================================

print("\n" + "=" * 70)
print("SAVE / LOAD SANITY CHECK")
print("=" * 70)

print("\nLoading saved model...")

loaded_model = tf.keras.models.load_model(
    MODEL_PATH
)

print("Saved model loaded successfully.")


# ============================================================
# VALIDATION CHECK
# ============================================================

print("\nRunning validation check...")

validation_generator.reset()

results = loaded_model.evaluate(
    validation_generator,
    verbose=1
)

print("\nLoaded model validation results:")

for metric_name, value in zip(
    loaded_model.metrics_names,
    results
):
    print(
        f"{metric_name}: {value:.4f}"
    )


# ============================================================
# SAMPLE PREDICTIONS
# ============================================================

print("\n" + "=" * 70)
print("SAMPLE PREDICTION CHECK")
print("=" * 70)

validation_generator.reset()

images, labels = next(validation_generator)

sample_predictions = loaded_model.predict(
    images[:10],
    verbose=0
)

predicted_classes = np.argmax(
    sample_predictions,
    axis=1
)

actual_classes = np.argmax(
    labels[:10],
    axis=1
)


for i in range(10):

    predicted_name = CLASS_NAMES[
        predicted_classes[i]
    ]

    actual_name = CLASS_NAMES[
        actual_classes[i]
    ]

    confidence = (
        sample_predictions[i][
            predicted_classes[i]
        ] * 100
    )

    print(
        f"{i + 1:02d}. "
        f"Actual: {actual_name:18s} | "
        f"Predicted: {predicted_name:18s} | "
        f"Confidence: {confidence:.2f}%"
    )


# ============================================================
# SAVE CLASS INDICES
# ============================================================

indices_path = os.path.join(
    MODEL_DIR,
    "class_indices_hybrid_v2.json"
)

with open(indices_path, "w") as f:
    json.dump(
        train_generator.class_indices,
        f,
        indent=4
    )


# ============================================================
# COMPLETE
# ============================================================

print("\n" + "=" * 70)
print("HYBRID V2 SANITY RUN COMPLETE")
print("=" * 70)

print("\nModel saved:")
print(MODEL_PATH)

print("\nFinal model saved:")
print(final_path)

print("\nClass indices saved:")
print(indices_path)

print("\nIMPORTANT:")
print("If the loaded model gives reasonable predictions,")
print("we can safely run the full training.")