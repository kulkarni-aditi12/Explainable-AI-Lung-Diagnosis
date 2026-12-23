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
    ReduceLROnPlateau,
    CSVLogger
)
from sklearn.utils.class_weight import compute_class_weight


# ============================================================
# CONFIGURATION
# ============================================================

DATA_PATH = r"data\COVID-19_Radiography_Dataset\COVID-19_Radiography_Dataset"

IMG_SIZE = (224, 224)
BATCH_SIZE = 32
EPOCHS = 5
LEARNING_RATE = 1e-4

CLASS_NAMES = [
    "COVID",
    "Lung_Opacity",
    "Normal",
    "Viral Pneumonia"
]

MODEL_DIR = "models"
OUTPUT_DIR = "outputs"

os.makedirs(MODEL_DIR, exist_ok=True)
os.makedirs(OUTPUT_DIR, exist_ok=True)

BEST_MODEL_PATH = os.path.join(
    MODEL_DIR,
    "lungai_hybrid_channel_attention_best.keras"
)

STAGE1_MODEL_PATH = os.path.join(
    MODEL_DIR,
    "lungai_hybrid_channel_attention_stage1.keras"
)

CLASS_INDEX_PATH = os.path.join(
    MODEL_DIR,
    "class_indices_lungai_hybrid_channel_attention.json"
)

CSV_LOG_PATH = os.path.join(
    OUTPUT_DIR,
    "lungai_hybrid_channel_attention_training.csv"
)


# ============================================================
# GPU / CPU
# ============================================================

gpus = tf.config.list_physical_devices("GPU")

if gpus:
    print("GPU detected:")
    for gpu in gpus:
        print(gpu)
else:
    print("No GPU detected. Training will use CPU.")


# ============================================================
# REPRODUCIBILITY
# ============================================================

SEED = 42

np.random.seed(SEED)
tf.random.set_seed(SEED)


# ============================================================
# DATA GENERATORS
# ============================================================

train_datagen = ImageDataGenerator(
    preprocessing_function=None,
    validation_split=0.20,

    rotation_range=15,
    width_shift_range=0.10,
    height_shift_range=0.10,
    zoom_range=0.15,
    brightness_range=[0.8, 1.2],
    horizontal_flip=True
)

val_datagen = ImageDataGenerator(
    preprocessing_function=None,
    validation_split=0.20
)


train_data = train_datagen.flow_from_directory(
    DATA_PATH,
    target_size=IMG_SIZE,
    batch_size=BATCH_SIZE,
    classes=CLASS_NAMES,
    class_mode="categorical",
    subset="training",
    shuffle=True,
    seed=SEED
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
print(train_data.class_indices)


with open(CLASS_INDEX_PATH, "w") as f:
    json.dump(train_data.class_indices, f, indent=4)


# ============================================================
# CLASS WEIGHTS
# ============================================================

class_weights_array = compute_class_weight(
    class_weight="balanced",
    classes=np.arange(len(CLASS_NAMES)),
    y=train_data.classes
)

class_weights = {
    i: float(weight)
    for i, weight in enumerate(class_weights_array)
}

print("\nClass weights:")
print(class_weights)


# ============================================================
# CHANNEL ATTENTION BLOCK
# ============================================================

def channel_attention(x, reduction_ratio=8, name="channel_attention"):
    """
    SE-style channel attention.

    Input:
        x -> (batch, channels)

    Output:
        channel-weighted features -> (batch, channels)
    """

    channels = int(x.shape[-1])

    # Squeeze + excitation for feature vector
    attention = layers.Dense(
        max(channels // reduction_ratio, 1),
        activation="relu",
        name=f"{name}_dense1"
    )(x)

    attention = layers.Dense(
        channels,
        activation="sigmoid",
        name=f"{name}_dense2"
    )(attention)

    # Apply learned channel weights
    output = layers.Multiply(
        name=f"{name}_multiply"
    )([x, attention])

    return output


# ============================================================
# INPUT
# ============================================================

inputs = layers.Input(
    shape=(IMG_SIZE[0], IMG_SIZE[1], 3),
    name="image_input"
)


# ============================================================
# DENSENET121 BRANCH
# ============================================================

densenet_base = DenseNet121(
    weights="imagenet",
    include_top=False,
    input_shape=(IMG_SIZE[0], IMG_SIZE[1], 3)
)

densenet_base.trainable = False


# DenseNet preprocessing
densenet_input = layers.Rescaling(
    1.0 / 127.5,
    offset=-1.0,
    name="densenet_rescaling"
)(inputs)


densenet_features = densenet_base(
    densenet_input,
    training=False
)

densenet_gap = layers.GlobalAveragePooling2D(
    name="densenet_gap"
)(densenet_features)


print("DenseNet GAP features:", densenet_gap.shape)


# ============================================================
# EFFICIENTNETB0 BRANCH
# ============================================================

efficientnet_base = EfficientNetB0(
    weights="imagenet",
    include_top=False,
    input_shape=(IMG_SIZE[0], IMG_SIZE[1], 3)
)

efficientnet_base.trainable = False


# Keras EfficientNet includes its own input rescaling.
efficientnet_input = layers.Activation(
    "linear",
    name="efficientnet_input"
)(inputs)


efficientnet_features = efficientnet_base(
    efficientnet_input,
    training=False
)

efficientnet_gap = layers.GlobalAveragePooling2D(
    name="efficientnet_gap"
)(efficientnet_features)


print("EfficientNet GAP features:", efficientnet_gap.shape)


# ============================================================
# FEATURE PROJECTION
# ============================================================

densenet_projected = layers.Dense(
    512,
    activation="relu",
    name="densenet_projection"
)(densenet_gap)

densenet_projected = layers.BatchNormalization(
    name="densenet_projection_bn"
)(densenet_projected)


efficientnet_projected = layers.Dense(
    512,
    activation="relu",
    name="efficientnet_projection"
)(efficientnet_gap)

efficientnet_projected = layers.BatchNormalization(
    name="efficientnet_projection_bn"
)(efficientnet_projected)


# ============================================================
# CHANNEL ATTENTION
# ============================================================

densenet_attended = channel_attention(
    densenet_projected,
    reduction_ratio=8,
    name="densenet_channel_attention"
)

efficientnet_attended = channel_attention(
    efficientnet_projected,
    reduction_ratio=8,
    name="efficientnet_channel_attention"
)


# ============================================================
# FEATURE FUSION
# ============================================================

fused_features = layers.Concatenate(
    name="channel_attention_feature_fusion"
)([
    densenet_attended,
    efficientnet_attended
])


print("Fused features:", fused_features.shape)


# ============================================================
# CLASSIFICATION HEAD
# ============================================================

x = layers.BatchNormalization(
    name="fusion_bn"
)(fused_features)


x = layers.Dense(
    512,
    activation="relu",
    name="classifier_dense_512"
)(x)

x = layers.Dropout(
    0.40,
    name="classifier_dropout_40"
)(x)


x = layers.Dense(
    256,
    activation="relu",
    name="classifier_dense_256"
)(x)

x = layers.Dropout(
    0.30,
    name="classifier_dropout_30"
)(x)


outputs = layers.Dense(
    len(CLASS_NAMES),
    activation="softmax",
    name="classification_output"
)(x)


# ============================================================
# FINAL MODEL
# ============================================================

model = Model(
    inputs=inputs,
    outputs=outputs,
    name="LungAI_Hybrid_Channel_Attention"
)


# ============================================================
# COMPILE
# ============================================================

model.compile(
    optimizer=tf.keras.optimizers.Adam(
        learning_rate=LEARNING_RATE
    ),
    loss="categorical_crossentropy",
    metrics=["accuracy"]
)


# ============================================================
# MODEL SUMMARY
# ============================================================

print("\n" + "=" * 70)
print("MODEL SUMMARY")
print("=" * 70)

model.summary()


# ============================================================
# CALLBACKS
# ============================================================

checkpoint = ModelCheckpoint(
    BEST_MODEL_PATH,
    monitor="val_accuracy",
    mode="max",
    save_best_only=True,
    verbose=1
)


stage1_checkpoint = ModelCheckpoint(
    STAGE1_MODEL_PATH,
    monitor="val_loss",
    mode="min",
    save_best_only=True,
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
    CSV_LOG_PATH,
    append=False
)


# ============================================================
# TRAINING CONFIGURATION
# ============================================================

print("\n" + "=" * 70)
print("CHANNEL ATTENTION HYBRID TRAINING")
print("=" * 70)

print(f"Maximum epochs : {EPOCHS}")
print(f"Learning rate  : {LEARNING_RATE}")
print(f"Batch size     : {BATCH_SIZE}")

print("\nBackbones:")
print("DenseNet121    : FROZEN")
print("EfficientNetB0 : FROZEN")

print("\nFeature projection:")
print("DenseNet       : 1024 -> 512")
print("EfficientNet   : 1280 -> 512")

print("\nAttention:")
print("DenseNet       : Channel Attention")
print("EfficientNet   : Channel Attention")

print("\nFusion:")
print("Channel-attended DenseNet + Channel-attended EfficientNet")

print("\nClassification:")
print("512 -> 256 -> 4 classes")

print("=" * 70)


# ============================================================
# TRAIN
# ============================================================

history = model.fit(
    train_data,
    validation_data=val_data,
    epochs=EPOCHS,
    class_weight=class_weights,
    callbacks=[
        checkpoint,
        stage1_checkpoint,
        early_stopping,
        reduce_lr,
        csv_logger
    ],
    verbose=1
)


# ============================================================
# TRAINING RESULTS
# ============================================================

print("\n" + "=" * 70)
print("TRAINING FINISHED")
print("=" * 70)

best_epoch = int(
    np.argmax(history.history["val_accuracy"]) + 1
)

best_val_accuracy = float(
    np.max(history.history["val_accuracy"])
)

best_val_loss = float(
    np.min(history.history["val_loss"])
)

print(f"Best epoch          : {best_epoch}")
print(f"Best validation acc : {best_val_accuracy:.4f}")
print(f"Best validation loss : {best_val_loss:.4f}")


# ============================================================
# FINAL MODEL INFO
# ============================================================

print("\nBest model saved at:")
print(BEST_MODEL_PATH)

print("\nTraining log saved at:")
print(CSV_LOG_PATH)

print("\nClass index file saved at:")
print(CLASS_INDEX_PATH)

print("\nTraining complete.")