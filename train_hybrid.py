import os
import numpy as np
import tensorflow as tf

from tensorflow.keras.preprocessing.image import ImageDataGenerator
from tensorflow.keras.applications import DenseNet121, EfficientNetB0
from tensorflow.keras.applications.densenet import preprocess_input as densenet_preprocess
from tensorflow.keras.layers import (
    Input,
    GlobalAveragePooling2D,
    Dense,
    Dropout,
    BatchNormalization,
    Concatenate
)
from tensorflow.keras.models import Model
from tensorflow.keras.optimizers import Adam
from tensorflow.keras.callbacks import (
    ModelCheckpoint,
    EarlyStopping,
    ReduceLROnPlateau
)

from sklearn.utils.class_weight import compute_class_weight


# ============================================================
# CONFIGURATION
# ============================================================

DATA_PATH = r"data\COVID-19_Radiography_Dataset\COVID-19_Radiography_Dataset"

IMG_SIZE = 224
BATCH_SIZE = 32
EPOCHS = 10

MODEL_PATH = "models/hybrid_densenet_efficientnet_best.keras"

CLASS_NAMES = [
    "COVID",
    "Lung_Opacity",
    "Normal",
    "Viral Pneumonia"
]


# ============================================================
# CREATE MODEL DIRECTORY
# ============================================================

os.makedirs("models", exist_ok=True)


# ============================================================
# GPU / CPU INFORMATION
# ============================================================

print("\nChecking TensorFlow devices...")

gpus = tf.config.list_physical_devices("GPU")

if gpus:
    print("GPU detected:")
    for gpu in gpus:
        print(gpu)
else:
    print("No GPU detected. Training will use CPU.")


# ============================================================
# DATA GENERATORS
# ============================================================

print("\nPreparing dataset...")

train_datagen = ImageDataGenerator(
    preprocessing_function=densenet_preprocess,
    validation_split=0.20,

    # Data augmentation
    rotation_range=15,
    zoom_range=0.15,
    width_shift_range=0.10,
    height_shift_range=0.10,
    brightness_range=[0.8, 1.2],
    horizontal_flip=True
)

val_datagen = ImageDataGenerator(
    preprocessing_function=densenet_preprocess,
    validation_split=0.20
)


# ============================================================
# TRAINING DATA
# ============================================================

train_data = train_datagen.flow_from_directory(
    DATA_PATH,

    target_size=(IMG_SIZE, IMG_SIZE),

    batch_size=BATCH_SIZE,

    subset="training",

    class_mode="categorical",

    classes=CLASS_NAMES,

    shuffle=True,

    seed=42
)


# ============================================================
# VALIDATION DATA
# ============================================================

val_data = val_datagen.flow_from_directory(
    DATA_PATH,

    target_size=(IMG_SIZE, IMG_SIZE),

    batch_size=BATCH_SIZE,

    subset="validation",

    class_mode="categorical",

    classes=CLASS_NAMES,

    shuffle=False
)


# ============================================================
# PRINT CLASS MAPPING
# ============================================================

print("\nClass Mapping:")

for name, index in train_data.class_indices.items():
    print(index, "->", name)


# ============================================================
# CLASS DISTRIBUTION
# ============================================================

print("\nTraining samples per class:")

for i, class_name in enumerate(CLASS_NAMES):

    count = np.sum(train_data.classes == i)

    print(
        f"{class_name:20s}: {count}"
    )


# ============================================================
# CLASS WEIGHTS
# ============================================================

print("\nCalculating class weights...")

labels = train_data.classes

classes = np.unique(labels)

weights = compute_class_weight(
    class_weight="balanced",
    classes=classes,
    y=labels
)

class_weights = dict(
    zip(classes, weights)
)

print("\nClass Weights:")

for class_id, weight in class_weights.items():

    print(
        f"{CLASS_NAMES[class_id]:20s}: {weight:.4f}"
    )


# ============================================================
# INPUT
# ============================================================

input_layer = Input(
    shape=(IMG_SIZE, IMG_SIZE, 3),
    name="chest_xray_input"
)


# ============================================================
# DENSENET121 BRANCH
# ============================================================

print("\nLoading DenseNet121...")

densenet = DenseNet121(
    weights="imagenet",
    include_top=False,
    input_tensor=input_layer
)

# Freeze most of DenseNet initially
for layer in densenet.layers:
    layer.trainable = False


dense_features = densenet.output

dense_features = GlobalAveragePooling2D(
    name="densenet_gap"
)(dense_features)


# ============================================================
# EFFICIENTNETB0 BRANCH
# ============================================================

print("Loading EfficientNetB0...")

efficientnet = EfficientNetB0(
    weights="imagenet",
    include_top=False,
    input_tensor=input_layer
)

# Freeze EfficientNet initially
for layer in efficientnet.layers:
    layer.trainable = False


efficient_features = efficientnet.output

efficient_features = GlobalAveragePooling2D(
    name="efficientnet_gap"
)(efficient_features)


# ============================================================
# FEATURE FUSION
# ============================================================

print("Creating feature fusion layer...")

combined_features = Concatenate(
    name="feature_fusion"
)(
    [
        dense_features,
        efficient_features
    ]
)


# ============================================================
# CUSTOM CLASSIFICATION HEAD
# ============================================================

x = BatchNormalization(
    name="fusion_batch_normalization"
)(combined_features)


x = Dense(
    512,
    activation="relu",
    name="fusion_dense_512"
)(x)


x = Dropout(
    0.40,
    name="fusion_dropout_40"
)(x)


x = Dense(
    256,
    activation="relu",
    name="fusion_dense_256"
)(x)


x = Dropout(
    0.30,
    name="fusion_dropout_30"
)(x)


# ============================================================
# OUTPUT
# ============================================================

output_layer = Dense(
    4,
    activation="softmax",
    name="hybrid_prediction"
)(x)


# ============================================================
# CREATE HYBRID MODEL
# ============================================================

model = Model(
    inputs=input_layer,
    outputs=output_layer,
    name="Hybrid_DenseNet121_EfficientNetB0"
)


# ============================================================
# PRINT MODEL SUMMARY
# ============================================================

print("\n============================================================")
print("HYBRID MODEL")
print("============================================================")

model.summary()


# ============================================================
# COMPILE
# ============================================================

model.compile(

    optimizer=Adam(
        learning_rate=1e-4
    ),

    loss="categorical_crossentropy",

    metrics=[
        "accuracy"
    ]
)


# ============================================================
# CALLBACKS
# ============================================================

checkpoint = ModelCheckpoint(

    MODEL_PATH,

    monitor="val_accuracy",

    save_best_only=True,

    mode="max",

    verbose=1
)


early_stop = EarlyStopping(

    monitor="val_accuracy",

    patience=3,

    mode="max",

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

print("\n============================================================")
print("STARTING HYBRID MODEL TRAINING")
print("============================================================")

history = model.fit(

    train_data,

    validation_data=val_data,

    epochs=EPOCHS,

    class_weight=class_weights,

    callbacks=[
        checkpoint,
        early_stop,
        reduce_lr
    ]
)


# ============================================================
# SAVE FINAL MODEL
# ============================================================

final_model_path = (
    "models/hybrid_densenet_efficientnet_final.keras"
)

model.save(final_model_path)


# ============================================================
# TRAINING COMPLETE
# ============================================================

print("\n============================================================")
print("TRAINING COMPLETE")
print("============================================================")

print(
    f"\nBest model saved to:\n{MODEL_PATH}"
)

print(
    f"\nFinal model saved to:\n{final_model_path}"
)

print("\nHybrid architecture:")

print(
    "DenseNet121 + EfficientNetB0"
)

print(
    "        ↓"
)

print(
    "Feature Fusion"
)

print(
    "        ↓"
)

print(
    "Dense(512) → Dropout(0.40)"
)

print(
    "        ↓"
)

print(
    "Dense(256) → Dropout(0.30)"
)

print(
    "        ↓"
)

print(
    "4-Class Softmax"
)

print("\nClasses:")

for i, name in enumerate(CLASS_NAMES):

    print(
        f"{i} → {name}"
    )