import os
import json
import random
import numpy as np
import pandas as pd
import tensorflow as tf

from pathlib import Path
from sklearn.utils.class_weight import compute_class_weight
from sklearn.metrics import classification_report, confusion_matrix

from tensorflow.keras import layers, Model
from tensorflow.keras.applications import DenseNet121, EfficientNetB0
from tensorflow.keras.applications.densenet import preprocess_input as densenet_preprocess
from tensorflow.keras.preprocessing.image import ImageDataGenerator
from tensorflow.keras.callbacks import (
    ModelCheckpoint,
    EarlyStopping,
    ReduceLROnPlateau,
    CSVLogger
)


# ============================================================
# 1. CONFIGURATION
# ============================================================

SEED = 42

random.seed(SEED)
np.random.seed(SEED)
tf.random.set_seed(SEED)

IMG_SIZE = (224, 224)
BATCH_SIZE = 32
EPOCHS = 5
LEARNING_RATE = 1e-4

NUM_CLASSES = 4

CLASS_NAMES = [
    "COVID",
    "Lung_Opacity",
    "Normal",
    "Viral Pneumonia"
]

PROJECT_ROOT = Path(__file__).resolve().parent

DATASET_DIR = (
    PROJECT_ROOT
    / "segmentation_model"
    / "segmented_dataset"
)

MODEL_DIR = PROJECT_ROOT / "models"
OUTPUT_DIR = PROJECT_ROOT / "outputs"

MODEL_DIR.mkdir(exist_ok=True)
OUTPUT_DIR.mkdir(exist_ok=True)


# ============================================================
# 2. EXISTING EFFICIENTNET MODEL
# ============================================================

EXISTING_EFFICIENTNET_MODEL = (
    MODEL_DIR / "efficientnetb0_baseline.keras"
)


# ============================================================
# 3. DATASET CHECK
# ============================================================

print("\n" + "=" * 70)
print("SEGMENTED DATASET")
print("=" * 70)

print("Dataset:", DATASET_DIR)

if not DATASET_DIR.exists():
    raise FileNotFoundError(
        f"Dataset not found:\n{DATASET_DIR}"
    )

for class_name in CLASS_NAMES:

    class_dir = DATASET_DIR / class_name / "images"

    if not class_dir.exists():
        raise FileNotFoundError(
            f"Missing directory:\n{class_dir}"
        )

    count = len(
        [
            p for p in class_dir.iterdir()
            if p.is_file()
        ]
    )

    print(f"{class_name}: {count} images")


# ============================================================
# 4. DATA GENERATORS
# ============================================================

print("\n" + "=" * 70)
print("CREATING DATA GENERATORS")
print("=" * 70)


train_datagen = ImageDataGenerator(

    preprocessing_function=densenet_preprocess,

    validation_split=0.20,

    rotation_range=15,

    width_shift_range=0.10,

    height_shift_range=0.10,

    zoom_range=0.15,

    brightness_range=(0.8, 1.2),

    horizontal_flip=True
)


validation_datagen = ImageDataGenerator(

    preprocessing_function=densenet_preprocess,

    validation_split=0.20
)


train_generator = train_datagen.flow_from_directory(

    DATASET_DIR,

    target_size=IMG_SIZE,

    batch_size=BATCH_SIZE,

    class_mode="categorical",

    classes=CLASS_NAMES,

    subset="training",

    shuffle=True,

    seed=SEED
)


validation_generator = validation_datagen.flow_from_directory(

    DATASET_DIR,

    target_size=IMG_SIZE,

    batch_size=BATCH_SIZE,

    class_mode="categorical",

    classes=CLASS_NAMES,

    subset="validation",

    shuffle=False
)


print("\nClass indices:")
print(train_generator.class_indices)

print("\nTraining images:", train_generator.samples)

print("Validation images:", validation_generator.samples)


# ============================================================
# 5. CLASS INDICES
# ============================================================

class_indices_path = (
    MODEL_DIR
    / "class_indices_final_segmented_hybrid_attention.json"
)

with open(class_indices_path, "w") as f:

    json.dump(
        train_generator.class_indices,
        f,
        indent=4
    )


# ============================================================
# 6. CLASS WEIGHTS
# ============================================================

print("\n" + "=" * 70)
print("CLASS WEIGHTS")
print("=" * 70)


classes = train_generator.classes

weights_array = compute_class_weight(

    class_weight="balanced",

    classes=np.unique(classes),

    y=classes
)


class_weights = {
    int(i): float(weight)
    for i, weight
    in enumerate(weights_array)
}


for index, weight in class_weights.items():

    print(
        f"{CLASS_NAMES[index]}: {weight:.6f}"
    )


# ============================================================
# 7. INPUT
# ============================================================

inputs = layers.Input(

    shape=(224, 224, 3),

    name="image_input"
)


# ============================================================
# 8. DENSENET121
# ============================================================

print("\n" + "=" * 70)
print("BUILDING DENSENET121")
print("=" * 70)


densenet_base = DenseNet121(

    weights="imagenet",

    include_top=False,

    input_shape=(224, 224, 3),

    name="DenseNet121_Backbone"
)


densenet_base.trainable = False


densenet_features = densenet_base(inputs)


densenet_gap = layers.GlobalAveragePooling2D(

    name="DenseNet_GAP"

)(densenet_features)


print(
    "DenseNet features:",
    densenet_gap.shape
)


densenet_projection = layers.Dense(

    512,

    activation="relu",

    name="DenseNet_Projection"

)(densenet_gap)


densenet_projection = layers.BatchNormalization(

    name="DenseNet_Projection_BN"

)(densenet_projection)


# ============================================================
# 9. LOAD EXISTING EFFICIENTNET MODEL
# ============================================================

print("\n" + "=" * 70)
print("LOADING EXISTING EFFICIENTNETB0")
print("=" * 70)

if not EXISTING_EFFICIENTNET_MODEL.exists():

    raise FileNotFoundError(
        "\nExisting EfficientNet model not found:\n"
        f"{EXISTING_EFFICIENTNET_MODEL}\n\n"
        "Make sure efficientnetb0_baseline.keras exists "
        "inside the models folder."
    )


print(
    "Loading:",
    EXISTING_EFFICIENTNET_MODEL
)


existing_efficientnet_model = tf.keras.models.load_model(

    EXISTING_EFFICIENTNET_MODEL,

    compile=False,

    safe_mode=False
)


print(
    "Existing EfficientNet model loaded successfully."
)


print(
    "Existing model input:",
    existing_efficientnet_model.input_shape
)


print(
    "Existing model output:",
    existing_efficientnet_model.output_shape
)


# ============================================================
# 10. CREATE FRESH EFFICIENTNET BACKBONE WITHOUT DOWNLOAD
# ============================================================

print("\nCreating EfficientNetB0 architecture locally...")


efficientnet_base = EfficientNetB0(

    weights=None,

    include_top=False,

    input_shape=(224, 224, 3),

    name="EfficientNetB0_Backbone"
)


# ============================================================
# 11. TRANSFER EXISTING EFFICIENTNET WEIGHTS
# ============================================================

print("\nTransferring EfficientNet weights...")


existing_layers = {
    layer.name: layer
    for layer in existing_efficientnet_model.layers
}


transferred = 0
skipped = 0


for layer in efficientnet_base.layers:

    if layer.name in existing_layers:

        old_layer = existing_layers[layer.name]

        try:

            old_weights = old_layer.get_weights()

            new_weights = layer.get_weights()

            if (
                len(old_weights) > 0
                and len(old_weights) == len(new_weights)
                and all(
                    a.shape == b.shape
                    for a, b in zip(
                        old_weights,
                        new_weights
                    )
                )
            ):

                layer.set_weights(old_weights)

                transferred += 1

            else:

                skipped += 1

        except Exception:

            skipped += 1

    else:

        skipped += 1


print(
    f"EfficientNet layers transferred: {transferred}"
)

print(
    f"EfficientNet layers skipped: {skipped}"
)


if transferred < 100:

    raise RuntimeError(
        "\nToo few EfficientNet layers were transferred.\n"
        "The existing EfficientNet model structure does not "
        "match the Keras EfficientNetB0 architecture."
    )


efficientnet_base.trainable = False


# ============================================================
# 12. EFFICIENTNET BRANCH
# ============================================================

efficientnet_features = efficientnet_base(inputs)


efficientnet_gap = layers.GlobalAveragePooling2D(

    name="EfficientNet_GAP"

)(efficientnet_features)


print(
    "EfficientNet features:",
    efficientnet_gap.shape
)


efficientnet_projection = layers.Dense(

    512,

    activation="relu",

    name="EfficientNet_Projection"

)(efficientnet_gap)


efficientnet_projection = layers.BatchNormalization(

    name="EfficientNet_Projection_BN"

)(efficientnet_projection)


# ============================================================
# 13. CHANNEL ATTENTION
# ============================================================

def channel_attention(
    feature_vector,
    name,
    reduction_ratio=8
):

    channels = int(
        feature_vector.shape[-1]
    )

    reduced_channels = max(
        channels // reduction_ratio,
        1
    )

    attention = layers.Dense(

        reduced_channels,

        activation="relu",

        name=f"{name}_Reduce"

    )(feature_vector)


    attention = layers.Dense(

        channels,

        activation="sigmoid",

        name=f"{name}_Expand"

    )(attention)


    attended = layers.Multiply(

        name=f"{name}_Multiply"

    )([
        feature_vector,
        attention
    ])


    return attended


print("\n" + "=" * 70)
print("ADDING CHANNEL ATTENTION")
print("=" * 70)


densenet_attended = channel_attention(

    densenet_projection,

    "DenseNet_Channel_Attention"
)


efficientnet_attended = channel_attention(

    efficientnet_projection,

    "EfficientNet_Channel_Attention"
)


# ============================================================
# 14. FEATURE FUSION
# ============================================================

fused_features = layers.Concatenate(

    name="Hybrid_Channel_Attention_Fusion"

)([
    densenet_attended,
    efficientnet_attended
])


print(
    "Fused features:",
    fused_features.shape
)


# ============================================================
# 15. CLASSIFIER
# ============================================================

x = layers.BatchNormalization(

    name="Classifier_BatchNorm"

)(fused_features)


x = layers.Dense(

    512,

    activation="relu",

    name="Classifier_Dense_512"

)(x)


x = layers.Dropout(

    0.40,

    name="Classifier_Dropout_40"

)(x)


x = layers.Dense(

    256,

    activation="relu",

    name="Classifier_Dense_256"

)(x)


x = layers.Dropout(

    0.30,

    name="Classifier_Dropout_30"

)(x)


outputs = layers.Dense(

    NUM_CLASSES,

    activation="softmax",

    name="Disease_Classification"

)(x)


# ============================================================
# 16. FINAL MODEL
# ============================================================

model = Model(

    inputs=inputs,

    outputs=outputs,

    name="LungAI_Final_Segmented_Hybrid_Channel_Attention"
)


# ============================================================
# 17. COMPILE
# ============================================================

model.compile(

    optimizer=tf.keras.optimizers.Adam(

        learning_rate=LEARNING_RATE

    ),

    loss="categorical_crossentropy",

    metrics=["accuracy"]
)


# ============================================================
# 18. MODEL SUMMARY
# ============================================================

print("\n" + "=" * 70)
print("FINAL MODEL CREATED")
print("=" * 70)

model.summary()


# ============================================================
# 19. CALLBACKS
# ============================================================

best_model_path = (

    MODEL_DIR
    / "lungai_final_segmented_hybrid_channel_attention_best.keras"
)


stage1_model_path = (

    MODEL_DIR
    / "lungai_final_segmented_hybrid_channel_attention_stage1.keras"
)


training_log_path = (

    OUTPUT_DIR
    / "lungai_final_segmented_hybrid_channel_attention_training.csv"
)


checkpoint = ModelCheckpoint(

    str(best_model_path),

    monitor="val_loss",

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

    str(training_log_path),

    append=False
)


# ============================================================
# 20. TRAIN
# ============================================================

print("\n" + "=" * 70)
print("STARTING FINAL TRAINING")
print("=" * 70)

print("Epochs:", EPOCHS)

print("Batch size:", BATCH_SIZE)

print("Learning rate:", LEARNING_RATE)

print("Training images:", train_generator.samples)

print("Validation images:", validation_generator.samples)

print("=" * 70)


history = model.fit(

    train_generator,

    validation_data=validation_generator,

    epochs=EPOCHS,

    class_weight=class_weights,

    callbacks=[
        checkpoint,
        early_stopping,
        reduce_lr,
        csv_logger
    ],

    verbose=1
)


# ============================================================
# 21. SAVE STAGE 1
# ============================================================

model.save(

    stage1_model_path

)


print(
    "\nStage-1 model saved:",
    stage1_model_path
)


# ============================================================
# 22. LOAD BEST MODEL
# ============================================================

print("\n" + "=" * 70)
print("LOADING BEST MODEL")
print("=" * 70)


best_model = tf.keras.models.load_model(

    best_model_path,

    compile=False,

    safe_mode=False
)


best_model.compile(

    optimizer=tf.keras.optimizers.Adam(

        learning_rate=LEARNING_RATE

    ),

    loss="categorical_crossentropy",

    metrics=["accuracy"]
)


# ============================================================
# 23. EVALUATION
# ============================================================

print("\n" + "=" * 70)
print("FINAL VALIDATION EVALUATION")
print("=" * 70)


validation_generator.reset()


evaluation = best_model.evaluate(

    validation_generator,

    verbose=1
)


val_loss = evaluation[0]

val_accuracy = evaluation[1]


print(
    f"\nValidation Loss: {val_loss:.4f}"
)

print(
    f"Validation Accuracy: {val_accuracy * 100:.2f}%"
)


# ============================================================
# 24. PREDICTIONS
# ============================================================

print("\nGenerating predictions...")


validation_generator.reset()


predictions = best_model.predict(

    validation_generator,

    verbose=1
)


predicted_classes = np.argmax(

    predictions,

    axis=1
)


true_classes = validation_generator.classes


# ============================================================
# 25. CLASSIFICATION REPORT
# ============================================================

print("\n" + "=" * 70)
print("CLASSIFICATION REPORT")
print("=" * 70)


report = classification_report(

    true_classes,

    predicted_classes,

    target_names=CLASS_NAMES,

    digits=4
)


print(report)


report_path = (

    OUTPUT_DIR
    / "final_segmented_classification_report.txt"
)


with open(report_path, "w") as f:

    f.write(report)


# ============================================================
# 26. CONFUSION MATRIX
# ============================================================

print("\n" + "=" * 70)
print("CONFUSION MATRIX")
print("=" * 70)


cm = confusion_matrix(

    true_classes,

    predicted_classes
)


print(cm)


cm_path = (

    OUTPUT_DIR
    / "final_segmented_confusion_matrix.csv"
)


pd.DataFrame(

    cm,

    index=CLASS_NAMES,

    columns=CLASS_NAMES

).to_csv(cm_path)


# ============================================================
# 27. SAVE PREDICTIONS
# ============================================================

prediction_df = pd.DataFrame({

    "true_class": [
        CLASS_NAMES[i]
        for i in true_classes
    ],

    "predicted_class": [
        CLASS_NAMES[i]
        for i in predicted_classes
    ],

    "confidence": np.max(
        predictions,
        axis=1
    )
})


predictions_path = (

    OUTPUT_DIR
    / "final_segmented_predictions.csv"
)


prediction_df.to_csv(

    predictions_path,

    index=False
)


# ============================================================
# 28. SAVE HISTORY
# ============================================================

history_df = pd.DataFrame(

    history.history
)


history_path = (

    OUTPUT_DIR
    / "final_segmented_training_history.csv"
)


history_df.to_csv(

    history_path,

    index=False
)


# ============================================================
# 29. FINAL SUMMARY
# ============================================================

print("\n" + "=" * 70)
print("FINAL TRAINING COMPLETE")
print("=" * 70)

print(
    f"Validation Accuracy: "
    f"{val_accuracy * 100:.2f}%"
)

print(
    f"Validation Loss: "
    f"{val_loss:.4f}"
)

print("\nBest model:")
print(best_model_path)

print("\nClassification report:")
print(report_path)

print("\nConfusion matrix:")
print(cm_path)

print("\nPredictions:")
print(predictions_path)

print("\nTraining history:")
print(history_path)

print("\nClass indices:")
print(class_indices_path)

print("\n" + "=" * 70)
print("NEXT: GRAD-CAM AND GRAD-CAM++")
print("=" * 70)