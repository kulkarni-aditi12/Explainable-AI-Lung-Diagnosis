import numpy as np

from sklearn.utils.class_weight import compute_class_weight

from tensorflow.keras.preprocessing.image import ImageDataGenerator
from tensorflow.keras.applications.densenet import preprocess_input

from tensorflow.keras.models import load_model
from tensorflow.keras.optimizers import Adam

from tensorflow.keras.callbacks import (
    ModelCheckpoint,
    EarlyStopping,
    ReduceLROnPlateau
)

# =====================================
# DATASET
# =====================================

DATA_PATH = r"data\COVID-19_Radiography_Dataset\COVID-19_Radiography_Dataset"

IMG_SIZE = 224
BATCH_SIZE = 32

# =====================================
# DATA GENERATORS
# =====================================

train_datagen = ImageDataGenerator(
    preprocessing_function=preprocess_input,
    validation_split=0.2
)

val_datagen = ImageDataGenerator(
    preprocessing_function=preprocess_input,
    validation_split=0.2
)

# =====================================
# LOAD DATA
# =====================================

train_data = train_datagen.flow_from_directory(
    DATA_PATH,
    target_size=(IMG_SIZE, IMG_SIZE),
    batch_size=BATCH_SIZE,
    subset="training",
    class_mode="categorical",
    classes=[
        "COVID",
        "Lung_Opacity",
        "Normal",
        "Viral Pneumonia"
    ]
)

val_data = val_datagen.flow_from_directory(
    DATA_PATH,
    target_size=(IMG_SIZE, IMG_SIZE),
    batch_size=BATCH_SIZE,
    subset="validation",
    class_mode="categorical",
    classes=[
        "COVID",
        "Lung_Opacity",
        "Normal",
        "Viral Pneumonia"
    ]
)

# =====================================
# CLASS WEIGHTS
# =====================================

labels = train_data.classes

class_weights = compute_class_weight(
    class_weight="balanced",
    classes=np.unique(labels),
    y=labels
)

class_weights = dict(enumerate(class_weights))

print("\nClass Weights:")
print(class_weights)

# =====================================
# LOAD PREVIOUS BEST MODEL
# =====================================

model = load_model(
    "models/densenet_finetuned_best.keras"
)

# =====================================
# UNFREEZE MORE LAYERS
# =====================================

for layer in model.layers:
    layer.trainable = True

for layer in model.layers[:350]:
    layer.trainable = False

print(
    "\nTrainable Layers:",
    sum(layer.trainable for layer in model.layers)
)

# =====================================
# COMPILE
# =====================================

model.compile(
    optimizer=Adam(1e-5),
    loss="categorical_crossentropy",
    metrics=["accuracy"]
)

# =====================================
# CALLBACKS
# =====================================

checkpoint = ModelCheckpoint(
    "models/densenet_v2_best.keras",
    monitor="val_accuracy",
    save_best_only=True,
    verbose=1
)

early_stop = EarlyStopping(
    monitor="val_accuracy",
    patience=2,
    restore_best_weights=True,
    verbose=1
)

reduce_lr = ReduceLROnPlateau(
    monitor="val_loss",
    factor=0.3,
    patience=1,
    verbose=1
)

# =====================================
# TRAIN
# =====================================

history = model.fit(
    train_data,
    validation_data=val_data,
    epochs=3,
    class_weight=class_weights,
    callbacks=[
        checkpoint,
        early_stop,
        reduce_lr
    ]
)

# =====================================
# SAVE
# =====================================

model.save(
    "models/densenet_v2_final.keras"
)

print("\nFine Tuning V2 Complete")