import cv2
import numpy as np
import tensorflow as tf
import matplotlib.pyplot as plt

from tensorflow.keras.models import load_model
from tensorflow.keras.preprocessing import image
from tensorflow.keras.applications.densenet import preprocess_input


# ============================================================
# CONFIGURATION
# ============================================================

MODEL_PATH = "models/densenet_v2_best.keras"

IMAGE_PATH = (
    r"data\COVID-19_Radiography_Dataset"
    r"\COVID-19_Radiography_Dataset"
    r"\Viral Pneumonia"
    r"\Viral Pneumonia-1.png"
)

CLASS_NAMES = [
    "COVID",
    "Lung_Opacity",
    "Normal",
    "Viral Pneumonia"
]

IMG_SIZE = 224

# DenseNet121 final convolutional feature layer
LAST_CONV_LAYER = "conv5_block16_concat"

OUTPUT_PATH = "outputs/gradcam_result.jpg"


# ============================================================
# LOAD MODEL
# ============================================================

print("\nLoading DenseNet121 model...")

model = load_model(
    MODEL_PATH
)

print("Model loaded successfully.")


# ============================================================
# LOAD IMAGE
# ============================================================

print("\nLoading image...")

img = image.load_img(
    IMAGE_PATH,
    target_size=(IMG_SIZE, IMG_SIZE)
)

img_array = image.img_to_array(
    img
)

img_array = np.expand_dims(
    img_array,
    axis=0
)

# IMPORTANT:
# Use DenseNet preprocessing
img_array = preprocess_input(
    img_array
)


# ============================================================
# PREDICTION
# ============================================================

print("\nRunning prediction...")

predictions = model.predict(
    img_array,
    verbose=0
)

predicted_class = np.argmax(
    predictions[0]
)

predicted_class_name = CLASS_NAMES[
    predicted_class
]

confidence = (
    predictions[0][predicted_class] * 100
)


# ============================================================
# PRINT PREDICTIONS
# ============================================================

print("\n========================================")
print("PREDICTION RESULTS")
print("========================================")

for i, probability in enumerate(predictions[0]):

    print(
        f"{CLASS_NAMES[i]:20s}: "
        f"{probability * 100:.2f}%"
    )


print(
    f"\nPredicted Class: "
    f"{predicted_class_name}"
)

print(
    f"Confidence: "
    f"{confidence:.2f}%"
)


# ============================================================
# CREATE GRAD-CAM MODEL
# ============================================================

print("\nCreating Grad-CAM model...")

grad_model = tf.keras.models.Model(
    inputs=model.inputs,
    outputs=[
        model.get_layer(
            LAST_CONV_LAYER
        ).output,
        model.output
    ]
)


# ============================================================
# COMPUTE GRADIENTS
# ============================================================

print("Computing Grad-CAM...")

with tf.GradientTape() as tape:

    conv_outputs, predictions = grad_model(
        img_array
    )

    class_score = predictions[
        :, predicted_class
    ]


# Calculate gradients
grads = tape.gradient(
    class_score,
    conv_outputs
)


# ============================================================
# GLOBAL AVERAGE POOLING OF GRADIENTS
# ============================================================

pooled_grads = tf.reduce_mean(
    grads,
    axis=(0, 1, 2)
)


# ============================================================
# EXTRACT FEATURE MAP
# ============================================================

conv_outputs = conv_outputs[0]


# ============================================================
# CREATE WEIGHTED ACTIVATION MAP
# ============================================================

heatmap = tf.reduce_sum(
    conv_outputs * pooled_grads,
    axis=-1
)


# ============================================================
# APPLY RELU
# ============================================================

heatmap = tf.maximum(
    heatmap,
    0
)


# ============================================================
# NORMALIZE HEATMAP
# ============================================================

heatmap = heatmap.numpy()

max_value = np.max(
    heatmap
)

if max_value != 0:

    heatmap = (
        heatmap / max_value
    )


# ============================================================
# LOAD ORIGINAL IMAGE
# ============================================================

original = cv2.imread(
    IMAGE_PATH
)

if original is None:

    raise FileNotFoundError(
        f"Could not load image: {IMAGE_PATH}"
    )


original = cv2.resize(
    original,
    (IMG_SIZE, IMG_SIZE)
)


# ============================================================
# RESIZE HEATMAP
# ============================================================

heatmap_resized = cv2.resize(
    heatmap,
    (IMG_SIZE, IMG_SIZE)
)


# ============================================================
# CONVERT HEATMAP TO COLOR
# ============================================================

heatmap_uint8 = np.uint8(
    255 * heatmap_resized
)

heatmap_color = cv2.applyColorMap(
    heatmap_uint8,
    cv2.COLORMAP_JET
)


# ============================================================
# CREATE OVERLAY
# ============================================================

overlay = cv2.addWeighted(
    original,
    0.6,
    heatmap_color,
    0.4,
    0
)


# ============================================================
# SAVE RESULT
# ============================================================

cv2.imwrite(
    OUTPUT_PATH,
    overlay
)

print(
    f"\nGrad-CAM saved to: "
    f"{OUTPUT_PATH}"
)


# ============================================================
# DISPLAY RESULTS
# ============================================================

plt.figure(
    figsize=(15, 5)
)


# Original image
plt.subplot(
    1,
    3,
    1
)

plt.imshow(
    cv2.cvtColor(
        original,
        cv2.COLOR_BGR2RGB
    )
)

plt.title(
    "Original X-ray"
)

plt.axis(
    "off"
)


# Heatmap
plt.subplot(
    1,
    3,
    2
)

plt.imshow(
    heatmap_resized,
    cmap="jet"
)

plt.title(
    "Grad-CAM Heatmap"
)

plt.axis(
    "off"
)


# Overlay
plt.subplot(
    1,
    3,
    3
)

plt.imshow(
    cv2.cvtColor(
        overlay,
        cv2.COLOR_BGR2RGB
    )
)

plt.title(
    f"{predicted_class_name} "
    f"({confidence:.2f}%)"
)

plt.axis(
    "off"
)


plt.tight_layout()

plt.show()


# ============================================================
# FINAL INFORMATION
# ============================================================

print("\n========================================")
print("EXPLAINABILITY SUMMARY")
print("========================================")

print(
    f"Predicted Disease: "
    f"{predicted_class_name}"
)

print(
    f"Confidence: "
    f"{confidence:.2f}%"
)

print(
    "\nGrad-CAM highlights image regions "
    "that contributed strongly to the model's "
    "prediction."
)

print(
    "\nNote: Grad-CAM is an explainability "
    "technique and does not constitute a "
    "clinical diagnosis."
)