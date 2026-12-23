import numpy as np

from tensorflow.keras.models import load_model
from tensorflow.keras.preprocessing import image


# ============================================================
# CONFIGURATION
# ============================================================

MODEL_PATH = "models/lungai_hybrid_final_best.keras"

IMAGE_PATH = r"images\Lung_Opacity-1.png"

CLASS_NAMES = [
    "COVID",
    "Lung_Opacity",
    "Normal",
    "Viral Pneumonia"
]


# ============================================================
# LOAD MODEL
# ============================================================

print("\nLoading Hybrid model...")

model = load_model(MODEL_PATH)

print("Hybrid model loaded successfully.")


# ============================================================
# LOAD IMAGE
# ============================================================

img = image.load_img(
    IMAGE_PATH,
    target_size=(224, 224)
)

img_array = image.img_to_array(img)

img_array = np.expand_dims(
    img_array,
    axis=0
)


# ============================================================
# PREDICTION
# ============================================================

pred = model.predict(
    img_array,
    verbose=0
)


# ============================================================
# RESULTS
# ============================================================

print("\n" + "=" * 55)
print("LungAI - Hybrid Model Prediction")
print("=" * 55)

print("\nClass Probabilities:")

for i, probability in enumerate(pred[0]):

    print(
        f"{CLASS_NAMES[i]:20s}: "
        f"{probability * 100:.2f}%"
    )


predicted_class = np.argmax(pred[0])

confidence = pred[0][predicted_class] * 100


print("\n" + "-" * 55)

print(
    f"Final Prediction : "
    f"{CLASS_NAMES[predicted_class]}"
)

print(
    f"Confidence       : "
    f"{confidence:.2f}%"
)

print("=" * 55)