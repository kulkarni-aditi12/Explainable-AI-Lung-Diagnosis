import numpy as np
from tensorflow.keras.models import load_model
from tensorflow.keras.preprocessing import image


# ============================================================
# CONFIGURATION
# ============================================================

MODEL_PATH = "models/lungai_hybrid_final_best.keras"

CLASS_NAMES = [
    "COVID",
    "Lung_Opacity",
    "Normal",
    "Viral Pneumonia"
]

TEST_IMAGES = {
    "COVID": r"data\COVID-19_Radiography_Dataset\COVID-19_Radiography_Dataset\COVID\COVID-1.png",

    "Lung_Opacity": r"data\COVID-19_Radiography_Dataset\COVID-19_Radiography_Dataset\Lung_Opacity\Lung_Opacity-1.png",

    "Normal": r"data\COVID-19_Radiography_Dataset\COVID-19_Radiography_Dataset\Normal\Normal-1.png",

    "Viral Pneumonia": r"data\COVID-19_Radiography_Dataset\COVID-19_Radiography_Dataset\Viral Pneumonia\Viral Pneumonia-1.png"
}


# ============================================================
# LOAD MODEL
# ============================================================

print("\nLoading Hybrid model...")

model = load_model(MODEL_PATH)

print("Hybrid model loaded successfully.")


# ============================================================
# TEST EACH IMAGE
# ============================================================

print("\n" + "=" * 65)
print("LungAI - HYBRID MODEL SANITY TEST")
print("=" * 65)


correct = 0
total = len(TEST_IMAGES)


for actual_class, image_path in TEST_IMAGES.items():

    img = image.load_img(
        image_path,
        target_size=(224, 224)
    )

    img_array = image.img_to_array(img)

    img_array = np.expand_dims(
        img_array,
        axis=0
    )

    pred = model.predict(
        img_array,
        verbose=0
    )

    predicted_index = np.argmax(pred[0])

    predicted_class = CLASS_NAMES[predicted_index]

    confidence = pred[0][predicted_index] * 100

    is_correct = predicted_class == actual_class

    if is_correct:
        correct += 1

    print("\nActual     :", actual_class)
    print("Predicted  :", predicted_class)
    print("Confidence :", f"{confidence:.2f}%")
    print("Result     :", "CORRECT" if is_correct else "INCORRECT")

    print("\nProbabilities:")

    for i, probability in enumerate(pred[0]):

        print(
            f"  {CLASS_NAMES[i]:20s} "
            f"{probability * 100:6.2f}%"
        )

    print("-" * 65)


# ============================================================
# SUMMARY
# ============================================================

accuracy = (correct / total) * 100

print("\n" + "=" * 65)
print("SANITY TEST SUMMARY")
print("=" * 65)

print(f"Correct predictions : {correct}/{total}")
print(f"Sanity test accuracy: {accuracy:.2f}%")

print("=" * 65)