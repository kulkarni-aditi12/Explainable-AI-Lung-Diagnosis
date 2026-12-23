import os
import json
import numpy as np
import tensorflow as tf
import matplotlib.pyplot as plt
import cv2


# ============================================================
# SETTINGS
# ============================================================

MODEL_PATH = "models/lungai_hybrid_final_best.keras"

DATASET_PATH = (
    "data/COVID-19_Radiography_Dataset/"
    "COVID-19_Radiography_Dataset"
)

OUTPUT_DIR = "outputs/gradcam_hybrid"

IMG_SIZE = 224

CLASS_NAMES = [
    "COVID",
    "Lung_Opacity",
    "Normal",
    "Viral Pneumonia"
]

os.makedirs(
    OUTPUT_DIR,
    exist_ok=True
)


# ============================================================
# LOAD HYBRID MODEL
# ============================================================

print("\nLoading Hybrid DenseNet121 + EfficientNetB0...")

model = tf.keras.models.load_model(
    MODEL_PATH,
    compile=False
)

print("Hybrid model loaded successfully.")


# ============================================================
# GET EXACT LAYERS FROM YOUR HYBRID MODEL
# ============================================================

densenet_preprocessing = model.get_layer(
    "densenet_preprocessing"
)

efficientnet_preprocessing = model.get_layer(
    "efficientnet_preprocessing"
)

densenet = model.get_layer(
    "densenet121"
)

efficientnet = model.get_layer(
    "efficientnetb0"
)

densenet_gap = model.get_layer(
    "densenet_gap"
)

efficientnet_gap = model.get_layer(
    "efficientnet_gap"
)

feature_fusion = model.get_layer(
    "feature_fusion"
)

fusion_batch_normalization = model.get_layer(
    "fusion_batch_normalization"
)

fusion_dense_512 = model.get_layer(
    "fusion_dense_512"
)

fusion_dropout_40 = model.get_layer(
    "fusion_dropout_40"
)

fusion_dense_256 = model.get_layer(
    "fusion_dense_256"
)

fusion_dropout_30 = model.get_layer(
    "fusion_dropout_30"
)

hybrid_prediction = model.get_layer(
    "hybrid_prediction"
)


# ============================================================
# GET FINAL CONVOLUTIONAL LAYERS
# ============================================================

dn_conv = densenet.get_layer(
    "conv5_block16_2_conv"
)

en_conv = efficientnet.get_layer(
    "top_conv"
)

print("\nGrad-CAM target layers:")
print(
    "DenseNet:",
    dn_conv.name
)

print(
    "EfficientNet:",
    en_conv.name
)


# ============================================================
# CREATE BRANCH MODELS
#
# These models expose:
#
# 1. Target convolutional activation
# 2. Branch output
#
# IMPORTANT:
# We do NOT use branch predictions.
# The final target will come from hybrid_prediction.
# ============================================================

dn_grad_model = tf.keras.models.Model(
    inputs=densenet.input,
    outputs=[
        dn_conv.output,
        densenet.output
    ]
)

en_grad_model = tf.keras.models.Model(
    inputs=efficientnet.input,
    outputs=[
        en_conv.output,
        efficientnet.output
    ]
)


# ============================================================
# LOAD IMAGE
# ============================================================

def load_image(image_path):

    image = tf.keras.utils.load_img(
        image_path,
        target_size=(
            IMG_SIZE,
            IMG_SIZE
        )
    )

    image_array = tf.keras.utils.img_to_array(
        image
    )

    image_array = np.expand_dims(
        image_array,
        axis=0
    )

    return image_array


# ============================================================
# EXACT HYBRID FORWARD PASS + GRADIENTS
#
# THIS IS THE IMPORTANT PART.
#
# The gradients are calculated from:
#
# final hybrid_prediction
#
# NOT from DenseNet prediction.
# NOT from EfficientNet prediction.
# ============================================================

def hybrid_gradcam(
    image_array
):

    image_tensor = tf.cast(
        image_array,
        tf.float32
    )

    with tf.GradientTape(
        persistent=True
    ) as tape:

        # ----------------------------------------------------
        # DENSENET PREPROCESSING
        # ----------------------------------------------------

        dn_input = densenet_preprocessing(
            image_tensor
        )

        # ----------------------------------------------------
        # EFFICIENTNET PREPROCESSING
        # ----------------------------------------------------

        en_input = efficientnet_preprocessing(
            image_tensor
        )

        # ----------------------------------------------------
        # DENSENET BRANCH
        # ----------------------------------------------------

        dn_activation, dn_output = dn_grad_model(
            dn_input,
            training=False
        )

        # ----------------------------------------------------
        # EFFICIENTNET BRANCH
        # ----------------------------------------------------

        en_activation, en_output = en_grad_model(
            en_input,
            training=False
        )

        # ----------------------------------------------------
        # GLOBAL AVERAGE POOLING
        # ----------------------------------------------------

        dn_features = densenet_gap(
            dn_output
        )

        en_features = efficientnet_gap(
            en_output
        )

        # ----------------------------------------------------
        # FEATURE FUSION
        # ----------------------------------------------------

        fused_features = feature_fusion(
            [
                dn_features,
                en_features
            ]
        )

        # ----------------------------------------------------
        # HYBRID CLASSIFIER
        # ----------------------------------------------------

        x = fusion_batch_normalization(
            fused_features,
            training=False
        )

        x = fusion_dense_512(
            x
        )

        x = fusion_dropout_40(
            x,
            training=False
        )

        x = fusion_dense_256(
            x
        )

        x = fusion_dropout_30(
            x,
            training=False
        )

        # ----------------------------------------------------
        # FINAL HYBRID PREDICTION
        # ----------------------------------------------------

        final_prediction = hybrid_prediction(
            x
        )

        # ----------------------------------------------------
        # SELECT PREDICTED CLASS
        # ----------------------------------------------------

        predicted_index = tf.argmax(
            final_prediction[0]
        )

        predicted_index = tf.cast(
            predicted_index,
            tf.int32
        )

        class_score = final_prediction[
            0,
            predicted_index
        ]

    # ========================================================
    # GRADIENTS OF FINAL HYBRID PREDICTION
    # ========================================================

    dn_gradients = tape.gradient(
        class_score,
        dn_activation
    )

    en_gradients = tape.gradient(
        class_score,
        en_activation
    )

    del tape

    # ========================================================
    # DENSENET GRAD-CAM
    # ========================================================

    dn_weights = tf.reduce_mean(
        dn_gradients,
        axis=(1, 2)
    )

    dn_activation = dn_activation[0]

    dn_weights = dn_weights[0]

    dn_heatmap = tf.reduce_sum(
        dn_activation * dn_weights,
        axis=-1
    )

    dn_heatmap = tf.maximum(
        dn_heatmap,
        0
    )

    dn_heatmap = dn_heatmap.numpy()

    # ========================================================
    # EFFICIENTNET GRAD-CAM
    # ========================================================

    en_weights = tf.reduce_mean(
        en_gradients,
        axis=(1, 2)
    )

    en_activation = en_activation[0]

    en_weights = en_weights[0]

    en_heatmap = tf.reduce_sum(
        en_activation * en_weights,
        axis=-1
    )

    en_heatmap = tf.maximum(
        en_heatmap,
        0
    )

    en_heatmap = en_heatmap.numpy()

    # ========================================================
    # NORMALIZE EACH BRANCH
    # ========================================================

    dn_max = np.max(dn_heatmap)

    if dn_max > 0:
        dn_heatmap = (
            dn_heatmap /
            dn_max
        )

    en_max = np.max(en_heatmap)

    if en_max > 0:
        en_heatmap = (
            en_heatmap /
            en_max
        )

    # ========================================================
    # RESIZE
    # ========================================================

    dn_heatmap = cv2.resize(
        dn_heatmap,
        (
            IMG_SIZE,
            IMG_SIZE
        )
    )

    en_heatmap = cv2.resize(
        en_heatmap,
        (
            IMG_SIZE,
            IMG_SIZE
        )
    )

    # ========================================================
    # ONE COMBINED HYBRID GRAD-CAM
    # ========================================================

    hybrid_heatmap = (
        dn_heatmap +
        en_heatmap
    ) / 2.0

    hybrid_heatmap = np.maximum(
        hybrid_heatmap,
        0
    )

    maximum = np.max(
        hybrid_heatmap
    )

    if maximum > 0:

        hybrid_heatmap = (
            hybrid_heatmap /
            maximum
        )

    # ========================================================
    # RETURN
    # ========================================================

    prediction = final_prediction[0].numpy()

    predicted_index = int(
        predicted_index.numpy()
    )

    predicted_class = CLASS_NAMES[
        predicted_index
    ]

    confidence = float(
        prediction[predicted_index]
    )

    return (
        hybrid_heatmap,
        predicted_index,
        predicted_class,
        confidence,
        prediction
    )


# ============================================================
# SAVE VISUALIZATION
# ============================================================

def save_result(
    image_path,
    heatmap,
    predicted_class,
    confidence
):

    # --------------------------------------------------------
    # ORIGINAL IMAGE
    # --------------------------------------------------------

    original = cv2.imread(
        image_path
    )

    original = cv2.cvtColor(
        original,
        cv2.COLOR_BGR2RGB
    )

    original = cv2.resize(
        original,
        (
            IMG_SIZE,
            IMG_SIZE
        )
    )

    # --------------------------------------------------------
    # HEATMAP
    # --------------------------------------------------------

    heatmap_uint8 = np.uint8(
        255 * heatmap
    )

    colored_heatmap = cv2.applyColorMap(
        heatmap_uint8,
        cv2.COLORMAP_JET
    )

    colored_heatmap = cv2.cvtColor(
        colored_heatmap,
        cv2.COLOR_BGR2RGB
    )

    # --------------------------------------------------------
    # OVERLAY
    # --------------------------------------------------------

    overlay = cv2.addWeighted(
        original,
        0.55,
        colored_heatmap,
        0.45,
        0
    )

    # --------------------------------------------------------
    # OUTPUT NAME
    # --------------------------------------------------------

    filename = os.path.splitext(
        os.path.basename(
            image_path
        )
    )[0]

    output_path = os.path.join(
        OUTPUT_DIR,
        filename +
        "_hybrid_gradcam_FINAL.png"
    )

    # --------------------------------------------------------
    # PLOT
    # --------------------------------------------------------

    plt.figure(
        figsize=(15, 5)
    )

    plt.subplot(
        1,
        3,
        1
    )

    plt.imshow(
        original
    )

    plt.title(
        "Original X-ray"
    )

    plt.axis(
        "off"
    )

    plt.subplot(
        1,
        3,
        2
    )

    plt.imshow(
        heatmap,
        cmap="jet"
    )

    plt.title(
        "Hybrid Grad-CAM"
    )

    plt.axis(
        "off"
    )

    plt.subplot(
        1,
        3,
        3
    )

    plt.imshow(
        overlay
    )

    plt.title(
        f"Prediction: {predicted_class}\n"
        f"Confidence: {confidence * 100:.2f}%"
    )

    plt.axis(
        "off"
    )

    plt.tight_layout()

    plt.savefig(
        output_path,
        dpi=200,
        bbox_inches="tight"
    )

    plt.close()

    return output_path


# ============================================================
# FIND ONE IMAGE FROM EACH CLASS
# ============================================================

def find_sample_images():

    samples = []

    for class_name in CLASS_NAMES:

        class_folder = os.path.join(
            DATASET_PATH,
            class_name
        )

        if not os.path.exists(
            class_folder
        ):

            print(
                "WARNING: Folder not found:",
                class_folder
            )

            continue

        image_files = []

        for filename in os.listdir(
            class_folder
        ):

            if filename.lower().endswith(
                (
                    ".jpg",
                    ".jpeg",
                    ".png"
                )
            ):

                image_files.append(
                    os.path.join(
                        class_folder,
                        filename
                    )
                )

        image_files.sort()

        if image_files:

            samples.append(
                image_files[0]
            )

    return samples


# ============================================================
# MAIN
# ============================================================

print("\nFinding sample X-rays...")

sample_images = find_sample_images()

print(
    f"Found {len(sample_images)} images."
)


results = []


for image_path in sample_images:

    print("\n" + "=" * 75)

    print(
        "Processing:",
        image_path
    )

    # --------------------------------------------------------
    # LOAD
    # --------------------------------------------------------

    image_array = load_image(
        image_path
    )

    # --------------------------------------------------------
    # FINAL HYBRID GRAD-CAM
    # --------------------------------------------------------

    (
        heatmap,
        predicted_index,
        predicted_class,
        confidence,
        prediction
    ) = hybrid_gradcam(
        image_array
    )

    # --------------------------------------------------------
    # PRINT PREDICTION
    # --------------------------------------------------------

    print(
        "\nFINAL HYBRID PREDICTION"
    )

    print(
        "Predicted class:",
        predicted_class
    )

    print(
        "Confidence:",
        f"{confidence * 100:.2f}%"
    )

    print(
        "\nClass probabilities:"
    )

    for i, class_name in enumerate(
        CLASS_NAMES
    ):

        print(
            f"{class_name}: "
            f"{prediction[i] * 100:.2f}%"
        )

    # --------------------------------------------------------
    # SAVE VISUALIZATION
    # --------------------------------------------------------

    output_path = save_result(
        image_path,
        heatmap,
        predicted_class,
        confidence
    )

    print(
        "\nSaved:",
        output_path
    )

    # --------------------------------------------------------
    # SAVE RESULT
    # --------------------------------------------------------

    results.append(
        {
            "image": image_path,
            "predicted_class": predicted_class,
            "confidence": confidence,
            "probabilities": {
                CLASS_NAMES[i]: float(
                    prediction[i]
                )
                for i in range(
                    len(CLASS_NAMES)
                )
            },
            "gradcam_output": output_path
        }
    )


# ============================================================
# SAVE JSON
# ============================================================

json_path = os.path.join(
    OUTPUT_DIR,
    "gradcam_results_FINAL.json"
)

with open(
    json_path,
    "w"
) as f:

    json.dump(
        results,
        f,
        indent=4
    )


# ============================================================
# DONE
# ============================================================

print("\n" + "=" * 75)

print(
    "FINAL HYBRID GRAD-CAM COMPLETED"
)

print(
    "Output folder:",
    OUTPUT_DIR
)

print(
    "JSON report:",
    json_path
)

print("=" * 75)