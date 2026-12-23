import os
import cv2
import numpy as np
import tensorflow as tf
import matplotlib.pyplot as plt

from tensorflow.keras.models import load_model
from tensorflow.keras.preprocessing import image


# ============================================================
# CONFIGURATION
# ============================================================

MODEL_PATH = "models/lungai_hybrid_final_best.keras"

IMG_PATH = r"data\COVID-19_Radiography_Dataset\COVID-19_Radiography_Dataset\Lung_Opacity\Lung_Opacity-7.png"

OUTPUT_DIR = "outputs"

IMG_SIZE = 224

CLASS_NAMES = [
    "COVID",
    "Lung_Opacity",
    "Normal",
    "Viral Pneumonia"
]


# ============================================================
# OUTPUT DIRECTORY
# ============================================================

os.makedirs(
    OUTPUT_DIR,
    exist_ok=True
)


# ============================================================
# LOAD MODEL
# ============================================================

print("\nLoading Hybrid model...")

model = load_model(
    MODEL_PATH
)

print("Hybrid model loaded successfully.")


# ============================================================
# LOAD IMAGE
# ============================================================

print("\nLoading image...")

original_pil = image.load_img(
    IMG_PATH,
    target_size=(IMG_SIZE, IMG_SIZE)
)

original_rgb = image.img_to_array(
    original_pil
).astype("float32")


# ============================================================
# PREPROCESSING
# ============================================================

img_array = np.expand_dims(
    original_rgb,
    axis=0
)

# Keep the same preprocessing used by your
# working hybrid prediction.
img_array = img_array / 255.0


# ============================================================
# PREDICTION
# ============================================================

print("\nGenerating prediction...")

predictions = model.predict(
    img_array,
    verbose=1
)

pred_class = int(
    np.argmax(predictions[0])
)

predicted_name = CLASS_NAMES[
    pred_class
]

confidence = (
    predictions[0][pred_class] * 100
)


# ============================================================
# PRINT PREDICTION
# ============================================================

print("\n==========================================")
print("HYBRID MODEL PREDICTION")
print("==========================================")

for i, class_name in enumerate(
    CLASS_NAMES
):

    print(
        f"{class_name:<20}: "
        f"{predictions[0][i] * 100:.2f}%"
    )

print("------------------------------------------")

print(
    f"Predicted Class      : {predicted_name}"
)

print(
    f"Confidence           : {confidence:.2f}%"
)


# ============================================================
# GET HYBRID MODEL COMPONENTS
# ============================================================

densenet = model.get_layer(
    "densenet121"
)

efficientnet = model.get_layer(
    "efficientnetb0"
)

densenet_preprocessing = model.get_layer(
    "densenet_preprocessing"
)

efficientnet_preprocessing = model.get_layer(
    "efficientnet_preprocessing"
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

fusion_bn = model.get_layer(
    "fusion_batch_normalization"
)

dense_512 = model.get_layer(
    "fusion_dense_512"
)

dropout_40 = model.get_layer(
    "fusion_dropout_40"
)

dense_256 = model.get_layer(
    "fusion_dense_256"
)

dropout_30 = model.get_layer(
    "fusion_dropout_30"
)

prediction_layer = model.get_layer(
    "hybrid_prediction"
)


# ============================================================
# FIND LAST 4D FEATURE LAYER
# ============================================================

def find_last_4d_layer(backbone):

    for layer in reversed(
        backbone.layers
    ):

        try:

            shape = layer.output.shape

            if (
                len(shape) == 4
                and shape[1] is not None
                and shape[2] is not None
            ):

                return layer

        except Exception:

            continue

    raise ValueError(
        "Could not find a valid 4D feature layer."
    )


# ============================================================
# GET FEATURE LAYERS
# ============================================================

densenet_feature_layer = (
    find_last_4d_layer(
        densenet
    )
)

efficientnet_feature_layer = (
    find_last_4d_layer(
        efficientnet
    )
)


print("\n==========================================")
print("XAI FEATURE LAYERS")
print("==========================================")

print(
    "DenseNet121 feature layer :",
    densenet_feature_layer.name
)

print(
    "DenseNet121 feature shape :",
    densenet_feature_layer.output.shape
)

print(
    "EfficientNetB0 feature layer :",
    efficientnet_feature_layer.name
)

print(
    "EfficientNetB0 feature shape :",
    efficientnet_feature_layer.output.shape
)


# ============================================================
# GRAD-CAM++ FOR DENSENET BRANCH
# ============================================================

def gradcam_pp_densenet(
    image_tensor,
    class_index
):

    print(
        "\nGenerating DenseNet121 Grad-CAM++..."
    )

    # --------------------------------------------------------
    # Inner DenseNet model
    # --------------------------------------------------------

    dense_feature_model = tf.keras.Model(
        inputs=densenet.input,
        outputs=[
            densenet_feature_layer.output,
            densenet.output
        ]
    )

    # --------------------------------------------------------
    # Gradient computation
    # --------------------------------------------------------

    with tf.GradientTape(
        persistent=True
    ) as tape3:

        with tf.GradientTape(
            persistent=True
        ) as tape2:

            with tf.GradientTape(
                persistent=True
            ) as tape1:

                # DenseNet preprocessing
                dense_input = (
                    densenet_preprocessing(
                        image_tensor,
                        training=False
                    )
                )

                # Watch branch input
                tape1.watch(
                    dense_input
                )

                tape2.watch(
                    dense_input
                )

                tape3.watch(
                    dense_input
                )

                # DenseNet features
                activations, dense_output = (
                    dense_feature_model(
                        dense_input,
                        training=False
                    )
                )

                # ------------------------------------------------
                # EfficientNet branch
                # ------------------------------------------------

                efficient_input = (
                    efficientnet_preprocessing(
                        image_tensor,
                        training=False
                    )
                )

                efficient_output = (
                    efficientnet(
                        efficient_input,
                        training=False
                    )
                )

                # ------------------------------------------------
                # GAP
                # ------------------------------------------------

                dense_features = (
                    densenet_gap(
                        dense_output
                    )
                )

                efficient_features = (
                    efficientnet_gap(
                        efficient_output
                    )
                )

                # ------------------------------------------------
                # Hybrid fusion
                # ------------------------------------------------

                fused = feature_fusion(
                    [
                        dense_features,
                        efficient_features
                    ]
                )

                fused = fusion_bn(
                    fused,
                    training=False
                )

                fused = dense_512(
                    fused
                )

                fused = dropout_40(
                    fused,
                    training=False
                )

                fused = dense_256(
                    fused
                )

                fused = dropout_30(
                    fused,
                    training=False
                )

                final_output = prediction_layer(
                    fused
                )

                # Selected final hybrid class
                score = final_output[
                    :,
                    class_index
                ]

            first = tape1.gradient(
                score,
                activations
            )

        second = tape2.gradient(
            first,
            activations
        )

    third = tape3.gradient(
        second,
        activations
    )

    del tape1
    del tape2
    del tape3

    # --------------------------------------------------------
    # Check gradients
    # --------------------------------------------------------

    if first is None:

        raise RuntimeError(
            "DenseNet first-order gradient is None."
        )

    # --------------------------------------------------------
    # Grad-CAM fallback
    # --------------------------------------------------------

    if (
        second is None
        or third is None
    ):

        print(
            "Higher-order gradients unavailable."
        )

        print(
            "Using first-order Grad-CAM fallback."
        )

        activation_values = (
            activations[0]
        )

        gradients = (
            first[0]
        )

        weights = tf.reduce_mean(
            gradients,
            axis=(0, 1)
        )

        cam = tf.reduce_sum(
            activation_values
            *
            weights[
                tf.newaxis,
                tf.newaxis,
                :
            ],
            axis=-1
        )

        heatmap = cam.numpy()

    else:

        # ----------------------------------------------------
        # Remove batch dimension
        # ----------------------------------------------------

        activation_values = (
            activations[0]
        )

        first = first[0]
        second = second[0]
        third = third[0]

        # ----------------------------------------------------
        # Grad-CAM++ alpha
        # ----------------------------------------------------

        activation_sum = tf.reduce_sum(
            activation_values,
            axis=(0, 1)
        )

        alpha_num = second

        alpha_den = (
            2.0 * second
            +
            third
            *
            activation_sum[
                tf.newaxis,
                tf.newaxis,
                :
            ]
        )

        alpha_den = tf.where(
            tf.abs(alpha_den) > 1e-8,
            alpha_den,
            tf.ones_like(alpha_den)
        )

        alpha = (
            alpha_num
            /
            (
                alpha_den
                + 1e-8
            )
        )

        positive_gradients = tf.maximum(
            first,
            0.0
        )

        weights = tf.reduce_sum(
            alpha
            *
            positive_gradients,
            axis=(0, 1)
        )

        cam = tf.reduce_sum(
            activation_values
            *
            weights[
                tf.newaxis,
                tf.newaxis,
                :
            ],
            axis=-1
        )

        heatmap = cam.numpy()

    # --------------------------------------------------------
    # ReLU
    # --------------------------------------------------------

    heatmap = np.maximum(
        heatmap,
        0
    )

    # --------------------------------------------------------
    # Normalize
    # --------------------------------------------------------

    max_value = np.max(
        heatmap
    )

    if max_value > 0:

        heatmap = (
            heatmap
            /
            max_value
        )

    else:

        heatmap = np.zeros_like(
            heatmap
        )

    # --------------------------------------------------------
    # Resize
    # --------------------------------------------------------

    heatmap = cv2.resize(
        heatmap,
        (IMG_SIZE, IMG_SIZE),
        interpolation=cv2.INTER_CUBIC
    )

    # --------------------------------------------------------
    # Smooth small noisy activations
    # --------------------------------------------------------

    heatmap = cv2.GaussianBlur(
        heatmap,
        (11, 11),
        0
    )

    # --------------------------------------------------------
    # Final normalization
    # --------------------------------------------------------

    max_value = np.max(
        heatmap
    )

    if max_value > 0:

        heatmap = (
            heatmap
            /
            max_value
        )

    return heatmap


# ============================================================
# GRAD-CAM++ FOR EFFICIENTNET BRANCH
# ============================================================

def gradcam_pp_efficientnet(
    image_tensor,
    class_index
):

    print(
        "\nGenerating EfficientNetB0 Grad-CAM++..."
    )

    # --------------------------------------------------------
    # Inner EfficientNet model
    # --------------------------------------------------------

    efficient_feature_model = tf.keras.Model(
        inputs=efficientnet.input,
        outputs=[
            efficientnet_feature_layer.output,
            efficientnet.output
        ]
    )

    # --------------------------------------------------------
    # Gradient computation
    # --------------------------------------------------------

    with tf.GradientTape(
        persistent=True
    ) as tape3:

        with tf.GradientTape(
            persistent=True
        ) as tape2:

            with tf.GradientTape(
                persistent=True
            ) as tape1:

                # EfficientNet preprocessing
                efficient_input = (
                    efficientnet_preprocessing(
                        image_tensor,
                        training=False
                    )
                )

                tape1.watch(
                    efficient_input
                )

                tape2.watch(
                    efficient_input
                )

                tape3.watch(
                    efficient_input
                )

                # EfficientNet features
                activations, efficient_output = (
                    efficient_feature_model(
                        efficient_input,
                        training=False
                    )
                )

                # ------------------------------------------------
                # DenseNet branch
                # ------------------------------------------------

                dense_input = (
                    densenet_preprocessing(
                        image_tensor,
                        training=False
                    )
                )

                dense_output = (
                    densenet(
                        dense_input,
                        training=False
                    )
                )

                # ------------------------------------------------
                # GAP
                # ------------------------------------------------

                dense_features = (
                    densenet_gap(
                        dense_output
                    )
                )

                efficient_features = (
                    efficientnet_gap(
                        efficient_output
                    )
                )

                # ------------------------------------------------
                # Hybrid fusion
                # ------------------------------------------------

                fused = feature_fusion(
                    [
                        dense_features,
                        efficient_features
                    ]
                )

                fused = fusion_bn(
                    fused,
                    training=False
                )

                fused = dense_512(
                    fused
                )

                fused = dropout_40(
                    fused,
                    training=False
                )

                fused = dense_256(
                    fused
                )

                fused = dropout_30(
                    fused,
                    training=False
                )

                final_output = prediction_layer(
                    fused
                )

                # Selected final hybrid class
                score = final_output[
                    :,
                    class_index
                ]

            first = tape1.gradient(
                score,
                activations
            )

        second = tape2.gradient(
            first,
            activations
        )

    third = tape3.gradient(
        second,
        activations
    )

    del tape1
    del tape2
    del tape3

    # --------------------------------------------------------
    # Check gradients
    # --------------------------------------------------------

    if first is None:

        raise RuntimeError(
            "EfficientNet first-order gradient is None."
        )

    # --------------------------------------------------------
    # Grad-CAM fallback
    # --------------------------------------------------------

    if (
        second is None
        or third is None
    ):

        print(
            "Higher-order gradients unavailable."
        )

        print(
            "Using first-order Grad-CAM fallback."
        )

        activation_values = (
            activations[0]
        )

        gradients = (
            first[0]
        )

        weights = tf.reduce_mean(
            gradients,
            axis=(0, 1)
        )

        cam = tf.reduce_sum(
            activation_values
            *
            weights[
                tf.newaxis,
                tf.newaxis,
                :
            ],
            axis=-1
        )

        heatmap = cam.numpy()

    else:

        # ----------------------------------------------------
        # Remove batch dimension
        # ----------------------------------------------------

        activation_values = (
            activations[0]
        )

        first = first[0]
        second = second[0]
        third = third[0]

        # ----------------------------------------------------
        # Grad-CAM++ alpha
        # ----------------------------------------------------

        activation_sum = tf.reduce_sum(
            activation_values,
            axis=(0, 1)
        )

        alpha_num = second

        alpha_den = (
            2.0 * second
            +
            third
            *
            activation_sum[
                tf.newaxis,
                tf.newaxis,
                :
            ]
        )

        alpha_den = tf.where(
            tf.abs(alpha_den) > 1e-8,
            alpha_den,
            tf.ones_like(alpha_den)
        )

        alpha = (
            alpha_num
            /
            (
                alpha_den
                + 1e-8
            )
        )

        positive_gradients = tf.maximum(
            first,
            0.0
        )

        weights = tf.reduce_sum(
            alpha
            *
            positive_gradients,
            axis=(0, 1)
        )

        cam = tf.reduce_sum(
            activation_values
            *
            weights[
                tf.newaxis,
                tf.newaxis,
                :
            ],
            axis=-1
        )

        heatmap = cam.numpy()

    # --------------------------------------------------------
    # ReLU
    # --------------------------------------------------------

    heatmap = np.maximum(
        heatmap,
        0
    )

    # --------------------------------------------------------
    # Normalize
    # --------------------------------------------------------

    max_value = np.max(
        heatmap
    )

    if max_value > 0:

        heatmap = (
            heatmap
            /
            max_value
        )

    else:

        heatmap = np.zeros_like(
            heatmap
        )

    # --------------------------------------------------------
    # Resize
    # --------------------------------------------------------

    heatmap = cv2.resize(
        heatmap,
        (IMG_SIZE, IMG_SIZE),
        interpolation=cv2.INTER_CUBIC
    )

    # --------------------------------------------------------
    # Smooth noisy activation
    # --------------------------------------------------------

    heatmap = cv2.GaussianBlur(
        heatmap,
        (11, 11),
        0
    )

    # --------------------------------------------------------
    # Final normalization
    # --------------------------------------------------------

    max_value = np.max(
        heatmap
    )

    if max_value > 0:

        heatmap = (
            heatmap
            /
            max_value
        )

    return heatmap


# ============================================================
# GENERATE BOTH GRAD-CAM++ MAPS
# ============================================================

densenet_heatmap = (
    gradcam_pp_densenet(
        img_array,
        pred_class
    )
)

efficientnet_heatmap = (
    gradcam_pp_efficientnet(
        img_array,
        pred_class
    )
)


# ============================================================
# CALCULATE BRANCH CONTRIBUTION
# ============================================================

print(
    "\nCalculating branch contributions..."
)


def calculate_branch_contribution(
    image_tensor,
    class_index
):

    with tf.GradientTape() as tape:

        tape.watch(
            image_tensor
        )

        dense_input = (
            densenet_preprocessing(
                image_tensor,
                training=False
            )
        )

        efficient_input = (
            efficientnet_preprocessing(
                image_tensor,
                training=False
            )
        )

        dense_output = (
            densenet(
                dense_input,
                training=False
            )
        )

        efficient_output = (
            efficientnet(
                efficient_input,
                training=False
            )
        )

        dense_features = (
            densenet_gap(
                dense_output
            )
        )

        efficient_features = (
            efficientnet_gap(
                efficient_output
            )
        )

        fused = feature_fusion(
            [
                dense_features,
                efficient_features
            ]
        )

        fused = fusion_bn(
            fused,
            training=False
        )

        fused = dense_512(
            fused
        )

        fused = dropout_40(
            fused,
            training=False
        )

        fused = dense_256(
            fused
        )

        fused = dropout_30(
            fused,
            training=False
        )

        final_output = prediction_layer(
            fused
        )

        score = final_output[
            :,
            class_index
        ]

    dense_gradient = tape.gradient(
        score,
        dense_features
    )

    efficient_gradient = tape.gradient(
        score,
        efficient_features
    ) if False else None

    # Separate calculation for efficient branch
    with tf.GradientTape() as tape_dense:

        tape_dense.watch(
            dense_features
        )

        fusion_dense = feature_fusion(
            [
                dense_features,
                efficient_features
            ]
        )

        fusion_dense = fusion_bn(
            fusion_dense,
            training=False
        )

        fusion_dense = dense_512(
            fusion_dense
        )

        fusion_dense = dropout_40(
            fusion_dense,
            training=False
        )

        fusion_dense = dense_256(
            fusion_dense
        )

        fusion_dense = dropout_30(
            fusion_dense,
            training=False
        )

        output_dense = prediction_layer(
            fusion_dense
        )

        score_dense = output_dense[
            :,
            class_index
        ]

    dense_gradient = tape_dense.gradient(
        score_dense,
        dense_features
    )

    with tf.GradientTape() as tape_efficient:

        tape_efficient.watch(
            efficient_features
        )

        fusion_efficient = feature_fusion(
            [
                dense_features,
                efficient_features
            ]
        )

        fusion_efficient = fusion_bn(
            fusion_efficient,
            training=False
        )

        fusion_efficient = dense_512(
            fusion_efficient
        )

        fusion_efficient = dropout_40(
            fusion_efficient,
            training=False
        )

        fusion_efficient = dense_256(
            fusion_efficient
        )

        fusion_efficient = dropout_30(
            fusion_efficient,
            training=False
        )

        output_efficient = prediction_layer(
            fusion_efficient
        )

        score_efficient = output_efficient[
            :,
            class_index
        ]

    efficient_gradient = (
        tape_efficient.gradient(
            score_efficient,
            efficient_features
        )
    )

    dense_strength = float(
        tf.reduce_mean(
            tf.abs(
                dense_gradient
            )
        ).numpy()
    )

    efficient_strength = float(
        tf.reduce_mean(
            tf.abs(
                efficient_gradient
            )
        ).numpy()
    )

    return (
        dense_strength,
        efficient_strength
    )


# ============================================================
# BRANCH CONTRIBUTIONS
# ============================================================

try:

    dense_strength, efficient_strength = (
        calculate_branch_contribution(
            img_array,
            pred_class
        )
    )

except Exception:

    print(
        "Branch contribution calculation "
        "failed. Using equal normalized weighting."
    )

    dense_strength = 1.0
    efficient_strength = 1.0


print(
    f"DenseNet contribution     : "
    f"{dense_strength:.6f}"
)

print(
    f"EfficientNet contribution : "
    f"{efficient_strength:.6f}"
)


# ============================================================
# NORMALIZE CONTRIBUTION WEIGHTS
# ============================================================

total_strength = (
    dense_strength
    +
    efficient_strength
)

if total_strength <= 0:

    dense_weight = 0.5
    efficient_weight = 0.5

else:

    dense_weight = (
        dense_strength
        /
        total_strength
    )

    efficient_weight = (
        efficient_strength
        /
        total_strength
    )


print(
    f"DenseNet weight     : "
    f"{dense_weight:.4f}"
)

print(
    f"EfficientNet weight : "
    f"{efficient_weight:.4f}"
)


# ============================================================
# COMBINE HYBRID HEATMAP
# ============================================================

hybrid_heatmap = (
    dense_weight
    *
    densenet_heatmap
    +
    efficient_weight
    *
    efficientnet_heatmap
)


# ============================================================
# NORMALIZE HYBRID HEATMAP
# ============================================================

hybrid_heatmap = np.maximum(
    hybrid_heatmap,
    0
)

max_value = np.max(
    hybrid_heatmap
)

if max_value > 0:

    hybrid_heatmap = (
        hybrid_heatmap
        /
        max_value
    )


# ============================================================
# SOFT CONTRAST ENHANCEMENT
# ============================================================

# Use percentile scaling rather than forcing
# a single extreme pixel to dominate.

low = np.percentile(
    hybrid_heatmap,
    5
)

high = np.percentile(
    hybrid_heatmap,
    99
)

if high > low:

    hybrid_heatmap = (
        hybrid_heatmap - low
    ) / (
        high - low
    )

hybrid_heatmap = np.clip(
    hybrid_heatmap,
    0,
    1
)


# ============================================================
# FINAL SMOOTHING
# ============================================================

hybrid_heatmap = cv2.GaussianBlur(
    hybrid_heatmap,
    (9, 9),
    0
)


# ============================================================
# FINAL NORMALIZATION
# ============================================================

max_value = np.max(
    hybrid_heatmap
)

if max_value > 0:

    hybrid_heatmap = (
        hybrid_heatmap
        /
        max_value
    )


# ============================================================
# LOAD ORIGINAL IMAGE
# ============================================================

original_bgr = cv2.imread(
    IMG_PATH
)

if original_bgr is None:

    raise FileNotFoundError(
        f"Image not found: {IMG_PATH}"
    )

original_bgr = cv2.resize(
    original_bgr,
    (IMG_SIZE, IMG_SIZE)
)


# ============================================================
# CREATE COLORED MAPS
# ============================================================

dense_uint8 = np.uint8(
    255 * densenet_heatmap
)

efficient_uint8 = np.uint8(
    255 * efficientnet_heatmap
)

hybrid_uint8 = np.uint8(
    255 * hybrid_heatmap
)


densenet_color = cv2.applyColorMap(
    dense_uint8,
    cv2.COLORMAP_JET
)

efficientnet_color = cv2.applyColorMap(
    efficient_uint8,
    cv2.COLORMAP_JET
)

hybrid_color = cv2.applyColorMap(
    hybrid_uint8,
    cv2.COLORMAP_JET
)


# ============================================================
# CREATE OVERLAYS
# ============================================================

densenet_overlay = cv2.addWeighted(
    original_bgr,
    0.65,
    densenet_color,
    0.35,
    0
)

efficientnet_overlay = cv2.addWeighted(
    original_bgr,
    0.65,
    efficientnet_color,
    0.35,
    0
)

hybrid_overlay = cv2.addWeighted(
    original_bgr,
    0.60,
    hybrid_color,
    0.40,
    0
)


# ============================================================
# SAVE DENSENET RESULT
# ============================================================

cv2.imwrite(
    os.path.join(
        OUTPUT_DIR,
        "densenet_gradcampp.png"
    ),
    densenet_overlay
)


# ============================================================
# SAVE EFFICIENTNET RESULT
# ============================================================

cv2.imwrite(
    os.path.join(
        OUTPUT_DIR,
        "efficientnet_gradcampp.png"
    ),
    efficientnet_overlay
)


# ============================================================
# SAVE HYBRID HEATMAP
# ============================================================

cv2.imwrite(
    os.path.join(
        OUTPUT_DIR,
        "hybrid_gradcampp_heatmap.png"
    ),
    hybrid_color
)


# ============================================================
# SAVE HYBRID OVERLAY
# ============================================================

cv2.imwrite(
    os.path.join(
        OUTPUT_DIR,
        "hybrid_gradcampp_overlay.png"
    ),
    hybrid_overlay
)


# ============================================================
# FINAL FIGURE
# ============================================================

fig, axes = plt.subplots(
    2,
    3,
    figsize=(15, 9)
)


# ============================================================
# ORIGINAL
# ============================================================

axes[0, 0].imshow(
    cv2.cvtColor(
        original_bgr,
        cv2.COLOR_BGR2RGB
    )
)

axes[0, 0].set_title(
    "Original X-ray",
    fontsize=13
)

axes[0, 0].axis("off")


# ============================================================
# DENSENET HEATMAP
# ============================================================

axes[0, 1].imshow(
    densenet_heatmap,
    cmap="jet",
    vmin=0,
    vmax=1
)

axes[0, 1].set_title(
    "DenseNet121 Grad-CAM++",
    fontsize=13
)

axes[0, 1].axis("off")


# ============================================================
# EFFICIENTNET HEATMAP
# ============================================================

axes[0, 2].imshow(
    efficientnet_heatmap,
    cmap="jet",
    vmin=0,
    vmax=1
)

axes[0, 2].set_title(
    "EfficientNetB0 Grad-CAM++",
    fontsize=13
)

axes[0, 2].axis("off")


# ============================================================
# DENSENET OVERLAY
# ============================================================

axes[1, 0].imshow(
    cv2.cvtColor(
        densenet_overlay,
        cv2.COLOR_BGR2RGB
    )
)

axes[1, 0].set_title(
    "DenseNet121 Explanation",
    fontsize=13
)

axes[1, 0].axis("off")


# ============================================================
# EFFICIENTNET OVERLAY
# ============================================================

axes[1, 1].imshow(
    cv2.cvtColor(
        efficientnet_overlay,
        cv2.COLOR_BGR2RGB
    )
)

axes[1, 1].set_title(
    "EfficientNetB0 Explanation",
    fontsize=13
)

axes[1, 1].axis("off")


# ============================================================
# HYBRID OVERLAY
# ============================================================

axes[1, 2].imshow(
    cv2.cvtColor(
        hybrid_overlay,
        cv2.COLOR_BGR2RGB
    )
)

axes[1, 2].set_title(
    f"Hybrid Grad-CAM++\n"
    f"{predicted_name} ({confidence:.2f}%)",
    fontsize=13
)

axes[1, 2].axis("off")


# ============================================================
# MAIN TITLE
# ============================================================

fig.suptitle(
    "Hybrid DenseNet121 + EfficientNetB0\n"
    "Explainable AI using Grad-CAM++",
    fontsize=17,
    fontweight="bold"
)


# ============================================================
# LAYOUT
# ============================================================

plt.subplots_adjust(
    top=0.87,
    bottom=0.05,
    left=0.03,
    right=0.97,
    hspace=0.18,
    wspace=0.08
)


# ============================================================
# SAVE FINAL FIGURE
# ============================================================

final_path = os.path.join(
    OUTPUT_DIR,
    "hybrid_gradcampp_final.png"
)

plt.savefig(
    final_path,
    dpi=250,
    bbox_inches="tight"
)

plt.show()


# ============================================================
# FINAL REPORT
# ============================================================

print("\n")
print("=" * 65)
print("EXPLAINABLE AI REPORT")
print("=" * 65)

print(
    f"\nPrediction        : "
    f"{predicted_name}"
)

print(
    f"Confidence        : "
    f"{confidence:.2f}%"
)

print("\nClass Probabilities:")

for i, class_name in enumerate(
    CLASS_NAMES
):

    print(
        f"  {class_name:<20}"
        f"{predictions[0][i] * 100:.2f}%"
    )

print("\nXAI Method:")
print(
    "Grad-CAM++"
)

print("\nHybrid Architecture:")
print(
    "DenseNet121 + EfficientNetB0"
)

print("\nFeature Fusion:")
print(
    "DenseNet121 features + "
    "EfficientNetB0 features"
)

print("\nBranch Contribution:")

print(
    f"  DenseNet121     : "
    f"{dense_weight * 100:.2f}%"
)

print(
    f"  EfficientNetB0  : "
    f"{efficient_weight * 100:.2f}%"
)

print("\nExplanation:")

print(
    "The Grad-CAM++ visualization highlights "
    "image regions that contributed to the "
    "selected class prediction."
)

print(
    "The final hybrid explanation combines "
    "the DenseNet121 and EfficientNetB0 "
    "branch explanations using their "
    "relative contribution to the selected class."
)

print("\nColor Interpretation:")

print(
    "Red/Yellow : Strong model activation"
)

print(
    "Green      : Moderate model activation"
)

print(
    "Blue       : Lower model activation"
)

print("\nOutput Files:")

print(
    "  outputs/densenet_gradcampp.png"
)

print(
    "  outputs/efficientnet_gradcampp.png"
)

print(
    "  outputs/hybrid_gradcampp_heatmap.png"
)

print(
    "  outputs/hybrid_gradcampp_overlay.png"
)

print(
    "  outputs/hybrid_gradcampp_final.png"
)

print("\nDisclaimer:")

print(
    "The heatmap represents model feature activation "
    "and is not a medical diagnosis or proof of disease "
    "localization."
)

print("\n" + "=" * 65)