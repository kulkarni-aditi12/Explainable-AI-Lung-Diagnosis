import os
import json
import numpy as np
import tensorflow as tf
import matplotlib.pyplot as plt
import cv2


# ============================================================
# SETTINGS
# ============================================================

MODEL_PATH = "models/lungai_hybrid_channel_attention_best.keras"

DATASET_PATH = os.path.join(
    "data",
    "COVID-19_Radiography_Dataset",
    "COVID-19_Radiography_Dataset"
)

OUTPUT_DIR = os.path.join(
    "outputs",
    "gradcam_channel_attention"
)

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
# LOAD MODEL
# ============================================================

print("\nLoading Hybrid + Channel Attention model...")

model = tf.keras.models.load_model(
    MODEL_PATH,
    compile=False,
    safe_mode=False
)

print("Model loaded successfully.")


# ============================================================
# MODEL INPUT
# ============================================================

# IMPORTANT:
# model.input is the KerasTensor.
# Do NOT use model.get_layer("image_input") here.

model_input = model.input


# ============================================================
# GET OUTER MODEL LAYERS
# ============================================================

densenet_rescaling = model.get_layer(
    "densenet_rescaling"
)

efficientnet_input_layer = model.get_layer(
    "efficientnet_input"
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

densenet_projection = model.get_layer(
    "densenet_projection"
)

efficientnet_projection = model.get_layer(
    "efficientnet_projection"
)

densenet_projection_bn = model.get_layer(
    "densenet_projection_bn"
)

efficientnet_projection_bn = model.get_layer(
    "efficientnet_projection_bn"
)

densenet_attention_dense1 = model.get_layer(
    "densenet_channel_attention_dense1"
)

efficientnet_attention_dense1 = model.get_layer(
    "efficientnet_channel_attention_dense1"
)

densenet_attention_dense2 = model.get_layer(
    "densenet_channel_attention_dense2"
)

efficientnet_attention_dense2 = model.get_layer(
    "efficientnet_channel_attention_dense2"
)

densenet_attention_multiply = model.get_layer(
    "densenet_channel_attention_multiply"
)

efficientnet_attention_multiply = model.get_layer(
    "efficientnet_channel_attention_multiply"
)

feature_fusion = model.get_layer(
    "channel_attention_feature_fusion"
)

fusion_bn = model.get_layer(
    "fusion_bn"
)

classifier_dense_512 = model.get_layer(
    "classifier_dense_512"
)

classifier_dropout_40 = model.get_layer(
    "classifier_dropout_40"
)

classifier_dense_256 = model.get_layer(
    "classifier_dense_256"
)

classifier_dropout_30 = model.get_layer(
    "classifier_dropout_30"
)

classification_output = model.get_layer(
    "classification_output"
)


# ============================================================
# GET LAST CONVOLUTIONAL LAYERS
# ============================================================

dn_conv = densenet.get_layer(
    "conv5_block16_2_conv"
)

en_conv = efficientnet.get_layer(
    "top_conv"
)

print("\nExact Grad-CAM layers:")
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
# These expose:
#
# 1. Last convolutional activation
# 2. Final backbone output
#
# They are called using the actual branch input tensors,
# so the graph remains connected.
# ============================================================

print("\nCreating DenseNet Grad-CAM branch...")

densenet_grad_model = tf.keras.Model(
    inputs=densenet.input,
    outputs=[
        dn_conv.output,
        densenet.output
    ],
    name="densenet_gradcam_branch"
)


print(
    "Creating EfficientNet Grad-CAM branch..."
)

efficientnet_grad_model = tf.keras.Model(
    inputs=efficientnet.input,
    outputs=[
        en_conv.output,
        efficientnet.output
    ],
    name="efficientnet_gradcam_branch"
)


# ============================================================
# REBUILD THE EXACT CHANNEL-ATTENTION HYBRID GRAPH
#
# The trained Keras layers are reused directly.
#
# Final path:
#
# DenseNet121
#     ↓
# GAP
#     ↓
# Projection
#     ↓
# Channel Attention
#     ↓
#       \
#        Feature Fusion
#       /
# Channel Attention ← EfficientNetB0
#     ↓
# Classifier
#     ↓
# classification_output
#
# ============================================================

print(
    "\nBuilding final Channel-Attention Hybrid graph..."
)


# ------------------------------------------------------------
# INPUT
# ------------------------------------------------------------

x = model_input


# ------------------------------------------------------------
# DENSENET PREPROCESSING
# ------------------------------------------------------------

dn_input = densenet_rescaling(
    x
)


# ------------------------------------------------------------
# EFFICIENTNET PREPROCESSING
# ------------------------------------------------------------

en_input = efficientnet_input_layer(
    x
)


# ------------------------------------------------------------
# DENSENET BRANCH
# ------------------------------------------------------------

dn_activation, dn_backbone_output = (
    densenet_grad_model(
        dn_input,
        training=False
    )
)


# ------------------------------------------------------------
# EFFICIENTNET BRANCH
# ------------------------------------------------------------

en_activation, en_backbone_output = (
    efficientnet_grad_model(
        en_input,
        training=False
    )
)


# ------------------------------------------------------------
# GLOBAL AVERAGE POOLING
# ------------------------------------------------------------

dn_features = densenet_gap(
    dn_backbone_output
)

en_features = efficientnet_gap(
    en_backbone_output
)


# ------------------------------------------------------------
# DENSENET PROJECTION
# ------------------------------------------------------------

dn_projected = densenet_projection(
    dn_features
)

dn_projected = densenet_projection_bn(
    dn_projected,
    training=False
)


# ------------------------------------------------------------
# EFFICIENTNET PROJECTION
# ------------------------------------------------------------

en_projected = efficientnet_projection(
    en_features
)

en_projected = efficientnet_projection_bn(
    en_projected,
    training=False
)


# ------------------------------------------------------------
# DENSENET CHANNEL ATTENTION
# ------------------------------------------------------------

dn_attention = densenet_attention_dense1(
    dn_projected
)

dn_attention = densenet_attention_dense2(
    dn_attention
)

dn_attended = densenet_attention_multiply(
    [
        dn_projected,
        dn_attention
    ]
)


# ------------------------------------------------------------
# EFFICIENTNET CHANNEL ATTENTION
# ------------------------------------------------------------

en_attention = efficientnet_attention_dense1(
    en_projected
)

en_attention = efficientnet_attention_dense2(
    en_attention
)

en_attended = efficientnet_attention_multiply(
    [
        en_projected,
        en_attention
    ]
)


# ------------------------------------------------------------
# FEATURE FUSION
# ------------------------------------------------------------

fused_features = feature_fusion(
    [
        dn_attended,
        en_attended
    ]
)


# ------------------------------------------------------------
# CLASSIFIER
# ------------------------------------------------------------

classifier_features = fusion_bn(
    fused_features,
    training=False
)

classifier_features = classifier_dense_512(
    classifier_features
)

classifier_features = classifier_dropout_40(
    classifier_features,
    training=False
)

classifier_features = classifier_dense_256(
    classifier_features
)

classifier_features = classifier_dropout_30(
    classifier_features,
    training=False
)


# ------------------------------------------------------------
# FINAL CLASSIFICATION
# ------------------------------------------------------------

final_prediction = classification_output(
    classifier_features
)


# ============================================================
# CREATE FINAL GRAD-CAM MODEL
#
# INPUT:
#     model.input
#
# OUTPUT:
#     DenseNet last conv activation
#     EfficientNet last conv activation
#     Final hybrid prediction
#
# ============================================================

print(
    "\nCreating final Grad-CAM model..."
)

grad_model = tf.keras.Model(
    inputs=model_input,
    outputs=[
        dn_activation,
        en_activation,
        final_prediction
    ],
    name="hybrid_channel_attention_gradcam"
)

print(
    "Grad-CAM model created successfully."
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
# GENERATE FINAL HYBRID + CHANNEL ATTENTION GRAD-CAM
# ============================================================

def generate_gradcam(image_array):

    image_tensor = tf.convert_to_tensor(
        image_array,
        dtype=tf.float32
    )

    # --------------------------------------------------------
    # GRADIENT TAPE
    # --------------------------------------------------------

    with tf.GradientTape(
        persistent=True
    ) as tape:

        (
            dn_activation,
            en_activation,
            prediction
        ) = grad_model(
            image_tensor,
            training=False
        )

        # ----------------------------------------------------
        # FINAL HYBRID PREDICTED CLASS
        # ----------------------------------------------------

        predicted_index = tf.argmax(
            prediction[0]
        )

        predicted_index = tf.cast(
            predicted_index,
            tf.int32
        )

        # ----------------------------------------------------
        # FINAL HYBRID CLASS SCORE
        # ----------------------------------------------------

        class_score = prediction[
            0,
            predicted_index
        ]

    # ========================================================
    # GRADIENT OF FINAL HYBRID DECISION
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

    dn_activation_single = (
        dn_activation[0]
    )

    dn_weights_single = (
        dn_weights[0]
    )

    dn_heatmap = tf.reduce_sum(
        dn_activation_single *
        dn_weights_single,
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

    en_activation_single = (
        en_activation[0]
    )

    en_weights_single = (
        en_weights[0]
    )

    en_heatmap = tf.reduce_sum(
        en_activation_single *
        en_weights_single,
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

    dn_max = np.max(
        dn_heatmap
    )

    if dn_max > 0:

        dn_heatmap = (
            dn_heatmap /
            dn_max
        )


    en_max = np.max(
        en_heatmap
    )

    if en_max > 0:

        en_heatmap = (
            en_heatmap /
            en_max
        )


    # ========================================================
    # RESIZE TO IMAGE SIZE
    # ========================================================

    dn_heatmap = cv2.resize(
        dn_heatmap,
        (
            IMG_SIZE,
            IMG_SIZE
        ),
        interpolation=cv2.INTER_LINEAR
    )

    en_heatmap = cv2.resize(
        en_heatmap,
        (
            IMG_SIZE,
            IMG_SIZE
        ),
        interpolation=cv2.INTER_LINEAR
    )


    # ========================================================
    # COMBINED HYBRID GRAD-CAM
    # ========================================================

    hybrid_heatmap = (
        dn_heatmap +
        en_heatmap
    ) / 2.0


    # --------------------------------------------------------
    # FINAL NORMALIZATION
    # --------------------------------------------------------

    hybrid_heatmap = np.maximum(
        hybrid_heatmap,
        0
    )

    hybrid_max = np.max(
        hybrid_heatmap
    )

    if hybrid_max > 0:

        hybrid_heatmap = (
            hybrid_heatmap /
            hybrid_max
        )


    # ========================================================
    # PREDICTION
    # ========================================================

    prediction_array = (
        prediction[0].numpy()
    )

    predicted_index = int(
        predicted_index.numpy()
    )

    predicted_class = CLASS_NAMES[
        predicted_index
    ]

    confidence = float(
        prediction_array[
            predicted_index
        ]
    )


    return (
        hybrid_heatmap,
        predicted_index,
        predicted_class,
        confidence,
        prediction_array
    )


# ============================================================
# SAVE RESULT IMAGE
# ============================================================

def save_result(
    image_path,
    heatmap,
    predicted_class,
    confidence
):

    # --------------------------------------------------------
    # READ ORIGINAL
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
    # CREATE COLORED HEATMAP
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
    # CREATE OVERLAY
    # --------------------------------------------------------

    overlay = cv2.addWeighted(
        original,
        0.55,
        colored_heatmap,
        0.45,
        0
    )


    # --------------------------------------------------------
    # OUTPUT FILE
    # --------------------------------------------------------

    filename = os.path.splitext(
        os.path.basename(
            image_path
        )
    )[0]

    output_path = os.path.join(
        OUTPUT_DIR,
        filename +
        "_CHANNEL_ATTENTION_GRADCAM.png"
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
        "Hybrid + Channel Attention Grad-CAM"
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
                "\nWARNING: Folder not found:",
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


        if len(image_files) > 0:

            samples.append(
                image_files[0]
            )


    return samples


# ============================================================
# MAIN
# ============================================================

print(
    "\nSearching for sample X-rays..."
)

sample_images = find_sample_images()

print(
    f"Found {len(sample_images)} sample images."
)


results = []


# ============================================================
# PROCESS EACH IMAGE
# ============================================================

for image_path in sample_images:

    print(
        "\n" + "=" * 75
    )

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
    # GRAD-CAM
    # --------------------------------------------------------

    (
        heatmap,
        predicted_index,
        predicted_class,
        confidence,
        prediction
    ) = generate_gradcam(
        image_array
    )


    # --------------------------------------------------------
    # PRINT PREDICTION
    # --------------------------------------------------------

    print(
        "\nFINAL HYBRID + CHANNEL ATTENTION PREDICTION"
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
    # SAVE IMAGE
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
    # STORE RESULT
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
# SAVE JSON REPORT
# ============================================================

json_path = os.path.join(
    OUTPUT_DIR,
    "channel_attention_gradcam_results.json"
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
# FINISHED
# ============================================================

print(
    "\n" + "=" * 75
)

print(
    "HYBRID + CHANNEL ATTENTION GRAD-CAM COMPLETED"
)

print(
    "Output folder:",
    OUTPUT_DIR
)

print(
    "JSON report:",
    json_path
)

print(
    "=" * 75
)