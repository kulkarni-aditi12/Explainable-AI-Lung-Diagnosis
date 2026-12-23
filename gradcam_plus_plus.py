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
    "gradcam_plus_plus"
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

print("\nLoading final Hybrid + Channel Attention model...")

model = tf.keras.models.load_model(
    MODEL_PATH,
    compile=False,
    safe_mode=False
)

print("Model loaded successfully.")


# ============================================================
# MODEL INPUT
# ============================================================

model_input = model.input


# ============================================================
# GET MODEL LAYERS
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
# LAST CONVOLUTIONAL LAYERS
# ============================================================

dn_conv = densenet.get_layer(
    "conv5_block16_2_conv"
)

en_conv = efficientnet.get_layer(
    "top_conv"
)

print("\nGrad-CAM++ layers:")

print(
    "DenseNet121:",
    dn_conv.name
)

print(
    "EfficientNetB0:",
    en_conv.name
)


# ============================================================
# BRANCH GRADIENT MODELS
# ============================================================

print("\nCreating DenseNet branch...")

densenet_grad_model = tf.keras.Model(
    inputs=densenet.input,
    outputs=[
        dn_conv.output,
        densenet.output
    ],
    name="densenet_gradcampp_branch"
)


print("Creating EfficientNet branch...")

efficientnet_grad_model = tf.keras.Model(
    inputs=efficientnet.input,
    outputs=[
        en_conv.output,
        efficientnet.output
    ],
    name="efficientnet_gradcampp_branch"
)


# ============================================================
# REBUILD FINAL HYBRID + CHANNEL ATTENTION GRAPH
# ============================================================

print(
    "\nBuilding final Hybrid + Channel Attention graph..."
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
# DENSENET
# ------------------------------------------------------------

dn_activation, dn_backbone_output = (
    densenet_grad_model(
        dn_input,
        training=False
    )
)


# ------------------------------------------------------------
# EFFICIENTNET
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
# PROJECTION
# ------------------------------------------------------------

dn_projected = densenet_projection(
    dn_features
)

dn_projected = densenet_projection_bn(
    dn_projected,
    training=False
)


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
# FINAL OUTPUT
# ------------------------------------------------------------

final_prediction = classification_output(
    classifier_features
)


# ============================================================
# GRAD-CAM++ MODEL
# ============================================================

gradcampp_model = tf.keras.Model(
    inputs=model_input,
    outputs=[
        dn_activation,
        en_activation,
        final_prediction
    ],
    name="hybrid_channel_attention_gradcam_plus_plus"
)

print(
    "Grad-CAM++ model created successfully."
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
# GRAD-CAM++ FOR ONE BRANCH
# ============================================================

def calculate_gradcampp(
    activation,
    gradients,
    second_gradients,
    third_gradients
):

    # --------------------------------------------------------
    # Convert tensors
    # --------------------------------------------------------

    activation = activation[0]

    gradients = gradients[0]

    second_gradients = second_gradients[0]

    third_gradients = third_gradients[0]


    # --------------------------------------------------------
    # Grad-CAM++ alpha numerator
    # --------------------------------------------------------

    numerator = second_gradients


    # --------------------------------------------------------
    # Sum activation * third derivative
    # --------------------------------------------------------

    activation_third = (
        activation *
        third_gradients
    )

    denominator = (
        2.0 * second_gradients
        +
        tf.reduce_sum(
            activation_third,
            axis=(0, 1),
            keepdims=True
        )
    )


    # --------------------------------------------------------
    # Numerical stability
    # --------------------------------------------------------

    alpha = numerator / (
        denominator + 1e-7
    )


    # --------------------------------------------------------
    # ReLU gradients
    # --------------------------------------------------------

    positive_gradients = tf.maximum(
        gradients,
        0.0
    )


    # --------------------------------------------------------
    # Grad-CAM++ weights
    # --------------------------------------------------------

    weights = tf.reduce_sum(
        alpha *
        positive_gradients,
        axis=(0, 1)
    )


    # --------------------------------------------------------
    # Weighted activation maps
    # --------------------------------------------------------

    cam = tf.reduce_sum(
        activation *
        weights,
        axis=-1
    )


    # --------------------------------------------------------
    # ReLU
    # --------------------------------------------------------

    cam = tf.maximum(
        cam,
        0.0
    )


    return cam.numpy()


# ============================================================
# GENERATE GRAD-CAM++
# ============================================================

def generate_gradcampp(
    image_array
):

    image_tensor = tf.convert_to_tensor(
        image_array,
        dtype=tf.float32
    )


    # ========================================================
    # FORWARD PASS
    # ========================================================

    with tf.GradientTape(
        persistent=True
    ) as tape1:

        with tf.GradientTape(
            persistent=True
        ) as tape2:

            with tf.GradientTape(
                persistent=True
            ) as tape3:

                (
                    dn_activation,
                    en_activation,
                    prediction
                ) = gradcampp_model(
                    image_tensor,
                    training=False
                )


                # ------------------------------------------------
                # WATCH ACTIVATIONS
                # ------------------------------------------------

                tape3.watch(
                    dn_activation
                )

                tape3.watch(
                    en_activation
                )

                # ------------------------------------------------
                # PREDICTED CLASS
                # ------------------------------------------------

                predicted_index = tf.argmax(
                    prediction[0]
                )

                predicted_index = tf.cast(
                    predicted_index,
                    tf.int32
                )

                class_score = prediction[
                    0,
                    predicted_index
                ]


            # ====================================================
            # FIRST DERIVATIVE
            # ====================================================

            dn_gradients = tape3.gradient(
                class_score,
                dn_activation
            )

            en_gradients = tape3.gradient(
                class_score,
                en_activation
            )


            # ====================================================
            # WATCH FIRST GRADIENTS
            # ====================================================

            tape2.watch(
                dn_gradients
            )

            tape2.watch(
                en_gradients
            )


        # ========================================================
        # SECOND DERIVATIVE
        # ========================================================

        dn_second = tape2.gradient(
            dn_gradients,
            dn_activation
        )

        en_second = tape2.gradient(
            en_gradients,
            en_activation
        )


        # ========================================================
        # WATCH SECOND DERIVATIVES
        # ========================================================

        tape1.watch(
            dn_second
        )

        tape1.watch(
            en_second
        )


    # ========================================================
    # THIRD DERIVATIVE
    # ========================================================

    dn_third = tape1.gradient(
        dn_second,
        dn_activation
    )

    en_third = tape1.gradient(
        en_second,
        en_activation
    )


    # ========================================================
    # DELETE TAPES
    # ========================================================

    del tape1
    del tape2
    del tape3


    # ========================================================
    # SAFETY CHECK
    # ========================================================

    if dn_gradients is None:
        raise RuntimeError(
            "DenseNet gradients are None."
        )

    if en_gradients is None:
        raise RuntimeError(
            "EfficientNet gradients are None."
        )

    if dn_second is None:
        raise RuntimeError(
            "DenseNet second gradients are None."
        )

    if en_second is None:
        raise RuntimeError(
            "EfficientNet second gradients are None."
        )

    if dn_third is None:
        raise RuntimeError(
            "DenseNet third gradients are None."
        )

    if en_third is None:
        raise RuntimeError(
            "EfficientNet third gradients are None."
        )


    # ========================================================
    # DENSENET GRAD-CAM++
    # ========================================================

    dn_heatmap = calculate_gradcampp(
        dn_activation,
        dn_gradients,
        dn_second,
        dn_third
    )


    # ========================================================
    # EFFICIENTNET GRAD-CAM++
    # ========================================================

    en_heatmap = calculate_gradcampp(
        en_activation,
        en_gradients,
        en_second,
        en_third
    )


    # ========================================================
    # NORMALIZE BRANCHES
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
    # RESIZE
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
    # COMBINE TWO BACKBONES
    # ========================================================

    hybrid_heatmap = (
        dn_heatmap +
        en_heatmap
    ) / 2.0


    # ========================================================
    # FINAL NORMALIZATION
    # ========================================================

    hybrid_heatmap = np.maximum(
        hybrid_heatmap,
        0
    )

    max_value = np.max(
        hybrid_heatmap
    )

    if max_value > 0:

        hybrid_heatmap = (
            hybrid_heatmap /
            max_value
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

    if original is None:

        raise RuntimeError(
            f"Could not read image: {image_path}"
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
        "_CHANNEL_ATTENTION_GRADCAM_PLUS_PLUS.png"
    )


    # ========================================================
    # PLOT
    # ========================================================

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
        "Hybrid + Channel Attention Grad-CAM++"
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
# FIND ONE IMAGE PER CLASS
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
# PROCESS IMAGES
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
    # GRAD-CAM++
    # --------------------------------------------------------

    (
        heatmap,
        predicted_index,
        predicted_class,
        confidence,
        prediction
    ) = generate_gradcampp(
        image_array
    )


    # --------------------------------------------------------
    # PRINT RESULT
    # --------------------------------------------------------

    print(
        "\nFINAL MODEL PREDICTION"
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
            "gradcam_plus_plus_output": output_path
        }
    )


# ============================================================
# SAVE JSON REPORT
# ============================================================

json_path = os.path.join(
    OUTPUT_DIR,
    "channel_attention_gradcam_plus_plus_results.json"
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
# COMPLETE
# ============================================================

print(
    "\n" + "=" * 75
)

print(
    "HYBRID + CHANNEL ATTENTION GRAD-CAM++ COMPLETED"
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