import os
import cv2
import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns

from tensorflow.keras.models import load_model
from tensorflow.keras.applications.densenet import preprocess_input

from sklearn.metrics import (
    accuracy_score,
    classification_report,
    confusion_matrix
)


# ============================================================
# CONFIGURATION
# ============================================================

MODEL_PATH = "models/densenet_v2_best.keras"

DATA_PATH = (
    r"data\COVID-19_Radiography_Dataset"
    r"\COVID-19_Radiography_Dataset"
)

OUTPUT_DIR = "outputs/segmentation_comparison"

IMG_SIZE = 224

# Start with 100 images from each class
MAX_IMAGES_PER_CLASS = 100

CLASS_NAMES = [
    "COVID",
    "Lung_Opacity",
    "Normal",
    "Viral Pneumonia"
]


# ============================================================
# CREATE OUTPUT DIRECTORY
# ============================================================

os.makedirs(
    OUTPUT_DIR,
    exist_ok=True
)


# ============================================================
# LOAD MODEL
# ============================================================

print("\n========================================")
print("LOADING DENSENET121")
print("========================================")

model = load_model(
    MODEL_PATH
)

print("DenseNet121 loaded successfully.")


# ============================================================
# ORIGINAL IMAGE LOADER
# ============================================================

def load_xray(image_path):

    img = cv2.imread(
        image_path,
        cv2.IMREAD_GRAYSCALE
    )

    if img is None:

        raise ValueError(
            f"Could not read image:\n{image_path}"
        )

    img = cv2.resize(
        img,
        (IMG_SIZE, IMG_SIZE)
    )

    return img


# ============================================================
# LUNG REGION SEGMENTATION
# ============================================================

def create_lung_mask(gray_image):

    # --------------------------------------------------------
    # Normalize image
    # --------------------------------------------------------

    img = cv2.normalize(
        gray_image,
        None,
        0,
        255,
        cv2.NORM_MINMAX
    ).astype(
        np.uint8
    )


    # --------------------------------------------------------
    # Slight blur to remove noise
    # --------------------------------------------------------

    blurred = cv2.GaussianBlur(
        img,
        (5, 5),
        0
    )


    # --------------------------------------------------------
    # Threshold darker lung regions
    # --------------------------------------------------------

    _, threshold = cv2.threshold(
        blurred,
        0,
        255,
        cv2.THRESH_BINARY_INV + cv2.THRESH_OTSU
    )


    # --------------------------------------------------------
    # Remove small noise
    # --------------------------------------------------------

    kernel = cv2.getStructuringElement(
        cv2.MORPH_ELLIPSE,
        (7, 7)
    )

    threshold = cv2.morphologyEx(
        threshold,
        cv2.MORPH_OPEN,
        kernel,
        iterations=2
    )


    # --------------------------------------------------------
    # Fill gaps
    # --------------------------------------------------------

    threshold = cv2.morphologyEx(
        threshold,
        cv2.MORPH_CLOSE,
        kernel,
        iterations=4
    )


    # --------------------------------------------------------
    # Find connected components
    # --------------------------------------------------------

    num_labels, labels, stats, centroids = (
        cv2.connectedComponentsWithStats(
            threshold,
            connectivity=8
        )
    )


    # --------------------------------------------------------
    # Create empty mask
    # --------------------------------------------------------

    mask = np.zeros_like(
        gray_image,
        dtype=np.uint8
    )


    # --------------------------------------------------------
    # Select components
    #
    # We want reasonably large regions located
    # inside the central chest area.
    # --------------------------------------------------------

    height, width = gray_image.shape

    candidates = []


    for label in range(
        1,
        num_labels
    ):

        x = stats[label, cv2.CC_STAT_LEFT]
        y = stats[label, cv2.CC_STAT_TOP]

        w = stats[label, cv2.CC_STAT_WIDTH]
        h = stats[label, cv2.CC_STAT_HEIGHT]

        area = stats[
            label,
            cv2.CC_STAT_AREA
        ]

        center_x, center_y = (
            centroids[label]
        )


        # Ignore tiny regions

        if area < (
            height * width * 0.03
        ):
            continue


        # Ignore extreme border regions

        if (
            x <= 1
            or y <= 1
            or x + w >= width - 1
            or y + h >= height - 1
        ):
            continue


        # Prefer central chest regions

        if not (
            width * 0.10
            <
            center_x
            <
            width * 0.90
        ):
            continue


        if not (
            height * 0.10
            <
            center_y
            <
            height * 0.90
        ):
            continue


        candidates.append(
            (
                area,
                label
            )
        )


    # --------------------------------------------------------
    # Sort by area
    # --------------------------------------------------------

    candidates.sort(
        reverse=True
    )


    # --------------------------------------------------------
    # Keep up to the two largest
    # candidate regions
    # --------------------------------------------------------

    selected = candidates[:2]


    for _, label in selected:

        mask[
            labels == label
        ] = 255


    # --------------------------------------------------------
    # If nothing was detected,
    # use a central fallback region
    # --------------------------------------------------------

    if np.sum(mask) == 0:

        y1 = int(
            height * 0.15
        )

        y2 = int(
            height * 0.90
        )

        x1 = int(
            width * 0.15
        )

        x2 = int(
            width * 0.85
        )

        mask[
            y1:y2,
            x1:x2
        ] = 255


    # --------------------------------------------------------
    # Smooth mask
    # --------------------------------------------------------

    mask = cv2.morphologyEx(
        mask,
        cv2.MORPH_CLOSE,
        kernel,
        iterations=3
    )

    mask = cv2.GaussianBlur(
        mask,
        (9, 9),
        0
    )

    _, mask = cv2.threshold(
        mask,
        80,
        255,
        cv2.THRESH_BINARY
    )


    return mask


# ============================================================
# CREATE SEGMENTED IMAGE
# ============================================================

def create_segmented_image(
    gray_image,
    mask
):

    segmented = cv2.bitwise_and(
        gray_image,
        gray_image,
        mask=mask
    )

    return segmented


# ============================================================
# PREPARE IMAGE FOR DENSENET
# ============================================================

def prepare_for_model(
    gray_image
):

    # Convert grayscale → RGB

    rgb = cv2.cvtColor(
        gray_image,
        cv2.COLOR_GRAY2RGB
    )

    # Float32

    rgb = rgb.astype(
        np.float32
    )

    # Batch dimension

    rgb = np.expand_dims(
        rgb,
        axis=0
    )

    # DenseNet preprocessing

    rgb = preprocess_input(
        rgb
    )

    return rgb


# ============================================================
# COLLECT IMAGES
# ============================================================

print("\n========================================")
print("COLLECTING DATASET")
print("========================================")

image_paths = []
true_labels = []


for class_index, class_name in enumerate(
    CLASS_NAMES
):

    class_path = os.path.join(
        DATA_PATH,
        class_name
    )

    if not os.path.exists(
        class_path
    ):

        raise FileNotFoundError(
            f"Folder not found:\n{class_path}"
        )


    files = [
        os.path.join(
            class_path,
            filename
        )
        for filename in os.listdir(
            class_path
        )
        if filename.lower().endswith(
            (
                ".png",
                ".jpg",
                ".jpeg"
            )
        )
    ]


    files.sort()


    files = files[
        :MAX_IMAGES_PER_CLASS
    ]


    print(
        f"{class_name}: "
        f"{len(files)} images"
    )


    image_paths.extend(
        files
    )

    true_labels.extend(
        [class_index] * len(files)
    )


print(
    f"\nTotal images: "
    f"{len(image_paths)}"
)


# ============================================================
# STORAGE
# ============================================================

y_true = []

original_predictions = []

segmented_predictions = []


# ============================================================
# SAVE EXAMPLES
# ============================================================

example_saved = {
    class_name: False
    for class_name in CLASS_NAMES
}


# ============================================================
# PROCESS DATASET
# ============================================================

print("\n========================================")
print("RUNNING SEGMENTATION EXPERIMENT")
print("========================================")

for index, image_path in enumerate(
    image_paths
):

    true_class = true_labels[index]

    class_name = CLASS_NAMES[
        true_class
    ]


    print(
        f"[{index + 1}/{len(image_paths)}] "
        f"{class_name} - "
        f"{os.path.basename(image_path)}"
    )


    try:

        # ----------------------------------------------------
        # Load original X-ray
        # ----------------------------------------------------

        original = load_xray(
            image_path
        )


        # ----------------------------------------------------
        # Create lung mask
        # ----------------------------------------------------

        mask = create_lung_mask(
            original
        )


        # ----------------------------------------------------
        # Create lung-focused image
        # ----------------------------------------------------

        segmented = create_segmented_image(
            original,
            mask
        )


        # ----------------------------------------------------
        # Original prediction
        # ----------------------------------------------------

        original_input = prepare_for_model(
            original
        )

        original_prediction = model.predict(
            original_input,
            verbose=0
        )

        original_class = np.argmax(
            original_prediction[0]
        )


        # ----------------------------------------------------
        # Segmented prediction
        # ----------------------------------------------------

        segmented_input = prepare_for_model(
            segmented
        )

        segmented_prediction = model.predict(
            segmented_input,
            verbose=0
        )

        segmented_class = np.argmax(
            segmented_prediction[0]
        )


        # ----------------------------------------------------
        # Store results
        # ----------------------------------------------------

        y_true.append(
            true_class
        )

        original_predictions.append(
            original_class
        )

        segmented_predictions.append(
            segmented_class
        )


        # ----------------------------------------------------
        # Save first example of each class
        # ----------------------------------------------------

        if not example_saved[
            class_name
        ]:

            example_saved[
                class_name
            ] = True


            example_path = os.path.join(
                OUTPUT_DIR,
                f"{class_name}_segmentation_example.png"
            )


            plt.figure(
                figsize=(12, 4)
            )


            # Original

            plt.subplot(
                1,
                3,
                1
            )

            plt.imshow(
                original,
                cmap="gray"
            )

            plt.title(
                "Original X-ray"
            )

            plt.axis(
                "off"
            )


            # Mask

            plt.subplot(
                1,
                3,
                2
            )

            plt.imshow(
                mask,
                cmap="gray"
            )

            plt.title(
                "Estimated Lung Mask"
            )

            plt.axis(
                "off"
            )


            # Segmented

            plt.subplot(
                1,
                3,
                3
            )

            plt.imshow(
                segmented,
                cmap="gray"
            )

            plt.title(
                "Lung-focused X-ray"
            )

            plt.axis(
                "off"
            )


            plt.tight_layout()


            plt.savefig(
                example_path,
                dpi=200,
                bbox_inches="tight"
            )

            plt.close()


    except Exception as error:

        print(
            f"ERROR: {error}"
        )

        continue


# ============================================================
# CONVERT RESULTS TO NUMPY
# ============================================================

y_true = np.array(
    y_true
)

y_original = np.array(
    original_predictions
)

y_segmented = np.array(
    segmented_predictions
)


# ============================================================
# ACCURACY
# ============================================================

original_accuracy = accuracy_score(
    y_true,
    y_original
)

segmented_accuracy = accuracy_score(
    y_true,
    y_segmented
)


difference = (
    segmented_accuracy
    -
    original_accuracy
) * 100


# ============================================================
# RESULTS
# ============================================================

print("\n\n========================================")
print("SEGMENTATION EXPERIMENT RESULTS")
print("========================================")

print(
    f"\nOriginal X-ray Accuracy: "
    f"{original_accuracy * 100:.2f}%"
)

print(
    f"Lung-focused Accuracy: "
    f"{segmented_accuracy * 100:.2f}%"
)

print(
    f"Accuracy Difference: "
    f"{difference:+.2f} percentage points"
)


# ============================================================
# ORIGINAL CLASSIFICATION REPORT
# ============================================================

print("\n========================================")
print("ORIGINAL X-RAY")
print("========================================\n")

print(
    classification_report(
        y_true,
        y_original,
        target_names=CLASS_NAMES,
        digits=4
    )
)


# ============================================================
# SEGMENTED CLASSIFICATION REPORT
# ============================================================

print("\n========================================")
print("LUNG-FOCUSED X-RAY")
print("========================================\n")

print(
    classification_report(
        y_true,
        y_segmented,
        target_names=CLASS_NAMES,
        digits=4
    )
)


# ============================================================
# CONFUSION MATRICES
# ============================================================

cm_original = confusion_matrix(
    y_true,
    y_original
)

cm_segmented = confusion_matrix(
    y_true,
    y_segmented
)


print("\n========================================")
print("ORIGINAL CONFUSION MATRIX")
print("========================================")

print(
    cm_original
)


print("\n========================================")
print("LUNG-FOCUSED CONFUSION MATRIX")
print("========================================")

print(
    cm_segmented
)


# ============================================================
# PLOT CONFUSION MATRICES
# ============================================================

plt.figure(
    figsize=(16, 6)
)


# ------------------------------------------------------------
# ORIGINAL
# ------------------------------------------------------------

plt.subplot(
    1,
    2,
    1
)

sns.heatmap(
    cm_original,
    annot=True,
    fmt="d",
    cmap="Blues",
    xticklabels=CLASS_NAMES,
    yticklabels=CLASS_NAMES
)

plt.title(
    f"Original X-ray\n"
    f"Accuracy: "
    f"{original_accuracy * 100:.2f}%"
)

plt.xlabel(
    "Predicted"
)

plt.ylabel(
    "Actual"
)


# ------------------------------------------------------------
# LUNG-FOCUSED
# ------------------------------------------------------------

plt.subplot(
    1,
    2,
    2
)

sns.heatmap(
    cm_segmented,
    annot=True,
    fmt="d",
    cmap="Greens",
    xticklabels=CLASS_NAMES,
    yticklabels=CLASS_NAMES
)

plt.title(
    f"Lung-focused X-ray\n"
    f"Accuracy: "
    f"{segmented_accuracy * 100:.2f}%"
)

plt.xlabel(
    "Predicted"
)

plt.ylabel(
    "Actual"
)


plt.tight_layout()


# ============================================================
# SAVE COMPARISON
# ============================================================

comparison_path = os.path.join(
    OUTPUT_DIR,
    "segmentation_comparison.png"
)

plt.savefig(
    comparison_path,
    dpi=300,
    bbox_inches="tight"
)

print(
    f"\nComparison saved to:\n"
    f"{comparison_path}"
)

plt.show()


# ============================================================
# FINAL CONCLUSION
# ============================================================

print("\n========================================")
print("CONCLUSION")
print("========================================")

if segmented_accuracy > original_accuracy:

    print(
        "\nThe lung-focused preprocessing "
        "improved classification accuracy."
    )

    print(
        f"Improvement: "
        f"{difference:.2f} percentage points"
    )

elif segmented_accuracy < original_accuracy:

    print(
        "\nThe lung-focused preprocessing "
        "reduced classification accuracy."
    )

    print(
        f"Change: "
        f"{difference:.2f} percentage points"
    )

else:

    print(
        "\nBoth approaches produced "
        "the same accuracy."
    )


print(
    "\nThis is an experimental 2D image "
    "segmentation baseline and not a "
    "clinically validated lung segmentation model."
)