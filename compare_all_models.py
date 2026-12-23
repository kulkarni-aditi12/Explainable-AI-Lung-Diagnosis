import os
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt


# ============================================================
# LUNG AI
# COMPLETE MODEL COMPARISON
# ============================================================
#
# Models evaluated:
#
# 1. DenseNet121
# 2. EfficientNetB0
# 3. Hybrid DenseNet121 + EfficientNetB0
# 4. Hybrid + Branch Attention
# 5. Hybrid + Channel Attention
# 6. Segmented Hybrid + Channel Attention
#
# ============================================================


# ============================================================
# OUTPUT DIRECTORY
# ============================================================

OUTPUT_DIR = "outputs/model_comparisons"

os.makedirs(
    OUTPUT_DIR,
    exist_ok=True
)


# ============================================================
# MODEL NAMES
# ============================================================

MODELS = [
    "DenseNet121",
    "EfficientNetB0",
    "Hybrid",
    "Hybrid + Branch Attention",
    "Hybrid + Channel Attention",
    "Segmented Hybrid + Channel Attention"
]


# ============================================================
# OVERALL PERFORMANCE
# ============================================================
#
# Exact recorded values.
#
# np.nan = exact value not currently available.
#
# DO NOT replace missing values with estimates.
# ============================================================

performance = pd.DataFrame({

    "Model": MODELS,

    "Accuracy": [
        87.52,
        92.58,
        88.92,
        86.34,
        89.53,
        74.74
    ],

    "Macro_Precision": [
        83.39,
        92.69,
        87.88,
        np.nan,
        np.nan,
        74.94
    ],

    "Macro_Recall": [
        90.61,
        92.81,
        89.58,
        np.nan,
        np.nan,
        69.42
    ],

    "Macro_F1": [
        86.27,
        92.70,
        88.63,
        np.nan,
        np.nan,
        70.02
    ],

    "Weighted_Precision": [
        np.nan,
        np.nan,
        np.nan,
        np.nan,
        np.nan,
        76.12
    ],

    "Weighted_Recall": [
        np.nan,
        np.nan,
        np.nan,
        np.nan,
        np.nan,
        74.74
    ],

    "Weighted_F1": [
        np.nan,
        np.nan,
        np.nan,
        np.nan,
        np.nan,
        73.01
    ]
})


# ============================================================
# PARAMETER INFORMATION
# ============================================================

parameter_data = pd.DataFrame({

    "Model": MODELS,

    "Total_Parameters": [
        np.nan,
        np.nan,
        np.nan,
        np.nan,
        13065319,
        np.nan
    ],

    "Trainable_Parameters": [
        np.nan,
        np.nan,
        np.nan,
        np.nan,
        1974148,
        np.nan
    ],

    "Non_Trainable_Parameters": [
        np.nan,
        np.nan,
        np.nan,
        np.nan,
        11091171,
        np.nan
    ]
})


# ============================================================
# SAVE CSV FILES
# ============================================================

performance.to_csv(
    os.path.join(
        OUTPUT_DIR,
        "complete_model_performance.csv"
    ),
    index=False
)

parameter_data.to_csv(
    os.path.join(
        OUTPUT_DIR,
        "model_parameters.csv"
    ),
    index=False
)


print("\n")
print("=" * 70)
print("LUNG AI MODEL COMPARISON")
print("=" * 70)

print("\nModel performance:")
print(performance.to_string(index=False))


# ============================================================
# GRAPH HELPER
# ============================================================

def line_graph(
    dataframe,
    x_column,
    y_columns,
    filename,
    title,
    ylabel,
    ymin=None,
    ymax=None
):

    plt.figure(
        figsize=(15, 8)
    )

    x = np.arange(
        len(dataframe)
    )

    markers = [
        "o",
        "s",
        "^",
        "D",
        "v",
        "P"
    ]

    for index, column in enumerate(y_columns):

        values = dataframe[column].astype(float)

        plt.plot(
            x,
            values,
            marker=markers[index % len(markers)],
            linewidth=2.5,
            markersize=8,
            label=column.replace("_", " ")
        )

    plt.xticks(
        x,
        dataframe[x_column],
        rotation=25,
        ha="right"
    )

    plt.ylabel(
        ylabel,
        fontsize=12
    )

    plt.title(
        title,
        fontsize=17,
        fontweight="bold"
    )

    if ymin is not None:
        plt.ylim(
            bottom=ymin
        )

    if ymax is not None:
        plt.ylim(
            top=ymax
        )

    plt.grid(
        True,
        linestyle="--",
        alpha=0.35
    )

    plt.legend()

    plt.tight_layout()

    path = os.path.join(
        OUTPUT_DIR,
        filename
    )

    plt.savefig(
        path,
        dpi=300,
        bbox_inches="tight"
    )

    plt.close()

    print(
        f"Created: {path}"
    )


# ============================================================
# GRAPH 1
# ACCURACY
# ============================================================

line_graph(
    performance,
    "Model",
    ["Accuracy"],
    "01_accuracy_all_models.png",
    "Accuracy Comparison of All Lung AI Models",
    "Accuracy (%)",
    70,
    100
)


# ============================================================
# GRAPH 2
# PRECISION
# ============================================================

line_graph(
    performance,
    "Model",
    ["Macro_Precision"],
    "02_macro_precision_all_models.png",
    "Macro Precision Comparison",
    "Macro Precision (%)",
    65,
    100
)


# ============================================================
# GRAPH 3
# RECALL
# ============================================================

line_graph(
    performance,
    "Model",
    ["Macro_Recall"],
    "03_macro_recall_all_models.png",
    "Macro Recall Comparison",
    "Macro Recall (%)",
    65,
    100
)


# ============================================================
# GRAPH 4
# F1
# ============================================================

line_graph(
    performance,
    "Model",
    ["Macro_F1"],
    "04_macro_f1_all_models.png",
    "Macro F1-Score Comparison",
    "Macro F1 (%)",
    65,
    100
)


# ============================================================
# GRAPH 5
# PRECISION VS RECALL
# ============================================================

line_graph(
    performance,
    "Model",
    [
        "Macro_Precision",
        "Macro_Recall"
    ],
    "05_precision_vs_recall.png",
    "Macro Precision vs Macro Recall",
    "Percentage (%)",
    65,
    100
)


# ============================================================
# GRAPH 6
# ACCURACY VS F1
# ============================================================

line_graph(
    performance,
    "Model",
    [
        "Accuracy",
        "Macro_F1"
    ],
    "06_accuracy_vs_f1.png",
    "Accuracy vs Macro F1-Score",
    "Percentage (%)",
    65,
    100
)


# ============================================================
# GRAPH 7
# ALL MAIN METRICS
# ============================================================

line_graph(
    performance,
    "Model",
    [
        "Accuracy",
        "Macro_Precision",
        "Macro_Recall",
        "Macro_F1"
    ],
    "07_all_main_metrics.png",
    "Complete Model Performance Comparison",
    "Percentage (%)",
    65,
    100
)


# ============================================================
# ATTENTION COMPARISON
# ============================================================

attention = pd.DataFrame({

    "Model": [
        "Hybrid",
        "Hybrid + Branch Attention",
        "Hybrid + Channel Attention"
    ],

    "Accuracy": [
        88.92,
        86.34,
        89.53
    ]
})


attention.to_csv(
    os.path.join(
        OUTPUT_DIR,
        "attention_comparison.csv"
    ),
    index=False
)


line_graph(
    attention,
    "Model",
    ["Accuracy"],
    "08_attention_comparison.png",
    "Effect of Attention Mechanisms",
    "Validation Accuracy (%)",
    80,
    92
)


# ============================================================
# ATTENTION + BASELINE
# ============================================================

attention_extended = pd.DataFrame({

    "Model": [
        "DenseNet121",
        "EfficientNetB0",
        "Hybrid",
        "Hybrid + Branch Attention",
        "Hybrid + Channel Attention"
    ],

    "Accuracy": [
        87.52,
        92.58,
        88.92,
        86.34,
        89.53
    ]
})


line_graph(
    attention_extended,
    "Model",
    ["Accuracy"],
    "09_backbone_and_attention_comparison.png",
    "Backbone and Attention Architecture Comparison",
    "Accuracy (%)",
    80,
    96
)


# ============================================================
# SEGMENTATION COMPARISON
# ============================================================

segmentation = pd.DataFrame({

    "Model": [
        "Hybrid + Channel Attention",
        "Segmented Hybrid + Channel Attention"
    ],

    "Accuracy": [
        89.53,
        74.74
    ],

    "Macro_F1": [
        np.nan,
        70.02
    ]
})


segmentation.to_csv(
    os.path.join(
        OUTPUT_DIR,
        "segmentation_comparison.csv"
    ),
    index=False
)


line_graph(
    segmentation,
    "Model",
    [
        "Accuracy",
        "Macro_F1"
    ],
    "10_segmentation_comparison.png",
    "Effect of Lung Segmentation",
    "Percentage (%)",
    65,
    95
)


# ============================================================
# PARAMETER COMPARISON
# ============================================================

plt.figure(
    figsize=(14, 8)
)

x = np.arange(
    len(parameter_data)
)

width = 0.35

plt.bar(
    x - width / 2,
    parameter_data["Total_Parameters"],
    width,
    label="Total Parameters"
)

plt.bar(
    x + width / 2,
    parameter_data["Trainable_Parameters"],
    width,
    label="Trainable Parameters"
)

plt.xticks(
    x,
    parameter_data["Model"],
    rotation=25,
    ha="right"
)

plt.ylabel(
    "Number of Parameters"
)

plt.title(
    "Model Parameter Comparison",
    fontsize=17,
    fontweight="bold"
)

plt.grid(
    axis="y",
    linestyle="--",
    alpha=0.35
)

plt.legend()

plt.tight_layout()

plt.savefig(
    os.path.join(
        OUTPUT_DIR,
        "11_parameter_comparison.png"
    ),
    dpi=300,
    bbox_inches="tight"
)

plt.close()

print(
    "Created: 11_parameter_comparison.png"
)


# ============================================================
# CLASS-WISE METRICS
# ============================================================
#
# Exact values currently available.
# ============================================================


class_models = [
    "DenseNet121",
    "EfficientNetB0",
    "Hybrid",
    "Segmented Hybrid + Channel Attention"
]


# ============================================================
# CLASS-WISE PRECISION
# ============================================================

class_precision = pd.DataFrame({

    "Model": class_models,

    "COVID": [
        84.18,
        96.00,
        87.76,
        67.55
    ],

    "Lung Opacity": [
        86.21,
        92.48,
        85.03,
        88.01
    ],

    "Normal": [
        93.47,
        91.78,
        92.19,
        72.76
    ],

    "Viral Pneumonia": [
        69.71,
        90.49,
        86.53,
        71.43
    ]
})


# ============================================================
# CLASS-WISE RECALL
# ============================================================

class_recall = pd.DataFrame({

    "Model": class_models,

    "COVID": [
        91.29,
        92.95,
        83.26,
        44.19
    ],

    "Lung Opacity": [
        86.86,
        87.94,
        90.27,
        54.03
    ],

    "Normal": [
        85.03,
        94.80,
        89.25,
        96.74
    ],

    "Viral Pneumonia": [
        99.26,
        95.54,
        95.54,
        82.71
    ]
})


# ============================================================
# CLASS-WISE F1
# ============================================================

class_f1 = pd.DataFrame({

    "Model": class_models,

    "COVID": [
        87.59,
        94.45,
        85.45,
        53.43
    ],

    "Lung Opacity": [
        86.53,
        90.15,
        87.57,
        66.96
    ],

    "Normal": [
        89.05,
        93.27,
        90.70,
        83.05
    ],

    "Viral Pneumonia": [
        81.90,
        92.95,
        90.81,
        76.66
    ]
})


class_precision.to_csv(
    os.path.join(
        OUTPUT_DIR,
        "classwise_precision.csv"
    ),
    index=False
)

class_recall.to_csv(
    os.path.join(
        OUTPUT_DIR,
        "classwise_recall.csv"
    ),
    index=False
)

class_f1.to_csv(
    os.path.join(
        OUTPUT_DIR,
        "classwise_f1.csv"
    ),
    index=False
)


# ============================================================
# CLASS-WISE GRAPH FUNCTION
# ============================================================

def classwise_graph(
    dataframe,
    filename,
    title
):

    plt.figure(
        figsize=(15, 8)
    )

    x = np.arange(
        len(dataframe)
    )

    markers = [
        "o",
        "s",
        "^",
        "D"
    ]

    classes = [
        "COVID",
        "Lung Opacity",
        "Normal",
        "Viral Pneumonia"
    ]

    for i, class_name in enumerate(classes):

        plt.plot(
            x,
            dataframe[class_name],
            marker=markers[i],
            linewidth=2.5,
            markersize=8,
            label=class_name
        )

    plt.xticks(
        x,
        dataframe["Model"],
        rotation=25,
        ha="right"
    )

    plt.ylabel(
        "Percentage (%)"
    )

    plt.title(
        title,
        fontsize=17,
        fontweight="bold"
    )

    plt.ylim(
        40,
        100
    )

    plt.grid(
        True,
        linestyle="--",
        alpha=0.35
    )

    plt.legend()

    plt.tight_layout()

    path = os.path.join(
        OUTPUT_DIR,
        filename
    )

    plt.savefig(
        path,
        dpi=300,
        bbox_inches="tight"
    )

    plt.close()

    print(
        f"Created: {path}"
    )


# ============================================================
# GRAPH 12
# CLASS-WISE PRECISION
# ============================================================

classwise_graph(
    class_precision,
    "12_classwise_precision.png",
    "Class-Wise Precision Comparison"
)


# ============================================================
# GRAPH 13
# CLASS-WISE RECALL
# ============================================================

classwise_graph(
    class_recall,
    "13_classwise_recall.png",
    "Class-Wise Recall Comparison"
)


# ============================================================
# GRAPH 14
# CLASS-WISE F1
# ============================================================

classwise_graph(
    class_f1,
    "14_classwise_f1.png",
    "Class-Wise F1-Score Comparison"
)


# ============================================================
# CLASS-WISE F1 BY DISEASE
# ============================================================

for disease in [
    "COVID",
    "Lung Opacity",
    "Normal",
    "Viral Pneumonia"
]:

    plt.figure(
        figsize=(13, 7)
    )

    values = class_f1[disease]

    x = np.arange(
        len(class_f1)
    )

    plt.plot(
        x,
        values,
        marker="o",
        linewidth=3,
        markersize=9
    )

    for i, value in enumerate(values):

        plt.text(
            i,
            value + 1,
            f"{value:.2f}%",
            ha="center",
            fontsize=10
        )

    plt.xticks(
        x,
        class_f1["Model"],
        rotation=25,
        ha="right"
    )

    plt.ylabel(
        "F1-Score (%)"
    )

    plt.title(
        f"{disease} F1-Score Across Models",
        fontsize=17,
        fontweight="bold"
    )

    plt.ylim(
        45,
        100
    )

    plt.grid(
        True,
        linestyle="--",
        alpha=0.35
    )

    plt.tight_layout()

    filename = (
        disease
        .lower()
        .replace(" ", "_")
        .replace("-", "_")
        + "_f1_comparison.png"
    )

    plt.savefig(
        os.path.join(
            OUTPUT_DIR,
            filename
        ),
        dpi=300,
        bbox_inches="tight"
    )

    plt.close()

    print(
        f"Created: {filename}"
    )


# ============================================================
# CONFUSION MATRICES
# ============================================================
#
# Known confusion matrices.
# ============================================================


confusion_matrices = {

    "EfficientNetB0": np.array([
        [672, 20, 29, 2],
        [13, 1057, 132, 0],
        [15, 66, 1932, 25],
        [0, 0, 12, 257]
    ]),

    "Hybrid": np.array([
        [602, 61, 51, 9],
        [25, 1085, 91, 1],
        [59, 130, 1819, 30],
        [0, 0, 12, 257]
    ]),

    "Segmented Hybrid + Channel Attention": np.array([
        [639, 153, 605, 49],
        [273, 1299, 779, 53],
        [34, 23, 3943, 76],
        [0, 1, 92, 445]
    ])
}


# ============================================================
# CONFUSION MATRIX GRAPH
# ============================================================

def confusion_matrix_graph(
    matrix,
    title,
    filename
):

    plt.figure(
        figsize=(8, 7)
    )

    plt.imshow(
        matrix,
        interpolation="nearest"
    )

    plt.title(
        title,
        fontsize=16,
        fontweight="bold"
    )

    plt.colorbar()

    classes = [
        "COVID",
        "Lung Opacity",
        "Normal",
        "Viral Pneumonia"
    ]

    plt.xticks(
        np.arange(4),
        classes,
        rotation=30
    )

    plt.yticks(
        np.arange(4),
        classes
    )

    threshold = matrix.max() / 2

    for i in range(
        matrix.shape[0]
    ):

        for j in range(
            matrix.shape[1]
        ):

            plt.text(
                j,
                i,
                str(matrix[i, j]),
                ha="center",
                va="center",
                fontsize=11
            )

    plt.xlabel(
        "Predicted Class"
    )

    plt.ylabel(
        "Actual Class"
    )

    plt.tight_layout()

    plt.savefig(
        os.path.join(
            OUTPUT_DIR,
            filename
        ),
        dpi=300,
        bbox_inches="tight"
    )

    plt.close()

    print(
        f"Created: {filename}"
    )


for name, matrix in confusion_matrices.items():

    filename = (
        name
        .lower()
        .replace(" ", "_")
        .replace("+", "plus")
        .replace("-", "_")
        + "_confusion_matrix.png"
    )

    confusion_matrix_graph(
        matrix,
        f"{name} Confusion Matrix",
        filename
    )


# ============================================================
# TRAINING HISTORIES
# ============================================================
#
# If these CSV files exist in outputs/, the script will
# automatically generate training curves.
#
# ============================================================


history_files = {

    "DenseNet121":
        "outputs/densenet_training_history.csv",

    "EfficientNetB0":
        "outputs/efficientnet_training_history.csv",

    "Hybrid":
        "outputs/hybrid_training_history.csv",

    "Hybrid + Branch Attention":
        "outputs/lungai_hybrid_attention_training.csv",

    "Hybrid + Channel Attention":
        "outputs/lungai_hybrid_channel_attention_training.csv",

    "Segmented Hybrid + Channel Attention":
        "outputs/final_segmented_training_history.csv"
}


# ============================================================
# TRAINING HISTORY GRAPH
# ============================================================

for model_name, history_path in history_files.items():

    if not os.path.exists(
        history_path
    ):

        print(
            f"\nHistory not found for {model_name}:"
        )

        print(
            history_path
        )

        continue

    try:

        history = pd.read_csv(
            history_path
        )

    except Exception as e:

        print(
            f"Could not read {history_path}: {e}"
        )

        continue


    # --------------------------------------------------------
    # NORMALIZE COLUMN NAMES
    # --------------------------------------------------------

    history.columns = [
        str(column).strip().lower()
        for column in history.columns
    ]


    # --------------------------------------------------------
    # ACCURACY CURVE
    # --------------------------------------------------------

    train_accuracy_column = None
    val_accuracy_column = None

    for column in history.columns:

        if column in [
            "accuracy",
            "train_accuracy"
        ]:

            train_accuracy_column = column

        if column in [
            "val_accuracy",
            "validation_accuracy"
        ]:

            val_accuracy_column = column


    if (
        train_accuracy_column is not None
        and val_accuracy_column is not None
    ):

        plt.figure(
            figsize=(11, 7)
        )

        epochs = np.arange(
            1,
            len(history) + 1
        )

        plt.plot(
            epochs,
            history[train_accuracy_column] * 100,
            marker="o",
            linewidth=2.5,
            label="Training Accuracy"
        )

        plt.plot(
            epochs,
            history[val_accuracy_column] * 100,
            marker="s",
            linewidth=2.5,
            label="Validation Accuracy"
        )

        plt.xlabel(
            "Epoch"
        )

        plt.ylabel(
            "Accuracy (%)"
        )

        plt.title(
            f"{model_name} Training vs Validation Accuracy",
            fontsize=16,
            fontweight="bold"
        )

        plt.grid(
            True,
            linestyle="--",
            alpha=0.35
        )

        plt.legend()

        plt.tight_layout()

        filename = (
            model_name
            .lower()
            .replace(" ", "_")
            .replace("+", "plus")
            + "_training_accuracy.png"
        )

        plt.savefig(
            os.path.join(
                OUTPUT_DIR,
                filename
            ),
            dpi=300,
            bbox_inches="tight"
        )

        plt.close()

        print(
            f"Created: {filename}"
        )


    # --------------------------------------------------------
    # LOSS CURVE
    # --------------------------------------------------------

    train_loss_column = None
    val_loss_column = None

    for column in history.columns:

        if column in [
            "loss",
            "train_loss"
        ]:

            train_loss_column = column

        if column in [
            "val_loss",
            "validation_loss"
        ]:

            val_loss_column = column


    if (
        train_loss_column is not None
        and val_loss_column is not None
    ):

        plt.figure(
            figsize=(11, 7)
        )

        epochs = np.arange(
            1,
            len(history) + 1
        )

        plt.plot(
            epochs,
            history[train_loss_column],
            marker="o",
            linewidth=2.5,
            label="Training Loss"
        )

        plt.plot(
            epochs,
            history[val_loss_column],
            marker="s",
            linewidth=2.5,
            label="Validation Loss"
        )

        plt.xlabel(
            "Epoch"
        )

        plt.ylabel(
            "Loss"
        )

        plt.title(
            f"{model_name} Training vs Validation Loss",
            fontsize=16,
            fontweight="bold"
        )

        plt.grid(
            True,
            linestyle="--",
            alpha=0.35
        )

        plt.legend()

        plt.tight_layout()

        filename = (
            model_name
            .lower()
            .replace(" ", "_")
            .replace("+", "plus")
            + "_training_loss.png"
        )

        plt.savefig(
            os.path.join(
                OUTPUT_DIR,
                filename
            ),
            dpi=300,
            bbox_inches="tight"
        )

        plt.close()

        print(
            f"Created: {filename}"
        )


# ============================================================
# FINAL SUMMARY
# ============================================================

print("\n")
print("=" * 70)
print("ALL MODEL COMPARISONS COMPLETED")
print("=" * 70)

print(
    f"\nGraphs saved in:"
)

print(
    os.path.abspath(
        OUTPUT_DIR
    )
)

print("\nGenerated comparison files:")

for file in sorted(
    os.listdir(
        OUTPUT_DIR
    )
):

    print(
        " -",
        file
    )

print("\nDone.")