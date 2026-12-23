import json
import numpy as np

from tensorflow.keras.models import load_model


# ============================================================
# LOAD CLASS MAPPING
# ============================================================

with open(
    "class_indices_4class.json",
    "r"
) as f:

    class_indices = json.load(f)


print("Class Mapping:")
print(class_indices)


# ============================================================
# LOAD MODEL
# ============================================================

model = load_model(
    "models/densenet_v2_best.keras"
)


# ============================================================
# PRINT MODEL INFORMATION
# ============================================================

print("\nModel loaded successfully.")

print(
    "Number of output classes:",
    model.output_shape[-1]
)


# ============================================================
# VERIFY CLASS MAPPING
# ============================================================

print("\nClass order:")

for class_name, index in class_indices.items():

    print(
        f"{index} -> {class_name}"
    )


print("\nModel verification complete.")