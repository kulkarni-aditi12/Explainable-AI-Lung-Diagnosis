import os
from PIL import Image
import numpy as np

BASE_DIR = r"C:\Users\aditi\OneDrive\Desktop\Lung_AI\lungAI_project"
DATASET_DIR = os.path.join(
    BASE_DIR,
    "data",
    "COVID-19_Radiography_Dataset",
    "COVID-19_Radiography_Dataset"
)

CLASSES = [
    "COVID",
    "Lung_Opacity",
    "Normal",
    "Viral Pneumonia"
]

print("=" * 70)
print("LUNG MASK VERIFICATION")
print("=" * 70)

for class_name in CLASSES:

    class_dir = os.path.join(DATASET_DIR, class_name)
    image_dir = os.path.join(class_dir, "images")
    mask_dir = os.path.join(class_dir, "masks")

    print(f"\n[{class_name}]")

    if not os.path.exists(image_dir):
        print("❌ Images folder not found")
        continue

    if not os.path.exists(mask_dir):
        print("❌ Masks folder not found")
        continue

    image_files = [
        f for f in os.listdir(image_dir)
        if f.lower().endswith((".png", ".jpg", ".jpeg"))
    ]

    mask_files = [
        f for f in os.listdir(mask_dir)
        if f.lower().endswith((".png", ".jpg", ".jpeg"))
    ]

    print(f"Images : {len(image_files)}")
    print(f"Masks  : {len(mask_files)}")

    if len(image_files) == 0:
        print("❌ No images found")
        continue

    if len(mask_files) == 0:
        print("❌ No masks found")
        continue

    image_names = {
        os.path.splitext(f)[0]
        for f in image_files
    }

    mask_names = {
        os.path.splitext(f)[0]
        for f in mask_files
    }

    matched = image_names & mask_names
    missing_masks = image_names - mask_names
    extra_masks = mask_names - image_names

    print(f"Matched : {len(matched)}")
    print(f"Missing masks : {len(missing_masks)}")
    print(f"Extra masks   : {len(extra_masks)}")

    if len(matched) > 0:

        sample_name = sorted(matched)[0]

        image_path = None
        mask_path = None

        for f in image_files:
            if os.path.splitext(f)[0] == sample_name:
                image_path = os.path.join(image_dir, f)
                break

        for f in mask_files:
            if os.path.splitext(f)[0] == sample_name:
                mask_path = os.path.join(mask_dir, f)
                break

        image = Image.open(image_path).convert("L")
        mask = Image.open(mask_path).convert("L")

        image_array = np.array(image)
        mask_array = np.array(mask)

        print(f"Sample image : {os.path.basename(image_path)}")
        print(f"Image size   : {image.size}")
        print(f"Mask size    : {mask.size}")
        print(f"Mask min     : {mask_array.min()}")
        print(f"Mask max     : {mask_array.max()}")
        print(f"Mask mean    : {mask_array.mean():.2f}")

        unique_values = np.unique(mask_array)

        if len(unique_values) <= 10:
            print(f"Mask values  : {unique_values}")
        else:
            print(f"Mask values  : {len(unique_values)} unique values")

        if image.size == mask.size:
            print("✅ Image and mask dimensions match")
        else:
            print("⚠️ Image and mask dimensions DO NOT match")

        if mask_array.max() > 0:
            print("✅ Mask contains foreground pixels")
        else:
            print("❌ Mask is completely empty")

print("\n" + "=" * 70)
print("VERIFICATION COMPLETE")
print("=" * 70)