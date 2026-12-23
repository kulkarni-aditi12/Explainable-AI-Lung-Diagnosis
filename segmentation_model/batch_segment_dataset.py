import sys
import csv
import subprocess
from pathlib import Path

import numpy as np
import pandas as pd
import SimpleITK as sitk


PROJECT_ROOT = Path(__file__).resolve().parent.parent

DATASET_ROOT = (
    PROJECT_ROOT
    / "data"
    / "COVID-19_Radiography_Dataset"
    / "COVID-19_Radiography_Dataset"
)

SEGMENTATION_ROOT = Path(__file__).resolve().parent

WEIGHTS = (
    SEGMENTATION_ROOT
    / "segment_lung_cxr"
    / "data"
    / "weights"
    / "cxr_lung_segment_excluding_heart_224.pt"
)

TEMP_ROOT = SEGMENTATION_ROOT / "batch_temp"
PREDICTION_ROOT = SEGMENTATION_ROOT / "batch_predictions"
OUTPUT_ROOT = SEGMENTATION_ROOT / "segmented_dataset"

CLASSES = [
    "COVID",
    "Lung_Opacity",
    "Normal",
    "Viral Pneumonia",
]

IMAGE_EXTENSIONS = {
    ".png",
    ".jpg",
    ".jpeg",
    ".bmp",
    ".tif",
    ".tiff",
}


def check_paths():
    print("=" * 70)
    print("CHECKING PATHS")
    print("=" * 70)

    print("Dataset :", DATASET_ROOT)
    print("Weights :", WEIGHTS)
    print("Output  :", OUTPUT_ROOT)

    if not DATASET_ROOT.is_dir():
        raise FileNotFoundError(f"Dataset folder not found:\n{DATASET_ROOT}")

    if not WEIGHTS.is_file():
        raise FileNotFoundError(f"Segmentation weights not found:\n{WEIGHTS}")

    for class_name in CLASSES:
        class_dir = DATASET_ROOT / class_name
        if not class_dir.is_dir():
            raise FileNotFoundError(f"Class folder not found:\n{class_dir}")

    print("All required paths found.\n")


def find_images():
    records = []

    for class_name in CLASSES:
        class_dir = DATASET_ROOT / class_name

        files = sorted(
            p for p in class_dir.iterdir()
            if p.is_file() and p.suffix.lower() in IMAGE_EXTENSIONS
        )

        print(f"{class_name}: {len(files)} images")

        for image_path in files:
            records.append((class_name, image_path))

    print(f"\nTotal images: {len(records)}\n")
    return records


def create_directories():
    TEMP_ROOT.mkdir(parents=True, exist_ok=True)
    PREDICTION_ROOT.mkdir(parents=True, exist_ok=True)
    OUTPUT_ROOT.mkdir(parents=True, exist_ok=True)

    for class_name in CLASSES:
        (OUTPUT_ROOT / class_name / "images").mkdir(
            parents=True,
            exist_ok=True,
        )
        (OUTPUT_ROOT / class_name / "masks").mkdir(
            parents=True,
            exist_ok=True,
        )


def create_inference_csv(records):
    csv_path = TEMP_ROOT / "all_inputs.csv"

    with open(csv_path, "w", newline="", encoding="utf-8") as f:
        writer = csv.writer(f)
        writer.writerow(["cxr_file"])

        for _, image_path in records:
            writer.writerow([str(image_path.resolve())])

    return csv_path


def run_segmentation(csv_path):
    command = [
        sys.executable,
        "-m",
        "segment_lung_cxr.inference.inference_lung_segment",
        str(csv_path),
        str(WEIGHTS),
        "--output_pred_dir",
        str(PREDICTION_ROOT),
        "--img_size",
        "224",
        "224",
        "--patch_size",
        "224",
        "224",
        "--post_process",
        "True",
    ]

    print("=" * 70)
    print("RUNNING NIAID LUNG SEGMENTATION")
    print("=" * 70)
    print("This can take a long time on CPU.")
    print()

    result = subprocess.run(
        command,
        cwd=SEGMENTATION_ROOT,
    )

    if result.returncode != 0:
        raise RuntimeError(
            f"Segmentation command failed with exit code {result.returncode}"
        )

    print("\nSegmentation inference completed.\n")


def apply_mask(original_path, mask_path, output_image_path, output_mask_path):
    original = sitk.ReadImage(str(original_path))
    mask = sitk.ReadImage(str(mask_path))

    # The NIAID inference output should already match the original image size.
    # Resample only if a size mismatch occurs.
    if original.GetSize() != mask.GetSize():
        mask = sitk.Resample(
            mask,
            original,
            sitk.Transform(),
            sitk.sitkNearestNeighbor,
            0,
            sitk.sitkUInt8,
        )

    mask = sitk.Cast(mask > 0, sitk.sitkUInt8)

    original_array = sitk.GetArrayFromImage(original)
    mask_array = sitk.GetArrayFromImage(mask)

    if original_array.ndim == 3 and mask_array.ndim == 2:
        mask_array = np.expand_dims(mask_array, axis=-1)

    masked_array = original_array * mask_array

    if original_array.dtype == np.uint8:
        masked_array = np.clip(masked_array, 0, 255).astype(np.uint8)
    elif original_array.dtype == np.uint16:
        masked_array = np.clip(masked_array, 0, 65535).astype(np.uint16)
    else:
        masked_array = masked_array.astype(original_array.dtype)

    is_vector = original.GetNumberOfComponentsPerPixel() > 1

    masked_image = sitk.GetImageFromArray(
        masked_array,
        isVector=is_vector,
    )
    masked_image.CopyInformation(original)

    mask_array_2d = np.squeeze(mask_array)
    mask_image = sitk.GetImageFromArray(
        (mask_array_2d > 0).astype(np.uint8) * 255
    )
    mask_image.CopyInformation(original)

    sitk.WriteImage(
        masked_image,
        str(output_image_path),
        useCompression=True,
    )

    sitk.WriteImage(
        mask_image,
        str(output_mask_path),
        useCompression=True,
    )


def process_dataset(records):
    print("=" * 70)
    print("CREATING LUNG-FOCUSED DATASET")
    print("=" * 70)

    total = len(records)
    processed = 0
    skipped = 0
    missing_masks = 0
    errors = 0

    for index, (class_name, image_path) in enumerate(records, start=1):
        stem = image_path.stem

        prediction_path = PREDICTION_ROOT / f"{stem}.nrrd"

        output_image_path = (
            OUTPUT_ROOT / class_name / "images" / f"{stem}.png"
        )

        output_mask_path = (
            OUTPUT_ROOT / class_name / "masks" / f"{stem}_mask.png"
        )

        if output_image_path.exists() and output_mask_path.exists():
            skipped += 1
            continue

        if not prediction_path.exists():
            missing_masks += 1
            print(f"\nMissing mask: {stem}.nrrd")
            continue

        try:
            apply_mask(
                image_path,
                prediction_path,
                output_image_path,
                output_mask_path,
            )
            processed += 1

        except Exception as e:
            errors += 1
            print(f"\nERROR: {class_name}/{image_path.name}")
            print(e)

        if index % 250 == 0 or index == total:
            print(
                f"[{index}/{total}] "
                f"processed={processed}, "
                f"skipped={skipped}, "
                f"missing={missing_masks}, "
                f"errors={errors}"
            )

    return processed, skipped, missing_masks, errors


def create_summary(records):
    rows = []

    for class_name in CLASSES:
        original_count = sum(
            1 for c, _ in records if c == class_name
        )

        image_dir = OUTPUT_ROOT / class_name / "images"
        mask_dir = OUTPUT_ROOT / class_name / "masks"

        image_count = sum(
            1 for p in image_dir.iterdir()
            if p.is_file() and p.suffix.lower() == ".png"
        )

        mask_count = sum(
            1 for p in mask_dir.iterdir()
            if p.is_file() and p.name.endswith("_mask.png")
        )

        rows.append(
            {
                "class": class_name,
                "original_images": original_count,
                "segmented_images": image_count,
                "masks": mask_count,
            }
        )

    df = pd.DataFrame(rows)

    summary_path = OUTPUT_ROOT / "segmentation_summary.csv"
    df.to_csv(summary_path, index=False)

    print("\n" + "=" * 70)
    print("FINAL SUMMARY")
    print("=" * 70)
    print(df.to_string(index=False))
    print(f"\nSummary saved to:\n{summary_path}")

    return df


def main():
    print("\n" + "=" * 70)
    print("LUNG SEGMENTATION DATASET PREPROCESSING")
    print("=" * 70 + "\n")

    check_paths()
    create_directories()

    records = find_images()

    if not records:
        raise RuntimeError("No images were found.")

    # Run inference only for masks that do not already exist.
    missing_records = [
        (class_name, image_path)
        for class_name, image_path in records
        if not (PREDICTION_ROOT / f"{image_path.stem}.nrrd").exists()
    ]

    print(f"Existing prediction masks: {len(records) - len(missing_records)}")
    print(f"Images requiring segmentation: {len(missing_records)}\n")

    if missing_records:
        csv_path = create_inference_csv(missing_records)
        print(f"Inference CSV: {csv_path}\n")
        run_segmentation(csv_path)
    else:
        print("All prediction masks already exist. Skipping inference.\n")

    processed, skipped, missing_masks, errors = process_dataset(records)

    create_summary(records)

    print("\n" + "=" * 70)
    print("DONE")
    print("=" * 70)
    print(f"Processed      : {processed}")
    print(f"Already existed: {skipped}")
    print(f"Missing masks  : {missing_masks}")
    print(f"Errors         : {errors}")
    print(f"\nOutput dataset : {OUTPUT_ROOT}")
    print("=" * 70)


if __name__ == "__main__":
    main()
