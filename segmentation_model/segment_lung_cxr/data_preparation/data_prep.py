import glob
import SimpleITK as sitk
import pathlib
import argparse
import json
import pandas as pd

"""
This script scales the reference masks of covid19 lung segmentation dataset
(https://github.com/v7labs/covid-19-xray-dataset) to [0,1] and saves the
modified file in the same input directory with the same filename.
"""


def scale_reference_mask(file):
    """

    This function scales the reference binary mask file from [0,255] to [0,1]
    ''

    Args:
        file(string): Input lung binary mask file

    Returns:
          ---

    """
    img = sitk.ReadImage(file) == 255
    sitk.WriteImage(img, str(pathlib.Path(file).parent / pathlib.Path(file).name))


def _get_all_files(
    input_json_dir, input_cxr_dir, input_reference_mask_dir, output_csv_filename
):
    """

    This function grabs all the Chest X Ray files and their corresponding reference
    binary masks from the json files.
    ''

    Args:
        input_json_dir(pathlib.Path): Input JSON directory containing json files
                                      containing relative information\
                                      about Chest X Ray and the matching reference
                                      label filename.
        input_cxr_dir(pathlib.Path):Input Chest X Ray mask directory containing
                                    annotations for covid19 dataset.
        input_reference_mask_dir(pathlib.Path): Input reference mask directory
                                               containing annotations for covid19
                                               dataset.
        output_csv_filename(string): Output CSV filename containing paths for
                                     Chest X Ray and corresponding \
                                      reference label in 'cxr_file' and 'ref_seg_file'
                                      columns respectively.

    Returns:
          ---

    """
    all_json_files = glob.glob(str(pathlib.Path(input_json_dir) / "*.json"))
    cxr_files = []
    seg_files = []
    for file in all_json_files:
        with open(file) as f:
            data = json.load(f)
            cxr_file = str(pathlib.Path(input_cxr_dir) / data["image"]["filename"])
            seg_file = str(
                pathlib.Path(input_reference_mask_dir)
                / (data["image"]["url"].split("/")[5] + ".png")
            )
            scale_reference_mask(seg_file)
            cxr_files.append(cxr_file)
            seg_files.append(seg_file)

    return cxr_files, seg_files


def has_positive_mask(mask_path):

    img = sitk.GetArrayFromImage(sitk.ReadImage(mask_path))
    return (img == 1).any()


def main(argv=None):
    parser = argparse.ArgumentParser(description="Data preparation script")

    parser.add_argument(
        "input_json_dir",
        type=pathlib.Path,
        help="Input JSON directory containing json files containing relative information\
             about Chest X Ray and the matching reference label filename",
    )

    parser.add_argument(
        "input_cxr_dir",
        type=pathlib.Path,
        help="Input Chest X Ray mask directory containing annotations for covid19 dataset",
    )

    parser.add_argument(
        "input_reference_mask_dir",
        type=pathlib.Path,
        help="Input reference mask directory containing annotations for covid19 dataset",
    )

    parser.add_argument(
        "output_csv_filename",
        type=pathlib.Path,
        help="Output CSV filename containing paths for Chest X Ray and corresponding \
              reference label in 'cxr_file' and 'ref_seg_file'  columns respectively. ",
    )

    args = parser.parse_args()

    cxr_files, seg_files = _get_all_files(
        args.input_json_dir,
        args.input_cxr_dir,
        args.input_reference_mask_dir,
        args.output_csv_filename,
    )

    all_files = pd.DataFrame({"cxr_file": cxr_files, "ref_seg_file": seg_files})

    # Remove files where the reference mask does not have any positive pixels
    all_files = all_files[all_files["ref_seg_file"].apply(has_positive_mask)]

    all_files.to_csv(args.output_csv_filename, index=False)


if __name__ == "__main__":
    main()
