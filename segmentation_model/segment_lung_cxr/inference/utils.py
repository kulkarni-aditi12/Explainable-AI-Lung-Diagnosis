import argparse
import pathlib
import pandas as pd


def csv_path(path, required_columns={}):
    """
    Define the csv_path type for use with argparse. Checks
    that the given path string is a path to a csv file and that the
    header of the csv file contains the required columns.
    """
    p = pathlib.Path(path)
    required_columns = set(required_columns)
    if p.is_file():
        try:  # only read the csv header
            expected_columns_exist = required_columns.issubset(
                set(pd.read_csv(path, nrows=0).columns.tolist())
            )
            if expected_columns_exist:
                return p
            else:
                raise argparse.ArgumentTypeError(
                    f"Invalid argument ({path}), does not contain all expected columns."
                )
        except UnicodeDecodeError:
            raise argparse.ArgumentTypeError(
                f"Invalid argument ({path}), not a csv file."
            )
    else:
        raise argparse.ArgumentTypeError(f"Invalid argument ({path}), not a file.")


def create_common_parser():
    """
    Create a parent parser with common arguments that can be shared across scripts.

    Returns:
        argparse.ArgumentParser: Parent parser with common arguments (add_help=False)
    """
    parent_parser = argparse.ArgumentParser(add_help=False)

    # Input CSV path - required for both scripts (positional)
    parent_parser.add_argument(
        "input_csv_path",
        type=lambda x: csv_path(x, required_columns=["cxr_file"]),
        help="Input CSV path containing column named as 'cxr_file' which represents "
        "paths of CXRs to be processed",
    )

    # Optional arguments common to both scripts
    parent_parser.add_argument(
        "--batch_size", type=int, default=8, help="Batch size to test the model"
    )

    parent_parser.add_argument(
        "--threshold",
        type=float,
        default=0.5,
        help="Threshold to convert the predicted scores to binary lung mask. "
        "If prob. > threshold --> lung voxel, else --> background",
    )

    parent_parser.add_argument(
        "--num_workers",
        type=int,
        default=4,
        help="Number of sub processes that tells the data loader instance to use for data loading",
    )

    parent_parser.add_argument(
        "--post_process",
        type=lambda x: str(x).lower() == "true",
        help="Whether to apply post-processing to the predicted masks",
        required=True,
    )

    parent_parser.add_argument(
        "--output_pred_dir",
        type=str,
        default=".",
        help="Output Directory to save the prediction images in their original resolution",
    )

    return parent_parser
