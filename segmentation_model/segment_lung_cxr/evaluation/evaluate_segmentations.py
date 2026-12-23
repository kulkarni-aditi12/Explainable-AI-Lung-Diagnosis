import numpy as np
import pandas as pd
import SimpleITK as sitk
from enum import Enum
import pathlib
import argparse

"""
This script computes various Overlap and Surface Distance measures from the
reference and the predicted binary masks by the segmentation model. User has to
provide the input CSV filename with column names 'ref_seg_file' and 'pred_seg_file'
with each representing the filepaths for reference and the corresponding
predicted binary masks respectively.
Code based on the SimpleITK Segmentation Evaluation Jupyter notebook.
(https://github.com/InsightSoftwareConsortium/SimpleITK-Notebooks/blob/master/Python/34_Segmentation_Evaluation.ipynb)
"""


class OverlapMeasures(Enum):
    jaccard, dice, volume_similarity, false_negative, false_positive = range(5)


class SurfaceDistanceMeasures(Enum):
    (
        hausdorff_distance,
        mean_surface_distance,
        median_surface_distance,
        std_surface_distance,
        max_surface_distance,
    ) = range(5)


def _compute_metrics(input_csv_path):
    """

    This function computes  Overlap and Surface Distance metrics from reference files
    and predicted segmentation files.Input CSV path must have column names of
    'ref_seg_file' and 'pred_seg_file' with each column representing the reference segmentation
    and the corresponding predicted segmentation file respectively.
    ''

    Args:
        input_csv_path(pathlib.Path): Input CSV path containing test Chest X Ray paths
                                      with column names as 'cxr_file' and 'ref_seg_file'

    Returns:
          ---

    """
    df = pd.read_csv(str(input_csv_path))

    # Empty numpy arrays to hold the results
    overlap_results = np.zeros((len(df), len(OverlapMeasures.__members__.items())))
    surface_distance_results = np.zeros(
        (len(df), len(SurfaceDistanceMeasures.__members__.items()))
    )

    # Compute the evaluation criteria

    # Note that for the overlap measures filter, because we are dealing with a single label(i.e:,1 we
    # use the combined, all labels, evaluation measures without passing a specific label to the methods.

    overlap_measures_filter = sitk.LabelOverlapMeasuresImageFilter()
    hausdorff_distance_filter = sitk.HausdorffDistanceImageFilter()

    for i in range(len(df)):
        reference_segmentation = sitk.ReadImage(df["ref_seg_file"][i])
        seg = sitk.ReadImage(df["pred_seg_file"][i])

        if len(seg.GetSize()) > 2:
            seg = seg[:, :, 0, 0]

        reference_segmentation = sitk.Cast(
            sitk.RescaleIntensity(reference_segmentation), sitk.sitkUInt8
        )

        seg = sitk.Cast(sitk.RescaleIntensity(seg), sitk.sitkUInt8)
        reference_segmentation.SetSpacing(seg.GetSpacing())
        reference_segmentation.SetDirection(seg.GetDirection())
        reference_segmentation.SetOrigin(seg.GetOrigin())

        ref_arr = sitk.GetArrayFromImage(reference_segmentation)
        if np.unique(ref_arr).shape[0] == 2:
            # Use the absolute values of the distance map to compute the surface distances
            # (distance map sign, outside or inside relationship, is irrelevant)
            reference_distance_map = sitk.Abs(
                sitk.SignedMaurerDistanceMap(
                    reference_segmentation, squaredDistance=False, useImageSpacing=True
                )
            )
            reference_surface = sitk.LabelContour(reference_segmentation)

            statistics_image_filter = sitk.StatisticsImageFilter()
            # Get the number of pixels in the reference surface by counting all pixels that are 1.
            statistics_image_filter.Execute(reference_surface)
            num_reference_surface_pixels = int(statistics_image_filter.GetSum())
            # Overlap measures
            overlap_measures_filter.Execute(reference_segmentation, seg)
            overlap_results[i, OverlapMeasures.jaccard.value] = (
                overlap_measures_filter.GetJaccardCoefficient()
            )
            overlap_results[i, OverlapMeasures.dice.value] = (
                overlap_measures_filter.GetDiceCoefficient()
            )

            overlap_results[i, OverlapMeasures.volume_similarity.value] = (
                overlap_measures_filter.GetVolumeSimilarity()
            )
            overlap_results[i, OverlapMeasures.false_negative.value] = (
                overlap_measures_filter.GetFalseNegativeError()
            )
            overlap_results[i, OverlapMeasures.false_positive.value] = (
                overlap_measures_filter.GetFalsePositiveError()
            )

            print(overlap_measures_filter.GetDiceCoefficient())
            # Hausdorff distance
            hausdorff_distance_filter.Execute(reference_segmentation, seg)

            surface_distance_results[
                i, SurfaceDistanceMeasures.hausdorff_distance.value
            ] = hausdorff_distance_filter.GetHausdorffDistance()

            # Symmetric surface distance measures

            segmented_distance_map = sitk.Abs(
                sitk.SignedMaurerDistanceMap(
                    seg, squaredDistance=False, useImageSpacing=True
                )
            )
            segmented_surface = sitk.LabelContour(seg)

            # Multiply the binary surface segmentations with the distance maps. The resulting distance
            # maps contain non-zero values only on the surface (they can also contain zero on the surface)
            seg2ref_distance_map = reference_distance_map * sitk.Cast(
                segmented_surface, sitk.sitkFloat32
            )
            ref2seg_distance_map = segmented_distance_map * sitk.Cast(
                reference_surface, sitk.sitkFloat32
            )

            # Get the number of pixels in the reference surface by counting all pixels that are 1.
            statistics_image_filter.Execute(segmented_surface)
            num_segmented_surface_pixels = int(statistics_image_filter.GetSum())

            # Get all non-zero distances and then add zero distances if required.
            seg2ref_distance_map_arr = sitk.GetArrayViewFromImage(seg2ref_distance_map)
            seg2ref_distances = list(
                seg2ref_distance_map_arr[seg2ref_distance_map_arr != 0]
            )
            seg2ref_distances = seg2ref_distances + list(
                np.zeros(num_segmented_surface_pixels - len(seg2ref_distances))
            )
            ref2seg_distance_map_arr = sitk.GetArrayViewFromImage(ref2seg_distance_map)
            ref2seg_distances = list(
                ref2seg_distance_map_arr[ref2seg_distance_map_arr != 0]
            )
            ref2seg_distances = ref2seg_distances + list(
                np.zeros(num_reference_surface_pixels - len(ref2seg_distances))
            )

            all_surface_distances = seg2ref_distances + ref2seg_distances

            # The maximum of the symmetric surface distances is the Hausdorff distance between the surfaces. In
            # general, it is not equal to the Hausdorff distance between all voxel/pixel points of the two
            # segmentations, though in our case it is. More on this below.
            surface_distance_results[
                i, SurfaceDistanceMeasures.mean_surface_distance.value
            ] = np.mean(all_surface_distances)
            surface_distance_results[
                i, SurfaceDistanceMeasures.median_surface_distance.value
            ] = np.median(all_surface_distances)
            surface_distance_results[
                i, SurfaceDistanceMeasures.std_surface_distance.value
            ] = np.std(all_surface_distances)
            surface_distance_results[
                i, SurfaceDistanceMeasures.max_surface_distance.value
            ] = np.max(all_surface_distances)

        else:
            overlap_results[i, OverlapMeasures.jaccard.value] = float("NaN")
            overlap_results[i, OverlapMeasures.dice.value] = float("NaN")
            overlap_results[i, OverlapMeasures.volume_similarity.value] = float("NaN")
            overlap_results[i, OverlapMeasures.false_negative.value] = float("NaN")
            overlap_results[i, OverlapMeasures.false_positive.value] = float("NaN")
            surface_distance_results[
                i, SurfaceDistanceMeasures.hausdorff_distance.value
            ] = float("NaN")
            surface_distance_results[
                i, SurfaceDistanceMeasures.mean_surface_distance.value
            ] = float("NaN")
            surface_distance_results[
                i, SurfaceDistanceMeasures.median_surface_distance.value
            ] = float("NaN")
            surface_distance_results[
                i, SurfaceDistanceMeasures.std_surface_distance.value
            ] = float("NaN")
            surface_distance_results[
                i, SurfaceDistanceMeasures.max_surface_distance.value
            ] = float("NaN")
        # Graft our results matrix into pandas data frames
        overlap_results_df = pd.DataFrame(
            data=overlap_results,
            index=list(range(len(overlap_results))),
            columns=[name for name, _ in OverlapMeasures.__members__.items()],
        )
        surface_distance_results_df = pd.DataFrame(
            data=surface_distance_results,
            index=list(range(len(overlap_results))),
            columns=[name for name, _ in SurfaceDistanceMeasures.__members__.items()],
        )

        overlap_results_with_filenames = [
            df["ref_seg_file"],
            df["pred_seg_file"],
            overlap_results_df,
        ]
        surface_distance_results_with_filenames = [
            df["ref_seg_file"],
            df["pred_seg_file"],
            surface_distance_results_df,
        ]

        overlap_results_with_filenames = pd.concat(
            overlap_results_with_filenames, axis=1
        )
        surface_distance_results_with_filenames = pd.concat(
            surface_distance_results_with_filenames, axis=1
        )

    return overlap_results_with_filenames, surface_distance_results_with_filenames


def main(argv=None):
    parser = argparse.ArgumentParser(
        description="Metric evaluation between reference and \
                                                  predicted segmentations"
    )
    parser.add_argument(
        "input_csv_path",
        type=pathlib.Path,
        help="Input CSV path containing column names as 'cxr_file' ,'ref_seg_file' representing the \
                        filepaths for the input test Chest X Ray and the prediction file ",
    )
    parser.add_argument(
        "output_overlap_results_filename",
        type=str,
        help="Output CSV file containing overlap results",
    )
    parser.add_argument(
        "output_surface_distance_results_filename",
        type=str,
        help="Output CSV file containing surface distance measure \
                        results",
    )
    args = parser.parse_args()

    overlap_results_df, surface_distance_results_df = _compute_metrics(
        args.input_csv_path
    )
    overlap_results_df.to_csv(args.output_overlap_results_filename, index=False)
    surface_distance_results_df.to_csv(
        args.output_surface_distance_results_filename, index=False
    )


if __name__ == "__main__":
    main()
