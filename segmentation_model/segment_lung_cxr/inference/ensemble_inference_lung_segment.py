import os
import torch
import argparse
import pathlib
import pandas as pd
import SimpleITK as sitk
import pydicom

# Dynamic imports to handle different deployment scenarios
try:
    # Try package import (when installed as package)
    from segment_lung_cxr.inference.utils import create_common_parser
    from segment_lung_cxr.inference.inference_lung_segment import (
        _predict_prob_model_input_size,
        _resample_prob_to_original_size,
    )
except ImportError:
    # Try submodule import (when used as git submodule)
    try:
        from submodules.lung_segmentation.segment_lung_cxr.inference.utils import (
            create_common_parser,
        )
        from submodules.lung_segmentation.segment_lung_cxr.inference.inference_lung_segment import (
            _predict_prob_model_input_size,
            _resample_prob_to_original_size,
        )
    except ImportError as e:
        raise ImportError(
            f"Could not import required modules. Tried local, package, and submodule paths. Error: {e}"
        )

"""
This script is used to predict the binary lung masks on the test Chest X Rays using the
pretrained lung segmentation model.User can provide the output prediction directory
name to save the binary lung masks in the given folder.
"""


def _get_channels(model):
    """

    Get number of channels from the trained model.

    Args:

       model(torch.nn.Module): Model architecture

    Returns:

       num_channels(int): Number of channels that the model was trained with.

    """
    first_parameter = next(model.parameters())
    input_shape = first_parameter.size()
    num_channels = input_shape[1]
    return num_channels


def _load_model(lung_segment_model_path):
    """
    Load model from the pretrained lung segmentation model path
    Args:
        lung_segment_model_path(pathlib.Path): Pretrained Lung segmentation
                                               model path
    Returns:
       model(torch.nn.Module): Model architecture
       device(torch.device): Device to test the model on
    """

    device = torch.device("cuda") if torch.cuda.is_available() else torch.device("cpu")
    model = torch.jit.load(str(lung_segment_model_path), map_location=device)
    model.eval()

    return model, device


def _srgb2gray(image):
    # Convert sRGB image to gray scale and rescale results to [0,255]
    channels = [
        sitk.VectorIndexSelectionCast(image, i, sitk.sitkFloat32)
        for i in range(image.GetNumberOfComponentsPerPixel())
    ]
    # linear mapping
    gray_image = (
        1 / 255.0 * (0.2126 * channels[0] + 0.7152 * channels[1] + 0.0722 * channels[2])
    )
    # nonlinear gamma correction
    gray_image = (
        gray_image * sitk.Cast(gray_image <= 0.0031308, sitk.sitkFloat32) * 12.92
        + gray_image ** (1 / 2.4)
        * sitk.Cast(gray_image > 0.0031308, sitk.sitkFloat32)
        * 1.055
        - 0.055
    )
    return sitk.Cast(sitk.RescaleIntensity(gray_image), sitk.sitkUInt8)


def _read_image(file):
    try:
        org_img = sitk.ReadImage(file)
    except:  # noqa E722
        ds = pydicom.dcmread(file)
        org_img = sitk.GetImageFromArray(
            ds.pixel_array, isVector=(len(ds.pixel_array.shape) == 3)
        )
    # Some images have a 3rd dimension of size 1, get rid of it.
    if org_img.GetDimension() != 2 and org_img.GetSize()[2] == 1:
        org_img = org_img[:, :, 0]
    # Some images are grayscale but the channel is repeated three times
    # (gray RGB image).
    if org_img.GetNumberOfComponentsPerPixel() > 1:
        org_img = _srgb2gray(org_img)

    return org_img


def _resample_cxr(new_size, gaussian_sigma, org_img):
    """
    Downsample the input image to the given new_size. To avoid aliasing
    artifacts you may want to blur the image before the downsampling operation.
    This is important if your image contains high frequency data.
    Args:
        new_size: The size of the resampled image in pixels.
        gaussian_sigma(scalar or tuple with image dimension length): If given,
               blur the image with a Gaussian with the given standard
               deviation(s) before resampling.
        file (str): File path to image we want to resample.
    Returns:
        Tuple (SimpleITK.Image, SimpleITK.Image): Original image and it's
                                                normalized resampled image.
    """

    new_spacing = [
        sz * spc / nsz
        for nsz, sz, spc in zip(new_size, org_img.GetSize(), org_img.GetSpacing())
    ]
    smoothed_image = sitk.SmoothingRecursiveGaussian(org_img, gaussian_sigma)
    resampled_for_seg = sitk.Resample(
        smoothed_image,
        new_size,
        sitk.Transform(),
        sitk.sitkLinear,
        org_img.GetOrigin(),
        new_spacing,
        org_img.GetDirection(),
        0,
        sitk.sitkFloat32,
    )

    return resampled_for_seg


def postprocess_segmentation(img):
    """
    Post process the predicted lung segmentation to keep only the two largest
    connected components (left and right lungs). Fill holes in the lungs after
    """
    lung_labels = [1, 2]

    disjointed_segmentation_image = sitk.RelabelComponent(
        sitk.ConnectedComponent(img), sortByObjectSize=True
    )

    only_lungs_img = (disjointed_segmentation_image == lung_labels[0]) + (
        disjointed_segmentation_image == lung_labels[1]
    )

    return sitk.BinaryFillhole(only_lungs_img)


def get_ensemble_lung_segmentation(
    file_path, models, device, img_sizes, patch_sizes, post_process, threshold=0.5
):
    """
    Get the ensemble lung segmentation mask for a given file from multiple models

    Limitations:
    - The ensemble image is computed by averaging the predictions from multiple models,
    which if one of the predictions is significantly worse than the others, it may
    negatively impact the final result.

    Args:
        file_path (str): Path to the input image file.
        models (list): List of trained lung segmentation models.
        device (torch.device): Device to run the models on.
        img_sizes (list): List of image sizes for each model.
        patch_sizes (list): List of patch sizes for each model.
        post_process (bool): Whether to apply post-processing to the segmentation mask.
        threshold (float): Threshold for binarizing the segmentation mask.

    Returns:
        SimpleITK.Image: The ensemble lung segmentation mask.
    """
    original_img = _read_image(file_path)

    result = sitk.Image(original_img.GetSize()[0:2] + (len(models),), sitk.sitkFloat32)
    result.SetOrigin(original_img.GetOrigin()[0:2] + (1,))
    result.SetSpacing(original_img.GetSpacing()[0:2] + (1,))

    for i, (model, model_input_size, patch_size) in enumerate(
        zip(models, img_sizes, patch_sizes)
    ):
        prob_model_input_size = _predict_prob_model_input_size(
            original_img, model, device, model_input_size, patch_size
        )

        # Use tuple for multidimensional indexing to avoid PyTorch deprecation warning
        result[(slice(None), slice(None), i)] = _resample_prob_to_original_size(
            prob_model_input_size, original_img
        )

    pred_mask = (
        sitk.MeanProjection(result, projectionDimension=2)[slice(None), slice(None), 0]
        > threshold
    )

    if post_process:
        pred_mask = postprocess_segmentation(pred_mask)

    return pred_mask


def main(argv=None):

    common_parser = create_common_parser()

    parser = argparse.ArgumentParser(
        description="Ensemble Lung Segmentation Model in Chest X Rays.",
        parents=[common_parser],
    )

    parser.add_argument(
        "lung_segmentation_model_paths",
        nargs="+",
        type=str,
        help="List of model paths for pretrained lung segmentation. "
        "List of models should be in the order of increasing size "
        "the model inputs was trained on.",
    )

    parser.add_argument(
        "--img_sizes",
        nargs="+",
        type=int,
        help="Image sizes to resample the input test images for the model to predict on. "
        "Should be provided in pairs (height, width) for each model.",
    )

    parser.add_argument(
        "--patch_sizes",
        nargs="+",
        type=int,
        help="Patch sizes to test the model. Should be provided in pairs (height, width) for each model.",
    )
    args = parser.parse_args()

    if len(args.patch_sizes) % 2 != 0:
        raise ValueError("Provided length for patch sizes must be even to form pairs.")

    patch_sizes = [
        list(args.patch_sizes[i : i + 2])  # noqa: E203
        for i in range(0, len(args.patch_sizes), 2)
    ]

    if len(args.img_sizes) % 2 != 0:
        raise ValueError("Provided length for image sizes must be even to form pairs.")

    img_sizes = [
        list(args.img_sizes[i : i + 2])  # noqa: E203
        for i in range(0, len(args.img_sizes), 2)
    ]

    # Check if no. of model paths are same as no. of patch sizes and img_sizes provided.
    if len(args.lung_segmentation_model_paths) != len(patch_sizes) or len(
        args.lung_segmentation_model_paths
    ) != len(img_sizes):
        raise ValueError(
            "The number of model paths must match the number of patch sizes and image sizes."
        )

    models = []

    for model_path in args.lung_segmentation_model_paths:
        model, device = _load_model(model_path)
        models.append(model)

    df = pd.read_csv(args.input_csv_path)
    if not os.path.exists(args.output_pred_dir):
        os.makedirs(args.output_pred_dir)

    csv_absolute_path = args.input_csv_path.absolute().parent

    for file_path in df["cxr_file"]:

        # File names listed in the csv input file are either absolute
        # paths or relative to the csv location.
        if not pathlib.Path(file_path).is_file():

            file_path = str((csv_absolute_path / file_path).resolve())

        predicted_mask = get_ensemble_lung_segmentation(
            file_path,
            models,
            device,
            img_sizes,
            patch_sizes,
            args.post_process,
            args.threshold,
        )

        sitk.WriteImage(
            predicted_mask,
            str(
                pathlib.Path(args.output_pred_dir)
                / (pathlib.Path(file_path).stem + ".nrrd")
            ),
            useCompression=True,
        )

    df["pred_seg_file"] = df["cxr_file"].apply(
        lambda x: str(
            pathlib.Path(args.output_pred_dir) / (pathlib.Path(x).stem + ".nrrd")
        )
    )

    df.to_csv(args.input_csv_path, index=False)


if __name__ == "__main__":
    main()
