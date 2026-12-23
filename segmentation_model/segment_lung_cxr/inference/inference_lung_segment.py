import os
import torch
import argparse
import pathlib
import pandas as pd
import numpy as np
import SimpleITK as sitk
import pydicom
from monai.transforms import Compose, Activations
from monai.transforms import (
    LoadImaged,
    Resized,
    NormalizeIntensityd,
    RepeatChanneld,
    ScaleIntensityd,
)
import monai
from monai.data import list_data_collate, decollate_batch, DataLoader
from monai.inferers import sliding_window_inference

# Dynamic imports to handle different deployment scenarios
try:
    # Try package import (when installed as package)
    from segment_lung_cxr.inference.utils import create_common_parser
except ImportError:
    # Try submodule import (when used as git submodule)
    try:
        from submodules.lung_segmentation.segment_lung_cxr.inference.utils import (
            create_common_parser,
        )
    except ImportError as e:
        raise ImportError(
            f"Could not import create_common_parser. Tried local, package, and submodule paths. Error: {e}"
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


class CustomLoadImaged(LoadImaged):
    def __init__(self, keys, **kwargs):
        super().__init__(keys, image_only=True, **kwargs)

    def _load_img(self, img):
        img_array = np.expand_dims(
            np.transpose(sitk.GetArrayFromImage(img), (1, 0)), axis=0
        )

        # Create metadata dict
        meta_dict = {
            "spatial_shape": img_array.shape,  # Store (H, W)
            "original_channel_dim": "no_channel",
        }

        return img_array, meta_dict

    def __call__(self, data):
        d = dict(data)
        for key in self.keys:
            img, meta = self._load_img(d[key])
            d[key] = img
            d[key + "_meta_dict"] = meta  # Attach metadata
        return d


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


def _predict_prob_model_input_size(
    original_img,
    model,
    device,
    model_input_size,
    patch_size,
    interpolator=sitk.sitkLinear,
):
    """
    Predict the lung mask from the resampled image array. This function uses
    trained segmentation models(torch) to segment lungs for a given image with
    size equal to model input size.
    Args:
        original_img (SimpleITK.Image): Original image to segment.
        model (torch.nn.Module): Lung Segmentation model.
        device(torch.device): Device to test the model on.
        model_input_size(int): Model input for which the lung segmentation model has been trained on.
        patch_size: Patch size to extract from the input image for segmentation.
    Returns:
        pred_prob_img_org_sized(sitk.Image): Probability map of the lung segmentation.

    """

    post_trans = Compose([Activations(sigmoid=True)])

    test_transforms = Compose(
        [
            CustomLoadImaged(keys=["img"]),
            Resized(keys=["img"], spatial_size=model_input_size, mode=("bilinear")),
            RepeatChanneld(keys=["img"], repeats=3),
            ScaleIntensityd(keys=["img"]),
            NormalizeIntensityd(
                keys=["img"],
                subtrahend=[0.485, 0.456, 0.406],
                divisor=[0.229, 0.224, 0.225],
                channel_wise=True,
            ),
        ]
    )

    test_files = [{"img": original_img}]
    test_ds = monai.data.Dataset(data=test_files, transform=test_transforms)

    test_loader = DataLoader(
        test_ds,
        batch_size=1,
        shuffle=False,
        num_workers=0,
        collate_fn=list_data_collate,
        pin_memory=torch.cuda.is_available(),
    )
    with torch.no_grad():
        test_data = next(iter(test_loader))
        test_image = test_data["img"].to(device)
        sw_batch_size = 4
        pred_prob_nonsoftmax = sliding_window_inference(
            test_image, patch_size, sw_batch_size, model, overlap=0.1
        )
        pred_prob_softmax = post_trans(decollate_batch(pred_prob_nonsoftmax)[0])

    return pred_prob_softmax


def _resample_prob_to_original_size(pred_prob_softmax, original_img):
    """
    Resample the predicted probability map to the original image size.
    """
    pred_prob_img_model_sized = sitk.GetImageFromArray(
        np.transpose(pred_prob_softmax[1].cpu().numpy(), (1, 0)).astype(np.float32)
    )
    new_spacing = [
        sz * spc / nsz
        for nsz, sz, spc in zip(
            original_img.GetSize(),
            pred_prob_img_model_sized.GetSize(),
            pred_prob_img_model_sized.GetSpacing(),
        )
    ]

    pred_prob_img_org_sized = sitk.Resample(
        pred_prob_img_model_sized,
        original_img.GetSize(),
        sitk.Transform(),
        sitk.sitkLinear,
        original_img.GetOrigin(),
        new_spacing,
        original_img.GetDirection(),
        0,
        sitk.sitkFloat32,
    )

    pred_prob_img_org_sized.CopyInformation(original_img)

    return pred_prob_img_org_sized


def main(argv=None):

    common_parser = create_common_parser()

    parser = argparse.ArgumentParser(
        description="Single Model Lung Segmentation in Chest X Rays.",
        parents=[common_parser],
    )

    parser.add_argument(
        "lung_segmentation_model_path",
        type=pathlib.Path,
        help="Model path for pretrained lung segmentation",
    )

    parser.add_argument(
        "--img_size",
        nargs=2,
        help="Image size to resample the input test images for the model to predict on.",
        type=int,
    )

    parser.add_argument(
        "--patch_size", type=int, nargs=2, help="Patch size to test the model"
    )

    args = parser.parse_args()
    img_size = [int(x) for x in args.img_size]
    patch_size = [int(x) for x in args.patch_size]

    model, device = _load_model(args.lung_segmentation_model_path)

    csv_absolute_path = args.input_csv_path.absolute().parent

    df = pd.read_csv(args.input_csv_path)

    if not os.path.exists(args.output_pred_dir):
        os.makedirs(args.output_pred_dir)

    for file in df["cxr_file"]:

        # File names listed in the csv input file are either absolute
        # paths or relative to the csv location.
        if not pathlib.Path(file).is_file():
            file = str((csv_absolute_path / file).resolve())

        original_img = _read_image(file)
        prob_model_input_size = _predict_prob_model_input_size(
            original_img, model, device, img_size, patch_size
        )
        pred_mask_original_size = (
            _resample_prob_to_original_size(prob_model_input_size, original_img)
            > args.threshold
        )

        if args.post_process:
            pred_mask_original_size = postprocess_segmentation(pred_mask_original_size)
        sitk.WriteImage(
            pred_mask_original_size,
            str(
                pathlib.Path(args.output_pred_dir) / (pathlib.Path(file).stem + ".nrrd")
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
