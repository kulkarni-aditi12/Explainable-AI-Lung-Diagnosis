import pandas as pd
from monai.transforms import (
    Activations,
    AsDiscrete,
    Compose,
    LoadImaged,
    EnsureType,
    Resized,
    NormalizeIntensityd,
    RepeatChanneld,
    RandCropByPosNegLabeld,
    EnsureChannelFirstd,
    ScaleIntensityd,
    RandRotate90d,
)
from monai.inferers import sliding_window_inference
import torch
from monai.visualize import plot_2d_or_3d_image
import monai
from monai.data import list_data_collate, decollate_batch, DataLoader
import time
from datetime import timedelta
import argparse
import pathlib
import json
from segment_lung_cxr.training.resnet18 import ResNetUNet
from torch.utils.tensorboard import SummaryWriter

"""
This script is used to train the lung segmentation model in Chest X Rays
that has 64%(approx.) of each dataset and valids on combined files that 16%(approx.)
of each dataset.
"""


def _configure_data_preprocess(
    train_csv_path, val_csv_path, img_size, batch_size, num_workers
):
    """

    This function prepares data loaders for training and validation data
    useful for model training.

    Args:

        train_csv_path(list): Input CSV path containing training files with
                              column names as 'cxr_file' and 'ref_file' representing
                              CXR and the correspodning binary lung mask respectively.
        val_csv_path(list):Input CSV path containing val files with
                              column names as 'cxr_file' and 'ref_file' representing
                              CXR and the correspodning binary lung mask respectively.
        augment(bool):Whether to augment the data or not.
        img_size: Image size to train the network on. As the higher image sizes
                    are constricted due to memory limits for the model to be able
                    to train on, we reduce the size of all the images to one
                    size
        batch_size(int): Batch size for training
        num_workers(int):No. of sub processes that tells the data loader instance to use
                          for data loading
    Returns:

        train_loader(torch.utils.data.DataLoader):Data Loader containing training files and train transforms
        val_loader(torch.utils.data.DataLoader):Data Loader contaning valid files and valid transforms
    """
    train_files = pd.read_csv(train_csv_path)
    val_files = pd.read_csv(val_csv_path)

    train_files = [
        {
            "img": str(pathlib.Path(train_csv_path).parent / cxr_file),
            "seg": str(pathlib.Path(train_csv_path).parent / ref_file),
        }
        for cxr_file, ref_file in zip(
            train_files["cxr_file"], train_files["ref_seg_file"]
        )
    ]
    val_files = [
        {
            "img": str(pathlib.Path(val_csv_path).parent / cxr_file),
            "seg": str(pathlib.Path(val_csv_path).parent / ref_file),
        }
        for cxr_file, ref_file in zip(val_files["cxr_file"], val_files["ref_seg_file"])
    ]

    train_transforms = Compose(
        [
            LoadImaged(keys=["img", "seg"]),
            EnsureChannelFirstd(keys=["img", "seg"]),
            Resized(
                keys=["img", "seg"], spatial_size=img_size, mode=("bilinear", "nearest")
            ),
            RepeatChanneld(keys=["img", "seg"], repeats=3),
            ScaleIntensityd(keys=["img", "seg"]),
            NormalizeIntensityd(
                keys=["img"],
                subtrahend=[0.485, 0.456, 0.406],
                divisor=[0.229, 0.224, 0.225],
                channel_wise=True,
            ),
            RandCropByPosNegLabeld(
                keys=["img", "seg"],
                label_key="seg",
                spatial_size=[96, 96],
                pos=1,
                neg=1,
                num_samples=4,
            ),
            RandRotate90d(keys=["img", "seg"], prob=0.5, spatial_axes=[0, 1]),
        ]
    )

    val_transforms = Compose(
        [
            LoadImaged(keys=["img", "seg"]),
            EnsureChannelFirstd(keys=["img", "seg"]),
            Resized(
                keys=["img", "seg"], spatial_size=img_size, mode=("bilinear", "nearest")
            ),
            RepeatChanneld(keys=["img", "seg"], repeats=3),
            ScaleIntensityd(keys=["img", "seg"]),
            NormalizeIntensityd(
                keys=["img"],
                subtrahend=[0.485, 0.456, 0.406],
                divisor=[0.229, 0.224, 0.225],
                channel_wise=True,
            ),
        ]
    )

    # create a training data loader
    train_ds = monai.data.Dataset(data=train_files, transform=train_transforms)
    # use batch_size to load images and use RandCropByPosNegLabeld to
    # generate batch_size x 4 images for network training
    train_loader = DataLoader(
        train_ds,
        batch_size=batch_size,
        shuffle=True,
        num_workers=4,
        collate_fn=list_data_collate,
        pin_memory=torch.cuda.is_available(),
    )

    # create a training data loader
    val_ds = monai.data.Dataset(data=val_files, transform=val_transforms)
    val_loader = DataLoader(
        val_ds,
        batch_size=batch_size,
        num_workers=4,
        collate_fn=list_data_collate,
        pin_memory=torch.cuda.is_available(),
    )

    return train_loader, val_loader


def trainModel(train_loader, val_loader, model_info, output_model_filename):
    """
    Train the model with network loaded with hyper parameters. Model saves with
    the {output_model_filename} that user gives based on the best dice metric on
    the validation data.

    Args:
        train_loader(torch.utils.data.DataLoader):Data Loader containing training files and train transforms.
        val_loader(torch.utils.data.DataLoader):Data Loader contaning valid files and valid transforms.
        model_info(dict): Dictionary with key-value pairs of model hyperparameters.
                          E.g: {"img_size":[256,256],
                                 "batch_size":64,
                                  "num_workers":0,
                                  "lr":0.001,
                                  "epochs":100,
                                  "channels":[16, 32, 64, 128, 256],
                                  "strides":[2, 2, 2, 2],
                                  "num_res_units":2
                                 }
        output_model_filename(str): Output filename for the best model to save.

    Returns:

       ---

    """
    device = torch.device("cuda")

    model = ResNetUNet(3).to(device)  # Input takes 3 channels encoder is initialized
    # with 'imagenet' weights.

    post_trans = Compose(
        [EnsureType(), Activations(sigmoid=True), AsDiscrete(logit_thresh=0.5)]
    )

    loss_function = monai.losses.DiceFocalLoss(sigmoid=True)
    optimizer = torch.optim.Adam(model.parameters(), lr=model_info["learning_rate"])
    writer = SummaryWriter(comment=output_model_filename.split("/")[-1].split(".pt")[0])

    val_interval = 1
    epochs = model_info["epochs"]
    best_val_loss = float("inf")

    for epoch in range(model_info["epochs"]):
        t1 = time.time()
        print("-" * 10)
        print(f"epoch {epoch + 1}/" + str(epochs))
        model.train()
        epoch_loss = 0
        step = 0
        for i, batch_data in enumerate(train_loader):
            step += 1
            inputs, labels = batch_data["img"].to(device), batch_data["seg"].to(device)
            optimizer.zero_grad()
            outputs = model(inputs)
            loss = loss_function(outputs, labels)
            loss.backward()
            optimizer.step()
            epoch_loss += loss.item()
        epoch_loss /= step
        if (epoch + 1) % val_interval == 0:
            model.eval()
            with torch.no_grad():
                val_images = None
                val_labels = None
                val_outputs = None
                val_epoch_loss = 0
                step = 0
                for val_data in val_loader:
                    step += 1
                    val_images, val_labels = val_data["img"].to(device), val_data[
                        "seg"
                    ].to(device)
                    roi_size = (96, 96)
                    sw_batch_size = 4
                    val_outputs = sliding_window_inference(
                        val_images, roi_size, sw_batch_size, model
                    )
                    val_loss = loss_function(val_outputs, val_labels)
                    val_epoch_loss += val_loss.item()
                    val_outputs = [post_trans(i) for i in decollate_batch(val_outputs)]

                    # writer.add_scalar("val_loss", val_loss.item(), epoch_len * epoch + step)
                val_epoch_loss /= step
                writer.add_scalars(
                    "Loss",
                    {"train_loss": epoch_loss, "val_loss": val_epoch_loss},
                    epoch + 1,
                )

                if val_epoch_loss < best_val_loss:
                    best_val_loss = val_epoch_loss
                    best_val_loss_epoch = epoch + 1
                    torch.jit.save(
                        torch.jit.script(model),
                        output_model_filename.split(".pt")[0] + "_loss.pt",
                    )
                    print("saved new best val loss model")

                print(
                    "current epoch: {} current val loss: {:.4f} best val loss: {:.4f} at epoch {}".format(
                        epoch + 1, val_epoch_loss, best_val_loss, best_val_loss_epoch
                    )
                )

                plot_2d_or_3d_image(val_images, epoch + 1, writer, index=0, tag="image")
                plot_2d_or_3d_image(val_labels, epoch + 1, writer, index=0, tag="label")
                plot_2d_or_3d_image(
                    val_outputs, epoch + 1, writer, index=0, tag="output"
                )

        t2 = time.time()
        print("time elapsed for the epoch:" + str(str(timedelta(seconds=t2 - t1))))

    torch.jit.save(
        torch.jit.script(model), output_model_filename.split(".pt")[0] + "_lastepoch.pt"
    )
    print(
        f"train completed, best_val_loss: {best_val_loss:.4f} at epoch: {best_val_loss_epoch}"
    )
    writer.close()


def main(argv=None):
    parser = argparse.ArgumentParser(description="Lung Segmentation Model in CTs.")
    parser.add_argument(
        "model_info_json_path",
        type=pathlib.Path,
        help="Path to JSON file containing each segmentation model's keys and their respective \
                hyperparameters as values",
    )
    parser.add_argument(
        "train_input_csv_path",
        type=pathlib.Path,
        help="Input CSV path containing column names as 'cxr_file' ,'ref_file'which represent \
                                training files of Chest X Rays and their respective \
                                 reference labels respectively",
    )

    parser.add_argument(
        "val_input_csv_path",
        type=pathlib.Path,
        help="Input CSV path containing column names as 'cxr_file' ,'ref_file' which represent \
                                validation files of Chest X Rays and their respective \
                                 reference labels respectively",
    )
    parser.add_argument(
        "output_model_filename",
        type=str,
        help="Filename for best model to save. The best model saves on\
              based on its best dice score on valid data",
    )

    args = parser.parse_args()

    with open(str(args.model_info_json_path)) as f:
        model_info = json.load(f)

    # Get training and validation data loaders for training and save the best
    # model based on validation data
    train_loader, val_loader = _configure_data_preprocess(
        train_csv_path=args.train_input_csv_path,
        val_csv_path=args.val_input_csv_path,
        img_size=model_info["img_size"],
        batch_size=model_info["batch_size"],
        num_workers=model_info["num_workers"],
    )

    # Train the model using the dataloaders and the model info
    trainModel(
        train_loader=train_loader,
        val_loader=val_loader,
        model_info=model_info,
        output_model_filename=args.output_model_filename,
    )


if __name__ == "__main__":
    main()
