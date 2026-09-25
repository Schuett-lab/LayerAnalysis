"""
Script to generate covariance matrices for all images of NSD seen by each subject

Author: Juan Jesús Torre Tresols
email: juanjesus.torretresols@uni.lu
"""

import argparse
import glob
import h5py
import json
import os
import torch

import numpy as np

from dotenv import load_dotenv
from tqdm import tqdm
from torch.utils.data import DataLoader
from typing import Any, List, Dict
from PIL import Image

from utils import make_sub_imgpaths
from cov_utils import get_act_covs, get_model, ImageDataset


def save_layer_numpy(cov, save_dir, model_filename):
    save_path = os.path.join(save_dir, f"covs-{model_filename}.npy")
    np.save(save_path, cov)


def save_layer_hdf5(feats, save_dir, model_filename):
    with h5py.File(f"{save_dir}/feats-{model_filename}.hdf5", "w") as save_file:
        dataset = save_file.create_dataset("activations", data=feats)


def save_image_order(
    sub,
    imgpaths=None,
    save=True,
    save_path="",
):
    sub_cocoids = [os.path.basename(imgpath).split(".")[0] for imgpath in imgpaths]
    if save:
        np.save(os.path.join(save_path, f"{sub}_image_order.npy"), sub_cocoids)

    return sub_cocoids


if __name__ == "__main__":
    # Argument Parser
    parser = argparse.ArgumentParser(
        description="Script to extract model features and cov matrices"
    )
    parser.add_argument(
        "--voxel-set", "-v", required=True, type=str, default="allnsd_threshold"
    )
    parser.add_argument(
        "--img-set",
        "-i",
        required=True,
        type=str,
        choices=["allnsd", "shared1000"],
        default="allnsd",
    )
    parser.add_argument(
        "--model",
        "-m",
        required=True,
        type=str,
    )
    parser.add_argument("--include-checkpoints", "-ch", action="store_true")
    parser.add_argument(
        "--layers",
        "-l",
        required=True,
        type=str,
        choices=["short", "long"],
        default="short",
    )
    parser.add_argument("--covs", "-c", action="store_true")
    args = parser.parse_args()

    # Parameters
    voxel_set = args.voxel_set
    image_set = args.img_set
    model = args.model
    include_checkpoints = args.include_checkpoints
    layer_selection = args.layers
    compute_covs = args.covs
    batch_size = 50 if model == "swin_v2_s" else 100

    all_subjects = [
        "subj01",
        "subj02",
        "subj03",
        "subj04",
        "subj05",
        "subj06",
        "subj07",
        "subj08",
    ]

    if image_set == "shared1000":
        subjects = ["common"]
        extension = "jpg"
    else:
        subjects = all_subjects
        extension = "png"

    models_dict: Dict[str, Any] = {
        "resnet50": {
            "repo": "torchvision",
            "weights": "models.ResNet50_Weights.IMAGENET1K_V1",
            "target_groups": ["relu3"],
        },
        "vit_b_16": {
            "repo": "torchvision",
            "weights": "models.ViT_B_16_Weights.IMAGENET1K_V1",
            "target_groups": ["layernorm1", "layernorm2"],
        },
        "swin_t": {
            "repo": "torchvision",
            "weights": "models.Swin_T_Weights.IMAGENET1K_V1",
            "target_groups": ["layernorm1", "layernorm2"],
        },
        "swin_v2_s": {
            "repo": "torchvision",
            "weights": "models.Swin_V2_S_Weights.IMAGENET1K_V1",
            "target_groups": ["add1", "add2"],
        },
        "convnext_tiny": {
            "repo": "torchvision",
            "weights": "models.ConvNeXt_Tiny_Weights.IMAGENET1K_V1",
        },
        "efficientnet_v2_s": {
            "repo": "torchvision",
            "weights": "models.EfficientNet_V2_S_Weights.IMAGENET1K_V1",
            "target_groups": ["batchnorm2_noskip", "batchnorm3_noskip", "add1"],
        },
        "convnext_tiny_modified": {
            "repo": "torchvision",
            "weights": "models.ConvNeXt_Tiny_Weights.IMAGENET1K_V1",
            "target_groups": ["layernorm1"],
        },
    }

    # Paths
    load_dotenv("env_variables.sh")
    DATA_PATH = os.environ["DATA_PATH"]
    project_path = os.path.join(DATA_PATH, "bayes-compare/nsd_data")
    stim_path = os.path.join(project_path, f"image_sets/{image_set}")
    data_path = os.path.join(project_path, f"voxel_sets/{voxel_set}")
    covs_path = os.path.join(project_path, "models")
    checkpoints_path = os.path.join(covs_path, "checkpoints")
    layers_path = os.path.join(covs_path, "layers")
    if not os.path.exists(covs_path):
        os.mkdir(covs_path)

    # Iterate over subs
    for sub in subjects:
        # Create sub folder if it doesn't exist
        sub_covs_path = os.path.join(covs_path, sub)
        if not os.path.exists(sub_covs_path):
            os.mkdir(sub_covs_path)

        # Get all images for sub
        sub_imgpaths = make_sub_imgpaths(sub, stim_path, data_path, extension=extension)
        print(f"Loaded {len(sub_imgpaths)} images for sub {sub}")

        # Save the order in which images are passed to the models
        if sub == "common":
            # Get img orders for all subs
            for sub_n in all_subjects:
                save_image_order(
                    sub=sub_n,
                    imgpaths=sub_imgpaths,
                    save=True,
                    save_path=sub_covs_path,
                )
                print(
                    f"Saved img order for sub {sub_n} during common feature extraction"
                )
        else:
            save_image_order(
                sub, imgpaths=sub_imgpaths, save=True, save_path=sub_covs_path
            )
            print(f"Saved img order for sub {sub} in {sub_covs_path}")

        # Get model list (with or without checkpoints)
        model_params: Dict[Any, Any] = models_dict[model]

        model_names: List[str] = []
        torch_models: List[torch.nn.Module] = []
        if include_checkpoints:
            model_checkpoints = glob.glob(f"{checkpoints_path}/{model}/*.pth")
            for checkpoint_file in model_checkpoints:
                checkpoint_model, checkpoint_transforms = get_model(
                    model_name=model,
                    model_params=model_params,
                    checkpoint_file=checkpoint_file,
                )
                checkpoint_name = os.path.basename(checkpoint_file.strip(".pth"))
                model_names.append(f"{model}-{checkpoint_name}")
                torch_models.append(checkpoint_model)

        # Always load the pretrained model (except for modified ones)
        if "modified" in model:
            print(f"No pretrained version for {model}")
            image_transforms = checkpoint_transforms
        else:
            pretrained_model, image_transforms = get_model(
                model_name=model,
                model_params=model_params,
                checkpoint_file=None,
            )
            model_names.append(f"{model}-pretrained")
            torch_models.append(pretrained_model)
        print(f"Loaded {len(model_names)} torch_models for model {model}")

        # Prepare images
        dataset = ImageDataset(sub_imgpaths, image_transforms)
        loader = DataLoader(dataset, batch_size=64, num_workers=10, shuffle=False)

        batches = []
        for batch in tqdm(loader, desc="Loading images"):
            batches.append(batch)
        x_input = torch.cat(batches, dim=0)
        # sub_imgs = [Image.open(img).convert("RGB") for img in tqdm(sub_imgpaths)]
        # img_list = [image_transforms(img) for img in sub_imgs]
        # x_input = torch.stack(img_list)

        # Use either all layers or a selection of layers
        layers_file = f"{layers_path}/{model}_all_layers_ungrouped.json"
        with open(layers_file, "r", encoding="utf-8") as f:
            layer_dict = json.load(f)

        if layer_selection == "long":  # Use all layers
            target_layers, target_layers_vals = zip(*layer_dict.items())
        elif layer_selection == "short":
            # Get layer groups and target groups for this model
            model_groups = model_params["target_groups"]
            layer_groups_file = (
                f"{layers_path}/{model}_all_layers_grouped_nogroup_split.json"
            )
            with open(layer_groups_file, "r", encoding="utf-8") as f:
                groups_dict = json.load(f)

            # Get all the layers that are part of the target groups
            target_layers = [
                layer for layer, group in groups_dict.items() if group in model_groups
            ]
            target_layers_vals = list(map(layer_dict.get, target_layers))

        # Iterate over models
        for model_name, torch_model in zip(model_names, torch_models):
            if "modified" in model_name:
                model_path = os.path.join(f"{covs_path}/modified_common", model_name)
            else:
                model_path = os.path.join(sub_covs_path, model_name)
            if not os.path.exists(model_path):
                os.makedirs(model_path, exist_ok=True)
                print(f"Created {model_path}")

            # Skip if the files already exist
            if len(os.listdir(model_path)) != 0:
                print(
                    f"\nIt looks like {model_name} features and covs are already computed for {sub}. Skipping..."
                )
                print(f"  {model_path}")
                continue

            # Extract covs or features
            print(
                f"\nExtracting representations for model {model_name} from activations"
            )
            get_act_covs(
                model=torch_model,
                out_filename=f"{model_name}-{image_set}",
                out_path=model_path,
                layer_list_keys=target_layers,
                layer_list_vals=target_layers_vals,
                inputs=x_input,
                batch_size=batch_size,
                compute_covs=compute_covs,
            )
