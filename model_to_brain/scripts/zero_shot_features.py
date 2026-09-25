"""
Extract features from the last layers of all model variations and store them as hdf5.
"""

import argparse
import glob
import json
import os
import torch
import torchvision

from dotenv import load_dotenv
from tqdm import tqdm
from torch.utils.data import DataLoader
from typing import List

from cov_utils import get_act_covs, get_model, ImageDataset


if __name__ == "__main__":
    # Argument Parser
    parser = argparse.ArgumentParser(
        description="Script to extract model features and cov matrices"
    )
    parser.add_argument(
        "--model",
        "-m",
        required=True,
        type=str,
    )
    args = parser.parse_args()

    # Parameters
    model = args.model
    batch_size = 50 if model == "swin_v2_s" else 50

    models_dict = {
        "resnet50": {
            "repo": "torchvision",
            "weights": "models.ResNet50_Weights.IMAGENET1K_V1",
            "first_layer": "conv2d_51_163",
            "last_layer": "relu_49_172",
        },
        "vit_b_16": {
            "repo": "torchvision",
            "weights": "models.ViT_B_16_Weights.IMAGENET1K_V1",
            "first_layer": "layernorm_23_118",
            "last_layer": "add_13_121:2",
        },
        "swin_t": {
            "repo": "torchvision",
            "weights": "models.Swin_T_Weights.IMAGENET1K_V1",
            "first_layer": "layernorm_27_614",
            "last_layer": "add_29_647:2",
        },
        "swin_v2_s": {
            "repo": "torchvision",
            "weights": "models.Swin_V2_S_Weights.IMAGENET1K_V1",
            "first_layer": "contiguous_48_1754",
            "last_layer": "add_59_1757:2",
        },
        "convnext_tiny": {
            "repo": "torchvision",
            "weights": "models.ConvNeXt_Tiny_Weights.IMAGENET1K_V1",
            "first_layer": "conv2d_22_187",
            "last_layer": "iadd_18_196",
        },
        "efficientnet_v2_s": {
            "repo": "torchvision",
            "weights": "models.EfficientNet_V2_S_Weights.IMAGENET1K_V1",
            "first_layer": "conv2d_165_524",
            "last_layer": "silu_102_542",
        },
        "convnext_tiny_modified": {
            "repo": "torchvision",
            "weights": "models.ConvNeXt_Tiny_Weights.IMAGENET1K_V1",
            "first_layer": "layernorm_22_239",
            "last_layer": "iadd_18_250",
        },
    }

    load_dotenv("env_variables.sh")
    DATA_PATH = os.environ["DATA_PATH"]
    project_path = os.path.join(DATA_PATH, "bayes-compare/nsd_data")
    stim_path = os.path.join(project_path, "image_sets")
    models_path = os.path.join(project_path, "models/")
    save_path = os.path.join(models_path, "cub2002011")
    checkpoints_path = os.path.join(models_path, "checkpoints")
    layers_path = os.path.join(models_path, "layers")
    if not os.path.exists(save_path):
        os.mkdir(save_path)

    img_folder = "datasets/wenewone/cub2002011/versions/7/CUB_200_2011/images"
    dataset_path = os.path.join(stim_path, img_folder)

    # Load dataset
    full_dataset = torchvision.datasets.ImageFolder(dataset_path)
    img_paths, labels = zip(*full_dataset.imgs)

    # Load models
    model_params = models_dict[model]
    model_names: List[str] = []
    torch_models: List[torch.nn.Module] = []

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

    # # Always load the pretrained model
    # pretrained_model, image_transforms = get_model(
    #     model_name=model,
    #     model_params=model_params,
    #     checkpoint_file=None,
    # )
    # model_names.append(f"{model}-pretrained")
    # torch_models.append(pretrained_model)
    # print(f"Loaded {len(model_names)} torch_models for model {model}")
    #
    # Prepare images
    dataset = ImageDataset(img_paths, image_transforms)
    loader = DataLoader(dataset, batch_size=64, num_workers=10, shuffle=False)

    batches = []
    for batch in tqdm(loader, desc="Loading images"):
        batches.append(batch)
    x_input = torch.cat(batches, dim=0)

    # Get target layers
    layers_file = f"{layers_path}/{model}_all_layers_ungrouped.json"
    with open(layers_file, "r", encoding="utf-8") as f:
        layer_dict = json.load(f)

    layer_names, layer_vals = zip(*layer_dict.items())
    first_idx = layer_names.index(model_params["first_layer"])
    last_idx = layer_names.index(model_params["last_layer"]) + 1

    target_layers = layer_names[first_idx:last_idx]
    target_layers_vals = layer_vals[first_idx:last_idx]

    # Iterate over models
    for model_name, torch_model in zip(model_names, torch_models):
        model_path = os.path.join(save_path, model_name)
        if not os.path.exists(model_path):
            os.mkdir(model_path)

        # Skip if the files already exist
        if len(os.listdir(model_path)) != 0:
            print(
                f"\nIt looks like {model_name} features and covs are already computed. Skipping..."
            )
            continue

        # Extract covs or features
        print(f"\nExtracting representations for model {model_name} from activations")
        get_act_covs(
            model=torch_model,
            out_filename=f"{model_name}-CUB_200_2011",
            out_path=model_path,
            layer_list_keys=target_layers,
            layer_list_vals=target_layers_vals,
            inputs=x_input,
            batch_size=batch_size,
            compute_covs=False,
        )
