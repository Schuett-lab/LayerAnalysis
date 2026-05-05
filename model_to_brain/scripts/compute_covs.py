import argparse
import glob
import h5py
import json
import os
import torch
import torchvision

import numpy as np

from dotenv import load_dotenv
from PIL import Image
from tqdm import tqdm
from typing import List

from BayesCompare import cov_extractor, get_layer_names
from utils import make_sub_imgpaths, get_target_layers
from cov_utils import get_act_covs


def load_trained_model(model_name, model_dir, device="cpu"):
    """
    Loads the pretrained models from their directories.

    Parameters
    ----------
    model_name (str): Model name as used for creating an instance of that model in PyTorch Vision Models.
    model_dir (str): Directory of the checkpoint model whose weights will be used.
    device (str): 'cuda' or 'cpu' indicating which device model will be. By default it is 'cpu'

    Returns
    -------
    model (nn.Module): Loaded pretrained model in eval mode.
    """

    snapshot = torch.load(model_dir, map_location=torch.device(device))
    model = torchvision.models.get_model(model_name, weights=None).to(
        torch.device(device)
    )
    if model_name == "resnet50" and ("333" in model_dir or "128" in model_dir):
        model.load_state_dict(snapshot["model_state"])
    else:
        model.load_state_dict(snapshot["model"])

    # should it be in eval mode? It should be discussed!
    return model.eval()


def get_model(model_name, model_params, checkpoint_file=None):
    """Helper function to get model and transforms depending on the repo"""
    if torch.cuda.is_available():
        device = "cuda"
    else:
        device = "cpu"

    if model_params["repo"] == "torchvision":
        default_weights = eval(f"torchvision.{model_params["weights"]}")
        image_transforms = default_weights.transforms()

        if checkpoint_file:
            model = load_trained_model(
                model_name=model_name, model_dir=checkpoint_file, device=device
            )
            print(f"Loaded model with checkpoint file: {checkpoint_file}")
        else:
            model = (
                torchvision.models.get_model(model_name, weights=default_weights)
                .to(torch.device(device))
                .eval()
            )
            print("Loaded pre-trained model")
    else:
        raise NotImplementedError(f"Invalid model repo {model_params["repo"]}")

    return model, image_transforms


def save_layer_numpy(cov, save_dir, model_filename):
    save_path = os.path.join(save_dir, f"covs-{model_filename}.npy")
    np.save(save_path, cov)


def save_layer_hdf5(feats, save_dir, model_filename):
    with h5py.File(f"{save_dir}/feats-{model_filename}.hdf5", "w") as save_file:
        dataset = save_file.create_dataset("activations", data=feats)


def compute_covs(
    sub_imgs,
    model_name,
    model_params,
    imgset_name,
    save_dir,
    cov_postfunc,
    layer_list=None,
    checkpoint_file=None,
):
    """
    Extract and save covariance matrices for the selected model and images
    """
    model, image_transforms = get_model(
        model_name, model_params, checkpoints=checkpoint_file
    )

    # Get layers
    if layer_list:
        pass
    else:
        model_layers = get_layer_names(model)
        target_layers = get_target_layers(model_name, model_layers)

    sub_imgs = [Image.open(img).convert("RGB") for img in tqdm(sub_imgpaths)]
    img_list = [image_transforms(img) for img in sub_imgs]
    x_input = torch.stack(img_list)

    print(f"\nExtracting cov for model {model_name}")
    feat_dict = cov_extractor(model, target_layers, x_input, cov_postfunc=cov_postfunc)

    # Save the covs
    for layer_name, feats in feat_dict.items():
        model_filename = f"{clean_model_string}-{imgset_name}-{layer_name}"
        if cov_postfunc:
            save_layer_numpy(feats, save_dir, model_filename)
        else:
            save_layer_hdf5(feats, save_dir, model_filename)

        print(f"\nSaved features matrix for {model_filename}")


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
        "-mo",
        required=True,
        type=str,
    )
    parser.add_argument(
        "--include-checkpoints", "-ch", required=True, type=bool, default=False
    )
    parser.add_argument(
        "--layers",
        "-l",
        required=True,
        type=str,
        choices=["short", "long"],
        default="short",
    )
    parser.add_argument(
        "--features",
        "-f",
        required=True,
        type=str,
        choices=["covs", "feats"],
        default="covs",
    )
    args = parser.parse_args()

    # Parameters
    voxel_set = args.voxel_set
    image_set = args.img_set
    model = args.model
    include_checkpoints = args.include_checkpoints
    layer_selection = args.layers
    method = args.features
    cov_postfunc = True if method == "covs" else False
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

    models_dict = {
        "resnet50": {
            "repo": "torchvision",
            "weights": "models.ResNet50_Weights.IMAGENET1K_V1",
        },
        "vit_b_16": {
            "repo": "torchvision",
            "weights": "models.ViT_B_16_Weights.IMAGENET1K_V1",
        },
        "swin_t": {
            "repo": "torchvision",
            "weights": "models.Swin_T_Weights.IMAGENET1K_V1",
        },
        "swin_v2_s": {
            "repo": "torchvision",
            "weights": "models.Swin_V2_S_Weights.IMAGENET1K_V1",
        },
        "convnext_tiny": {
            "repo": "torchvision",
            "weights": "models.ConvNeXt_Tiny_Weights.IMAGENET1K_V1",
        },
        "efficientnet_v2_s": {
            "repo": "torchvision",
            "weights": "models.EfficientNet_V2_S_Weights.IMAGENET1K_V1",
        },
    }

    # This ones work with Torchlens
    torchlens_models = ["resnet50", "vit_b_16"]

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
            print(f"Saved img order for sub {sub}")

        # Get model list (with or without checkpoints)
        model_params = models_dict[model]

        model_names: List[str] = []
        torch_models: List[torch.nn.Module] = []
        if include_checkpoints:
            model_checkpoints = glob.glob(f"{checkpoints_path}/{model}/*.pth")
            for checkpoint_file in model_checkpoints:
                checkpoint_model, _ = get_model(
                    model_name=model,
                    model_params=model_params,
                    checkpoint_file=checkpoint_file,
                )
                checkpoint_name = os.path.basename(checkpoint_file.strip(".pth"))
                model_names.append(f"{model}-{checkpoint_name}")
                torch_models.append(checkpoint_model)

        # Always load the pretrained model
        pretrained_model, image_transforms = get_model(
            model_name=model,
            model_params=model_params,
            checkpoint_file=None,
        )
        model_names.append(f"{model}-pretrained")
        torch_models.append(pretrained_model)
        print(f"Loaded {len(model_names)} torch_models for model {model}")

        # Prepare images
        sub_imgs = [Image.open(img).convert("RGB") for img in tqdm(sub_imgpaths)]
        img_list = [image_transforms(img) for img in sub_imgs]
        x_input = torch.stack(img_list)

        # Layer list
        if layer_selection == "short":
            model_layers = get_layer_names(torch_models[-1])  # Pre-trained model
            target_layers = get_target_layers(model, model_layers)
        if layer_selection == "long":
            layers_file = f"{layers_path}/{model}_all_layers_ungrouped.json"
            with open(layers_file, "r", encoding="utf-8") as f:
                layer_list = json.load(f)

            target_layers = list(layer_list.keys())
            target_layers_vals = list(layer_list.values())

        # Iterate over models
        for model_name, torch_model in zip(model_names, torch_models):
            model_path = os.path.join(sub_covs_path, model_name)
            if not os.path.exists(model_path):
                os.mkdir(model_path)

            # Skip if the files already exist
            feat_files = os.listdir(model_path)
            if method in "\t".join(feat_files):
                print(
                    f"\nIt looks like {model_name} {method} are already computed for {sub}. Skipping..."
                )
                continue

            # Extract covs or features
            if model in torchlens_models:
                print(f"\nExtracting representations for model {model_name}")
                feat_dict = cov_extractor(
                    torch_model, target_layers, x_input, cov_postfunc=cov_postfunc
                )
            else:
                print(
                    f"\nExtracting representations for model {model_name} from activations"
                )
                cov_or_act = "cov" if cov_postfunc else "act"
                feat_dict = get_act_covs(
                    model=torch_model,
                    layer_list_keys=target_layers,
                    layer_list_vals=target_layers_vals,
                    inputs=x_input,
                    batch_size=batch_size,
                    cov_or_act=cov_or_act,
                )

            # Save the covs
            for layer_name, feats in feat_dict.items():
                model_filename = f"{model_name}-{image_set}-{layer_name}"
                if cov_postfunc:
                    save_layer_numpy(feats, model_path, model_filename)
                else:
                    save_layer_hdf5(feats, model_path, model_filename)

                print(f"\nSaved features matrix for {model_filename}")
