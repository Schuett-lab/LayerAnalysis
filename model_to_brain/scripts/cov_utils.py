import h5py
from tqdm import tqdm
import numpy as np
from typing import List, Union
import tqdm, warnings, torch
import torchlens as tl
import numpy as np
import torchvision

import torch.nn as nn
from torch.utils.data import Dataset
import torchvision.models as models
from PIL import Image


class ImageDataset(Dataset):
    def __init__(self, img_paths, transform):
        self.img_paths = img_paths
        self.transform = transform

    def __len__(self):
        return len(self.img_paths)

    def __getitem__(self, idx):
        img = Image.open(self.img_paths[idx]).convert("RGB")
        return self.transform(img)


def cov_computer(activations):

    if torch.is_tensor(activations):
        module = torch
    elif isinstance(activations, np.ndarray):
        module = np
    else:
        raise NotImplementedError(
            "Activations must be either a torch tensor or a numpy array."
        )

    covs = module.matmul(activations, activations.T)

    return covs


def get_act_covs(
    model: torch.nn.Module,
    out_filename: str,
    out_path: str,
    layer_list_keys: List[str],
    layer_list_vals: List[int],
    inputs: torch.Tensor,
    batch_size: int = 10,
    compute_covs: bool = True,
    random_seed: int = 42,
):

    # Create the .hdf5 files for all layers
    layer_out_list = [
        f"{out_path}/feats-{out_filename}-{layer_name}.hdf5"
        for layer_name in layer_list_keys
    ]

    for layer_out_file in layer_out_list:
        with h5py.File(layer_out_file, "w") as f:
            f.create_dataset(
                "activations", shape=(0, 0), maxshape=(inputs.shape[0], None), dtype="f"
            )
        print(
            f"\nCreated empty hdf5 file {layer_out_file} (max shape: inputs.shape[0])"
        )

    # Get activations batching images for all target layers
    for batch in tqdm.tqdm(
        torch.split(inputs, batch_size),
        desc="Batches",
        position=1,
    ):

        with torch.inference_mode():

            model_history = tl.log_forward_pass(
                model,
                batch,
                layers_to_save="all",
                random_seed=random_seed,
                detach_saved_tensors=True,
                vis_opt="none",
            )

        all_layers = list(model_history.layer_dict_main_keys.keys())

        for k, idx in enumerate(layer_list_vals):
            if all_layers[idx] == layer_list_keys[k]:
                activations = model_history[idx].tensor_contents
                activations = (
                    torch.reshape(activations, [activations.shape[0], -1])
                    .detach()
                    .cpu()
                )

                with h5py.File(layer_out_list[k], "a") as f:
                    dset = f["activations"]
                    prev_len = len(dset)
                    dset.resize((prev_len + activations.shape[0], activations.shape[1]))
                    dset[-activations.shape[0] :] = activations

            else:
                warnings.warn(
                    f"At index {idx} the wanted layer name {layer_list_keys[k]} and layer name {all_layers[idx]} do not match!"
                )

    # Once activations are computed, load layers one by one to get cov matrices
    for activations_filename in layer_out_list:
        layer_name = activations_filename.split("-")[-1].strip(".hdf5")
        with h5py.File(activations_filename) as f:
            acts = f["activations"][...]

        if compute_covs:
            cov_out_filename = f"{out_path}/covs-{out_filename}-{layer_name}.npy"
            cov = cov_computer(acts)
            np.save(cov_out_filename, cov)
            print(f"\nSaved covariance for {cov_out_filename}")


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
    if model_name == "convnext_tiny_modified":
        model = get_modified_convnext_tiny().to(torch.device(device))
    else:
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


## Modified ConvNext Tiny code
# ----------------------------------------------------------------------------
# New module: channels-first LayerNorm, to insert before the depthwise conv
# ----------------------------------------------------------------------------
class LayerNorm2d(nn.Module):
    """LayerNorm over the channel dim of an NCHW tensor."""

    def __init__(self, num_channels, eps=1e-6):
        super().__init__()
        self.ln = nn.LayerNorm(num_channels, eps=eps)

    def forward(self, x):
        x = x.permute(0, 2, 3, 1)  # NCHW -> NHWC
        x = self.ln(x)
        return x.permute(0, 3, 1, 2)  # NHWC -> NCHW


# ----------------------------------------------------------------------------
# Generic setattr-based surgery helpers
# ----------------------------------------------------------------------------
def get_parent_and_leaf(model, dotted_name):
    """'features.1.0.block.0' -> (parent_module, '0')"""
    parts = dotted_name.split(".")
    parent = model
    for p in parts[:-1]:
        parent = parent[int(p)] if p.isdigit() else getattr(parent, p)
    return parent, parts[-1]


def _set_child(parent, leaf, new_module):
    if leaf.isdigit():
        parent[int(leaf)] = new_module
    else:
        setattr(parent, leaf, new_module)


def insert_before(model, target_name, new_module):
    """Make new_module run right before the module at target_name."""
    parent, leaf = get_parent_and_leaf(model, target_name)
    original = parent[int(leaf)] if leaf.isdigit() else getattr(parent, leaf)
    _set_child(parent, leaf, nn.Sequential(new_module, original))


def delete_module(model, target_name):
    """Replace the module at target_name with a no-op (nn.Identity)."""
    parent, leaf = get_parent_and_leaf(model, target_name)
    _set_child(parent, leaf, nn.Identity())


# ----------------------------------------------------------------------------
# ConvNeXt-specific predicates
#
# Each CNBlock.block is:
#   (0) Conv2d(dim, dim, groups=dim)   <- insert LayerNorm2d before this
#   (1) Permute NCHW -> NHWC
#   (2) LayerNorm(dim)                 <- delete this (replaced by Identity;
#                                          the Permute at (1) already handles
#                                          the layout change, so no second
#                                          permute is needed)
#   (3) Linear(dim, 4*dim)
#   (4) GELU
#   (5) Linear(4*dim, dim)
#   (6) Permute NHWC -> NCHW
# ----------------------------------------------------------------------------
def is_target_conv(name, module):
    return name.endswith(".block.0") and isinstance(module, nn.Conv2d)


def is_target_ln(name, module):
    return name.endswith(".block.2") and isinstance(module, nn.LayerNorm)


def modify_convnext(model):
    # snapshot both target sets BEFORE mutating anything, since named_modules()
    # is a generator over the live model and mutating mid-iteration is unsafe
    conv_targets = [(n, m) for n, m in model.named_modules() if is_target_conv(n, m)]
    ln_targets = [(n, m) for n, m in model.named_modules() if is_target_ln(n, m)]

    for name, conv in conv_targets:
        insert_before(model, name, LayerNorm2d(conv.in_channels))

    for name, _ in ln_targets:
        delete_module(model, name)

    return model


# ----------------------------------------------------------------------------
# Usage
# ----------------------------------------------------------------------------
def get_modified_convnext_tiny():
    # architecture only, no pretrained weights
    model = models.convnext_tiny(weights=None)
    model = modify_convnext(model)
    return model
