import numpy as np
import os
from pathlib import Path
import matplotlib.pyplot as plt
from BayesCompare.distances import DISTANCES
import h5py
import json
import re
from .plot_style import (
    apply_style,
    get_fig,
    PALETTE,
)

home_path = Path.home()

figure_saving_dir = os.path.join(
    home_path,
    "figures/appendix_figures/",
)
distance_files_dir = os.path.join(home_path, "results/dists")

LAYER_GROUPS = {
    "resnet50": [
        "relu1",
        "relu2",
        "relu3",
        "conv1",
        "conv2",
        "conv3",
        "batchnorm1",
        "batchnorm2",
        "batchnorm3",
        "add1",
        "nogroup",
    ],
    "vit_b_16": [
        "layernorm1",
        "layernorm2",
        "linear1",
        "linear2",
        "add1",
        "add2",
        "gelu1",
        "attention1",
        "nogroup",
    ],
    "swin_t": [
        "layernorm1",
        "layernorm2",
        "add1",
        "add2",
        "linear1",
        "linear2",
        "patchmerge1",
        "patchmerge2",
        "attention1",
        "gelu1",
        "nogroup",
    ],
    "swin_v2_s": [
        "layernorm1",
        "layernorm2",
        "add1",
        "add2",
        "linear1",
        "linear2",
        "patchmerge1",
        "patchmerge2",
        "attention1",
        "gelu1",
        "nogroup",
    ],
    "convnext_tiny": [
        "linear1",
        "linear2",
        "layernorm1",
        "conv1",
        "add1",
        "gelu1",
        "downsample1",
        "downsample2",
        "nogroup",
    ],
    "efficientnet_v2_s": [
        "silu1",
        "silu2",
        "conv1",
        "conv2",
        "conv3",
        "batchnorm1",
        "batchnorm2",
        "batchnorm3",
        "squeezeexcitation1",
        "add1",
        "nogroup",
    ],
}


def rename_some_layers(layer_names, model_name):
    for i, layer_name in enumerate(layer_names):

        if model_name == "convnext_tiny":
            if "linear" in layer_name and i < len(layer_names) - 1:
                layer_names[i] = "conv"
            elif "conv" in layer_name:
                layer_names[i] = "dConv"
            elif "adaptive" in layer_name:
                layer_names[i] = "avgpool"
            elif "iadd" in layer_name:
                layer_names[i] = "add"

        else:
            if "conv" in layer_name:
                layer_names[i] = "conv"
            elif "attention" in layer_name:
                layer_names[i] = "attention"
            elif "contiguous" in layer_name:
                layer_names[i] = "attention"
            elif "mul" in layer_name:
                layer_names[i] = "SE"
            elif "adaptive" in layer_name:
                layer_names[i] = "avgpool"
            elif "iadd" in layer_name:
                layer_names[i] = "add"

        if model_name == "swin_t":
            layer_names[19] = "patchmerge1"
            layer_names[20] = "patchmerge2"
            layer_names[37] = "patchmerge1"
            layer_names[38] = "patchmerge2"
            layer_names[87] = "patchmerge1"
            layer_names[88] = "patchmerge2"

        elif model_name == "swin_v2_s":
            layer_names[19] = "patchmerge1"
            layer_names[20] = "patchmerge2"
            layer_names[37] = "patchmerge1"
            layer_names[38] = "patchmerge2"
            layer_names[183] = "patchmerge1"
            layer_names[184] = "patchmerge2"

        elif model_name == "convnext_tiny":
            layer_names[21] = "downsample1"
            layer_names[22] = "downsample2"
            layer_names[41] = "downsample1"
            layer_names[42] = "downsample2"
            layer_names[97] = "downsample1"
            layer_names[98] = "downsample2"

    return layer_names


def extract_prefix(strings):
    return [
        "_".join(s.split("_")[:-2]) if s.count("_") >= 2 else s.split("_")[0]
        for s in strings
    ]


def simplify_string(s: str) -> str:
    """
    - convert to lowercase
    - remove underscores, dashes, and spaces
    """
    return re.sub(r"[ _-]+", "", s.lower())


def create_dirs(model_name, dist_name, noise_levels):
    directories = []
    dist_names = []

    if dist_name in DISTANCES["others"]:

        directories.append(
            os.path.join(
                distance_files_dir,
                model_name,
                "dist_covs_"
                + model_name
                + "_all_layers_imseed_648546621_N_1000_"
                + simplify_string(dist_name)
                + ".hdf5",
            )
        )
        dist_names.append(dist_name)

    else:
        for noise_level in noise_levels:
            directories.append(
                os.path.join(
                    distance_files_dir,
                    model_name,
                    "dist_covs_"
                    + model_name
                    + "_all_layers_imseed_648546621_N_1000_bval_"
                    + str(noise_level)
                    + "_"
                    + simplify_string(dist_name)
                    + ".hdf5",
                )
            )
            dist_names.append(dist_name + "_" + str(noise_level))

    return directories, dist_names, figure_saving_dir


def select_model_and_dist(model_name, dist_name, noise_levels):

    directories, dist_names, saving_dir = create_dirs(
        model_name, dist_name, noise_levels
    )

    if model_name == "vit_b_16":

        num_models = 5
        num_layers_per_model = 101

        borders = [3, 11, 19, 27, 35, 43, 51, 59, 67, 75, 83, 91, 99]
        wanted_layer_names = LAYER_GROUPS["vit_b_16"]
        figure_name = "vit_b_16"
        block_boundaries = [
            num_layers_per_model - 1,
            (2 * num_layers_per_model) - 1,
            (3 * num_layers_per_model) - 1,
            (4 * num_layers_per_model) - 1,
        ]
        diff_list = [
            "seed",
            "aug",
            "aug",
            "pretrain",
            "aug",
            "aug",
            "pretrain",
            "aug",
            "pretrain",
            "pretrain",
        ]

        with open(
            os.path.join(
                home_path,
                "layer_name_files/vit_b_16_all_layers_grouped.json",
            ),
            "r",
            encoding="utf-8",
        ) as f:
            model_layers = json.load(f)

    elif model_name == "resnet50":

        num_models = 5
        num_layers_per_model = 166

        borders = [
            4,
            14,
            24,
            34,
            44,
            54,
            64,
            74,
            84,
            94,
            104,
            114,
            124,
            134,
            144,
            154,
            164,
        ]
        wanted_layer_names = LAYER_GROUPS["resnet50"]
        figure_name = "resnet50"
        block_boundaries = [
            num_layers_per_model - 1,
            (2 * num_layers_per_model) - 1,
            (3 * num_layers_per_model) - 1,
            (4 * num_layers_per_model) - 1,
        ]
        diff_list = [
            "seed",
            "LR + aug",
            "LR + aug",
            "pretrain",
            "LR + aug",
            "LR + aug",
            "pretrain",
            "aug",
            "pretrain",
            "pretrain",
        ]

        with open(
            os.path.join(
                home_path,
                "layer_name_files/resnet50_all_layers_grouped.json",
            ),
            "r",
            encoding="utf-8",
        ) as f:
            model_layers = json.load(f)

    elif model_name == "efficientnet_v2_s":

        num_models = 5
        num_layers_per_model = 96

        borders = [
            4,
            8,
            12,
            17,
            23,
            28,
            34,
            43,
            53,
            62,
            72,
            81,
            91,
            93,
        ]
        wanted_layer_names = LAYER_GROUPS["efficientnet_v2_s"]
        figure_name = "efficientnet_v2_s"
        block_boundaries = [
            num_layers_per_model - 1,
            (2 * num_layers_per_model) - 1,
            (3 * num_layers_per_model) - 1,
            (4 * num_layers_per_model) - 1,
        ]
        diff_list = [
            "seed",
            "aug",
            "aug",
            "pretrain",
            "aug",
            "aug",
            "pretrain",
            "aug",
            "pretrain",
            "pretrain",
        ]

        with open(
            os.path.join(
                home_path,
                "layer_name_files/efficientnet_v2_s_all_layers_grouped.json",
            ),
            "r",
            encoding="utf-8",
        ) as f:
            model_layers = json.load(f)

    elif model_name == "swin_t":

        num_models = 5
        num_layers_per_model = 108

        borders = [
            3,
            11,
            19,
            21,
            29,
            37,
            39,
            47,
            55,
            63,
            71,
            79,
            87,
            89,
            97,
            105,
        ]
        wanted_layer_names = LAYER_GROUPS["swin_t"]
        figure_name = "swin_t"
        block_boundaries = [
            num_layers_per_model - 1,
            (2 * num_layers_per_model) - 1,
            (3 * num_layers_per_model) - 1,
            (4 * num_layers_per_model) - 1,
        ]
        diff_list = [
            "aug",  # 1 vs 2
            "aug",  # 1 vs 3
            "interp + aug",  # 1 vs 4
            "pretrain",  # 1 vs 5
            "seed",  # 2 vs 3
            "interp + aug",  # 2 vs 4
            "pretrain",  # 2 vs 5
            "interp + aug",  # 3 vs 4
            "pretrain",  # 3 vs 5
            "pretrain",  # 4 vs 5
        ]

        with open(
            os.path.join(
                home_path,
                "layer_name_files/swin_t_all_layers_grouped.json",
            ),
            "r",
            encoding="utf-8",
        ) as f:
            model_layers = json.load(f)

    elif model_name == "convnext_tiny":

        num_models = 5
        num_layers_per_model = 120

        borders = [
            3,
            9,
            15,
            21,
            23,
            29,
            35,
            41,
            43,
            49,
            55,
            61,
            67,
            73,
            79,
            85,
            91,
            97,
            99,
            105,
            111,
            117,
        ]
        wanted_layer_names = LAYER_GROUPS["convnext_tiny"]
        figure_name = "convnext_tiny"
        block_boundaries = [
            num_layers_per_model - 1,
            (2 * num_layers_per_model) - 1,
            (3 * num_layers_per_model) - 1,
            (4 * num_layers_per_model) - 1,
        ]
        diff_list = [
            "seed",
            "aug",
            "aug",
            "pretrain",
            "aug",
            "aug",
            "pretrain",
            "aug",
            "pretrain",
            "pretrain",
        ]

        with open(
            os.path.join(
                home_path,
                "layer_name_files/convnext_tiny_all_layers_grouped.json",
            ),
            "r",
            encoding="utf-8",
        ) as f:
            model_layers = json.load(f)

    elif model_name == "swin_v2_s":

        num_models = 5
        num_layers_per_model = 204

        borders = [
            3,
            11,
            19,
            21,
            29,
            37,
            39,
            47,
            55,
            63,
            71,
            79,
            87,
            95,
            103,
            111,
            119,
            127,
            135,
            143,
            151,
            159,
            167,
            175,
            183,
            185,
            193,
            201,
        ]
        wanted_layer_names = LAYER_GROUPS["swin_v2_s"]
        figure_name = "swin_v2_s"
        block_boundaries = [
            num_layers_per_model - 1,
            (2 * num_layers_per_model) - 1,
            (3 * num_layers_per_model) - 1,
            (4 * num_layers_per_model) - 1,
        ]
        diff_list = [
            "seed",
            "aug",
            "interp + aug",
            "pretrain",
            "aug",
            "interp + aug",
            "pretrain",
            "interp + aug",
            "pretrain",
            "pretrain",
        ]

        with open(
            os.path.join(
                home_path,
                "layer_name_files/swin_v2_s_all_layers_grouped.json",
            ),
            "r",
            encoding="utf-8",
        ) as f:
            model_layers = json.load(f)

    return (
        model_layers,
        figure_name,
        block_boundaries,
        num_models,
        num_layers_per_model,
        wanted_layer_names,
        borders,
        diff_list,
        directories,
        dist_names,
        saving_dir,
    )


def averaged_off_diag_blocks_matrix_plot(
    dists,
    dist_names,
    saving_dir,
    figure_name,
    num_models,
    num_layers_per_model,
    layer_names,
):
    for i, dist_name in enumerate(dist_names):

        blocks = (
            dists[i]
            .reshape(
                (num_models, num_layers_per_model, num_models, num_layers_per_model)
            )
            .transpose(0, 2, 1, 3)
            .reshape(
                num_models * num_models, num_layers_per_model, num_layers_per_model
            )
        )
        all_idx = np.triu(
            np.arange(num_models * num_models).reshape(num_models, num_models), k=1
        )
        idx = all_idx[np.where(all_idx != 0)]

        stack_blocks = []

        for i in idx:
            stack_blocks.append(blocks[i])

        np_stack_blocks = np.array(stack_blocks)
        avg_stack_blocks = np.mean(np_stack_blocks, axis=0)

        apply_style()
        fig, ax = get_fig()
        plt.imshow(avg_stack_blocks, "bone", vmin=0, vmax=1)
        plt.colorbar()
        plt.title(dist_name.capitalize() + " Distance")
        # Set tick positions
        ax.set_xticks(np.arange(len(layer_names)))
        ax.set_yticks(np.arange(len(layer_names)))

        # Set tick labels
        ax.set_xticklabels(layer_names, rotation=90, ha="right")  # Rotated for x-axis
        ax.set_yticklabels(layer_names)  # Normal for y-axis

        plt.tight_layout()  # Prevents label clipping
        # ax = plt.gca()
        # ax.set_axis_off()
        plt.savefig(
            saving_dir
            + dist_name
            + "_"
            + figure_name
            + "_off_diagonals_avged_heatmap.svg",
            dpi=800,
        )
        plt.close()


### Common plotting code for all models
distances = [
    "jsd",
    "cka",
]
nn_model_names = [
    "resnet50",
    "vit_b_16",
    "swin_t",
    "swin_v2_s",
    "convnext_tiny",
    "efficientnet_v2_s",
]

for model_name in nn_model_names:
    for distance in distances:
        (
            model_layers,
            figure_name,
            block_boundaries,
            num_models,
            num_layers_per_model,
            wanted_layer_names,
            borders,
            diff_list,
            directories,
            dist_names,
            saving_dir,
        ) = select_model_and_dist(model_name, distance, [100])

        dists = []

        for dir in directories:

            with h5py.File(dir, "r") as f:

                curr_dist = f["dist"][...]

                if (
                    distance in DISTANCES["others"]
                    and distance != "gulp"
                    and distance != "procrustes"
                    and distance != "nbsstable"
                ):
                    curr_dist = 1 - curr_dist
                    np.fill_diagonal(curr_dist, 0.0)

                elif "nbsstable" in distance:
                    curr_dist = curr_dist / 1000
                    curr_dist = 1 - curr_dist
                    np.fill_diagonal(curr_dist, 0.0)

                dists.append(curr_dist)

        stripped_model_layers = extract_prefix(list(model_layers.keys()))
        model_layer_names = rename_some_layers(stripped_model_layers, model_name)

        averaged_off_diag_blocks_matrix_plot(
            dists=dists,
            dist_names=dist_names,
            saving_dir=saving_dir,
            figure_name=figure_name,
            num_models=num_models,
            num_layers_per_model=num_layers_per_model,
            layer_names=model_layer_names,
        )
