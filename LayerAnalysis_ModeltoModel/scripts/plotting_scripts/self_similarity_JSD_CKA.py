import numpy as np
import os
from pathlib import Path
from BayesCompare.distances import DISTANCES
import matplotlib.pyplot as plt
import json
import re
from .plot_style import (
    apply_style,
    get_fig,
    PALETTE,
)

home_path = Path.home()

figure_saving_dir = os.path.join(home_path, "figures/")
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

    saving_dir = os.path.join(
        figure_saving_dir + model_name + "/" + dist_name + "/",
    )

    return directories, dist_names, saving_dir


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


def averaged_line_plots(
    dist_names,
    saving_dir,
    figure_name,
    num_layers_per_model,
    all_layer_names,
    borders,  # list of border indexes corresponding to each block in architecture
    stacked_dists_saving_dir,
):

    borders_shifted = [i - 0.5 for i in borders]
    means = []
    vars = []
    stds = []

    colors = ["#648FFF", "#FFB000"]
    std_colors = ["#97B2F8", "#F8D78F"]

    for dist_idx, dist_name in enumerate(dist_names):

        stacked_diags = np.load(
            stacked_dists_saving_dir[dist_idx] + dist_name + "_stacked_dists.npy",
        )

        # Get the mean and std from the stacked diagonals
        means.append(stacked_diags.mean(axis=0))
        vars.append(stacked_diags.var(axis=0, ddof=1))
        stds.append(np.sqrt(stacked_diags.var(axis=0, ddof=1)))

    apply_style()
    fig, ax = get_fig()

    for idx, mean in enumerate(means):
        plt.plot(
            range(num_layers_per_model),
            mean,
            "-o",
            markersize=2,
            linewidth=1,
            color=colors[idx],
            zorder=15,
            label=dist_names[idx],
        )
        plt.fill_between(
            range(num_layers_per_model),
            mean - stds[idx],
            mean + stds[idx],
            alpha=0.5,
            color=std_colors[idx],
            zorder=10,
        )

    # Set x-axis labels and ticks, and y-axis label
    plt.xticks(
        ticks=range(num_layers_per_model),
        labels=all_layer_names,
        rotation=90,
        fontsize=6,
    )
    for i, label in enumerate(ax.get_xticklabels()):
        if "layernorm" in label._text:
            label.set_fontweight("bold")
        if "conv" in label._text:
            label._text = "conv"

    plt.xlabel("Layers", fontsize=12)
    plt.ylabel("Distance", fontsize=12)

    ax = plt.gca()

    # Remove the box around the plot
    ax.spines["top"].set_visible(False)
    ax.spines["right"].set_visible(False)

    # Make y-axis start from 0
    ax.set_ylim(bottom=0, top=1)
    ax.set_xlim(left=0, right=num_layers_per_model + 1)

    # ax.legend()

    # Arrange grid
    plt.grid(axis="x", color="gray", alpha=0.1, linewidth=0.5, zorder=5)
    plt.tight_layout()

    for x0 in borders_shifted:
        ax.axvline(x=x0, color="#f5420cff", linestyle="--", linewidth=1, zorder=0)

    plt.savefig(
        figure_saving_dir + "avg_layer_retrieval.svg",
        dpi=400,
    )
    plt.close()


### Common plotting code for all models
distances = ["jsd_100", "cka"]
saving_dirs = [
    "figures/vit_b_16/jsd/",
    "figures/vit_b_16/cka/",
]
nn_model_names = ["vit_b_16"]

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
        ) = select_model_and_dist(model_name, distance, [20])

        stripped_model_layers = extract_prefix(list(model_layers.keys()))
        for i, elem_name in enumerate(stripped_model_layers):
            if "attention" in elem_name:
                stripped_model_layers[i] = "attention"

        averaged_line_plots(
            dist_names=distances,
            saving_dir=saving_dirs,
            figure_name=figure_name,
            num_layers_per_model=num_layers_per_model,
            all_layer_names=stripped_model_layers,
            borders=borders,
            stacked_dists_saving_dir=saving_dirs,
        )
