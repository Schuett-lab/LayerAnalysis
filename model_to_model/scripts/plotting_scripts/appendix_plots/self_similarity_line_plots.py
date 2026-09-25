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
        "initial_layers",
        "conv1",
        "batchnorm1",
        "relu1",
        "conv2",
        "batchnorm2",
        "relu2",
        "conv3",
        "batchnorm3",
        "add1",
        "relu3",
        "last_layers",
    ],
    "vit_b_16": [
        "initial_layers",
        "layernorm1",
        "attention1",
        "add1",
        "layernorm2",
        "linear1",
        "gelu1",
        "linear2",
        "add2",
        "last_layers",
    ],
    "swin_t": [
        "initial_layers",
        "layernorm1",
        "attention1",
        "add1",
        "layernorm2",
        "linear1",
        "gelu1",
        "linear2",
        "add2",
        "patchmerge1",
        "patchmerge2",
        "last_layers",
    ],
    "swin_v2_s": [
        "initial_layers",
        "attention1",
        "layernorm1",
        "add1",
        "linear1",
        "gelu1",
        "linear2",
        "layernorm2",
        "add2",
        "patchmerge1",
        "patchmerge2",
        "last_layers",
    ],
    "convnext_tiny": [
        "initial_layers",
        "dconv1",
        "layernorm1",
        "conv1",
        "gelu1",
        "conv2",
        "add1",
        "downsample1",
        "downsample2",
        "last_layers",
    ],
    "convnext_tiny_modified": [
        "initial_layers",
        "layernorm1",
        "dconv1",
        "conv1",
        "gelu1",
        "conv2",
        "add1",
        "downsample1",
        "downsample2",
        "last_layers",
    ],
    "efficientnet_v2_s": [
        "initial_layers",
        "conv1",
        "batchnorm1",
        "silu1",
        "conv2",
        "batchnorm2_noskip",
        "batchnorm2_skip",
        "silu2",
        "squeezeexcitation1",
        "conv3",
        "batchnorm3_noskip",
        "batchnorm3_skip",
        "add1",
        "last_layers",
    ],
}
LAYER_ORDERS = {
    "resnet50": [
        "initial_layers",
        "conv1",
        "batchnorm1",
        "relu1",
        "conv2",
        "batchnorm2",
        "relu2",
        "conv3",
        "batchnorm3",
        "add1",
        "relu3",
        "last_layers",
    ],
    "vit_b_16": [
        "initial_layers",
        "layernorm1",
        "attention1",
        "add1",
        "layernorm2",
        "linear1",
        "gelu1",
        "linear2",
        "add2",
        "last_layers",
    ],
    "swin_t": [
        "initial_layers",
        "layernorm1",
        "attention1",
        "add1",
        "layernorm2",
        "linear1",
        "gelu1",
        "linear2",
        "add2",
        "patchmerge1",
        "patchmerge2",
        "last_layers",
    ],
    "swin_v2_s": [
        "initial_layers",
        "attention1",
        "layernorm1",
        "add1",
        "linear1",
        "gelu1",
        "linear2",
        "layernorm2",
        "add2",
        "patchmerge1",
        "patchmerge2",
        "last_layers",
    ],
    "convnext_tiny": [
        "initial_layers",
        "dconv1",
        "layernorm1",
        "conv1",
        "gelu1",
        "conv2",
        "add1",
        "downsample1",
        "downsample2",
        "last_layers",
    ],
    "convnext_tiny": [
        "initial_layers",
        "layernorm1",
        "dconv1",
        "conv1",
        "gelu1",
        "conv2",
        "add1",
        "downsample1",
        "downsample2",
        "last_layers",
    ],
    "efficientnet_v2_s": [
        "initial_layers",
        "conv1",
        "batchnorm1",
        "silu1",
        "conv2",
        "batchnorm2_noskip",
        "batchnorm2_skip",
        "silu2",
        "squeezeexcitation1",
        "conv3",
        "batchnorm3_noskip",
        "batchnorm3_skip",
        "add1",
        "last_layers",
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


def create_dirs(model_name, dist_name_list, noise_levels):
    directories = []
    dist_names = []
    saving_dir_list = []

    for dist_name_elem in dist_name_list:
        if dist_name_elem in DISTANCES["others"]:

            directories.append(
                os.path.join(
                    distance_files_dir,
                    model_name,
                    "dist_covs_"
                    + model_name
                    + "_all_layers_imseed_648546621_N_1000_"
                    + simplify_string(dist_name_elem)
                    + ".hdf5",
                )
            )
            dist_names.append(dist_name_elem)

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
                        + simplify_string(dist_name_elem)
                        + ".hdf5",
                    )
                )
                dist_names.append(dist_name_elem + "_" + str(noise_level))

        saving_dir_list.append(
            os.path.join(
                figure_saving_dir + model_name + "/" + dist_name_elem + "/",
            )
        )

    return directories, dist_names, saving_dir_list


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

    elif model_name == "convnext_tiny_modified":

        num_models = 4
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
        wanted_layer_names = LAYER_GROUPS["convnext_tiny_modified"]
        figure_name = "convnext_tiny_modified"
        block_boundaries = [
            num_layers_per_model - 1,
            (2 * num_layers_per_model) - 1,
            (3 * num_layers_per_model) - 1,
        ]
        diff_list = [
            "seed",
            "aug",
            "aug",
            "aug",
            "aug",
            "aug",
        ]

        with open(
            os.path.join(
                home_path,
                "layer_name_files/convnext_tiny_modified_all_layers_grouped.json",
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


def get_layer_group_indices(model_name):
    with open(
        os.path.join(
            home_path,
            "layer_name_files/" + model_name + "_all_layers_grouped.json",
        ),
        "r",
        encoding="utf-8",
    ) as f:
        model_layers = json.load(f)

    if model_name == "resnet50":
        indices = [i for i, (_, v) in enumerate(model_layers.items()) if v == "relu3"]
    elif model_name == "efficientnet_v2_s":
        indices = [
            i
            for i, (_, v) in enumerate(model_layers.items())
            if "noskip" in v or "add" in v
        ]

    return indices


def averaged_line_plots(
    dist_names,
    saving_dir,
    figure_name,
    num_layers_per_model,
    all_layer_names,
    borders,  # list of border indexes corresponding to each block in architecture
    stacked_dists_saving_dir,
    model_name,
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
    if model_name == "swin_v2_s":
        plt.xticks(
            ticks=range(num_layers_per_model),
            labels=all_layer_names,
            rotation=90,
            fontsize=4,
        )
    else:
        plt.xticks(
            ticks=range(num_layers_per_model),
            labels=all_layer_names,
            rotation=90,
            fontsize=6,
        )

    if model_name == "resnet50":
        selected_layer_idx = get_layer_group_indices(model_name)
        for i, label in enumerate(ax.get_xticklabels()):
            if i in selected_layer_idx:
                label.set_fontweight("bold")

    elif model_name == "vit_b_16" or model_name == "swin_t":
        for i, label in enumerate(ax.get_xticklabels()):
            if "layernorm" in label._text:
                label.set_fontweight("bold")

    elif model_name == "swin_v2_s":
        for i, label in enumerate(ax.get_xticklabels()):
            if "add" in label._text:
                label.set_fontweight("bold")

    elif model_name == "convnext_tiny":
        for i, label in enumerate(ax.get_xticklabels()):
            if "downsample" in label._text:
                label.set_fontweight("bold")

    elif model_name == "efficientnet_v2_s":
        selected_layer_idx = get_layer_group_indices(model_name)
        for i, label in enumerate(ax.get_xticklabels()):
            if i in selected_layer_idx:
                label.set_fontweight("bold")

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
        figure_saving_dir
        + "appendix_figures/"
        + model_name
        + "_avg_layer_retrieval.svg",
        dpi=400,
    )
    plt.close()


def rename_some_layers(layer_names, model_name):
    for i, layer_name in enumerate(layer_names):

        if model_name == "convnext_tiny" or model_name == "convnext_tiny_modified":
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

        elif model_name == "convnext_tiny" or model_name == "convnext_tiny_modified":
            layer_names[21] = "downsample1"
            layer_names[22] = "downsample2"
            layer_names[41] = "downsample1"
            layer_names[42] = "downsample2"
            layer_names[97] = "downsample1"
            layer_names[98] = "downsample2"

    return layer_names


### Common plotting code for all models
distances = ["jsd_100", "cka"]
nn_model_names = [
    "resnet50",
    "vit_b_16",
    "swin_t",
    "swin_v2_s",
    "convnext_tiny",
    "convnext_tiny_modified",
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

        stripped_model_layers = extract_prefix(list(model_layers.keys()))
        model_layer_names = rename_some_layers(stripped_model_layers, model_name)

        saving_dirs = [
            "figures/" + model_name + "/jsd/",
            "figures/" + model_name + "/cka/",
        ]

        averaged_line_plots(
            dist_names=distances,
            saving_dir=saving_dir,
            figure_name=figure_name,
            num_layers_per_model=num_layers_per_model,
            all_layer_names=stripped_model_layers,
            borders=borders,
            stacked_dists_saving_dir=saving_dirs,
            model_name=model_name,
        )
