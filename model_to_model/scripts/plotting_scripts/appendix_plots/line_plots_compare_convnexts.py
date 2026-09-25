import numpy as np
import os
from pathlib import Path
from BayesCompare.distances import DISTANCES
import matplotlib.pyplot as plt
import json
import re
from plot_style import (
    apply_style,
    get_fig,
    PALETTE,
)

home_path = Path.home()

figure_saving_dir = os.path.join(home_path, "figures/")
distance_files_dir = os.path.join(home_path, "results/dists")

LAYER_GROUPS = {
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
        "last_layers",
    ],
}
LAYER_ORDERS = {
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

    if isinstance(dist_name_list, list):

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

    elif isinstance(dist_name_list, str):
        if dist_name_list in DISTANCES["others"]:

            directories.append(
                os.path.join(
                    distance_files_dir,
                    model_name,
                    "dist_covs_"
                    + model_name
                    + "_all_layers_imseed_648546621_N_1000_"
                    + simplify_string(dist_name_list)
                    + ".hdf5",
                )
            )
            dist_names.append(dist_name_list)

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
                        + simplify_string(dist_name_list[:3])
                        + ".hdf5",
                    )
                )
                dist_names.append(dist_name_list[:3] + "_" + str(noise_level))

        saving_dir_list.append(
            os.path.join(
                figure_saving_dir + model_name + "/" + dist_name_list + "/",
            )
        )

    return directories, dist_names, saving_dir_list


def select_model_and_dist(model_name, dist_name, noise_levels):

    directories, dist_names, saving_dir = create_dirs(
        model_name, dist_name, noise_levels
    )

    if model_name == "convnext_tiny":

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
            "aug",
            "aug",
            "aug",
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
        num_layers_per_model = 121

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
    model_name,
):

    borders_shifted = [i - 0.5 for i in borders]
    means = []
    vars = []
    stds = []

    colors = ["#648FFF", "#FFB000"]
    std_colors = ["#97B2F8", "#F8D78F"]

    for dist_idx, dist_name in enumerate(dist_names):

        if model_name == "convnext_tiny":
            stacked_diags = np.load(
                stacked_dists_saving_dir[dist_idx]
                + "4models_"
                + dist_name
                + "_stacked_dists.npy",
            )

            # Get the mean and std from the stacked diagonals
            means.append(stacked_diags.mean(axis=0))
            vars.append(stacked_diags.var(axis=0, ddof=1))
            stds.append(np.sqrt(stacked_diags.var(axis=0, ddof=1)))
        elif model_name == "convnext_tiny_modified":
            stacked_diags = np.load(
                stacked_dists_saving_dir[dist_idx] + dist_name + "_stacked_dists.npy",
            )
            means.append(stacked_diags.mean(axis=0)[:-1])
            vars.append(stacked_diags.var(axis=0, ddof=1)[:-1])
            stds.append(np.sqrt(stacked_diags.var(axis=0, ddof=1))[:-1])

    apply_style()
    fig, ax = get_fig()

    if model_name == "convnext_tiny":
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

    elif model_name == "convnext_tiny_modified":
        for idx, mean in enumerate(means):
            plt.plot(
                range(num_layers_per_model - 1),
                mean,
                "-o",
                markersize=2,
                linewidth=1,
                color=colors[idx],
                zorder=15,
                label=dist_names[idx],
            )
            plt.fill_between(
                range(num_layers_per_model - 1),
                mean - stds[idx],
                mean + stds[idx],
                alpha=0.5,
                color=std_colors[idx],
                zorder=10,
            )

    if model_name == "convnext_tiny":
        plt.xticks(
            ticks=range(num_layers_per_model),
            labels=all_layer_names,
            rotation=90,
            fontsize=6,
        )
    elif model_name == "convnext_tiny_modified":
        plt.xticks(
            ticks=range(num_layers_per_model - 1),
            labels=all_layer_names[:-1],
            rotation=90,
            fontsize=6,
        )

    if model_name == "convnext_tiny":
        for i, label in enumerate(ax.get_xticklabels()):
            if "downsample" in label._text:
                label.set_fontweight("bold")

    elif model_name == "convnext_tiny_modified":
        for i, label in enumerate(ax.get_xticklabels()):
            if "layernorm" in label._text:
                label.set_fontweight("bold")

    plt.xlabel("Layers", fontsize=12)
    plt.ylabel("Distance", fontsize=12)

    ax = plt.gca()

    ax.spines["top"].set_visible(False)
    ax.spines["right"].set_visible(False)

    ax.set_ylim(bottom=0, top=1)
    ax.set_xlim(left=0, right=num_layers_per_model + 1)

    # ax.legend()

    plt.grid(axis="x", color="gray", alpha=0.1, linewidth=0.5, zorder=5)
    plt.tight_layout()

    for x0 in borders_shifted:
        ax.axvline(x=x0, color="#f5420cff", linestyle="--", linewidth=1, zorder=0)

    plt.savefig(
        figure_saving_dir
        + "appendix_figures/"
        + "4models_"
        + model_name
        + "_avg_layer_retrieval.svg",
        dpi=400,
    )
    plt.close()


def rename_some_layers(layer_names, model_name):
    for i, layer_name in enumerate(layer_names):

        if "linear" in layer_name and i < len(layer_names) - 1:
            layer_names[i] = "conv"
        elif "conv" in layer_name:
            layer_names[i] = "dConv"
        elif "adaptive" in layer_name:
            layer_names[i] = "avgpool"
        elif "iadd" in layer_name:
            layer_names[i] = "add"

    layer_names[21] = "downsample1"
    layer_names[22] = "downsample2"
    layer_names[41] = "downsample1"
    layer_names[42] = "downsample2"
    layer_names[97] = "downsample1"
    layer_names[98] = "downsample2"

    if model_name == "convnext_tiny":
        layer_names[-1] = "linear"
    elif model_name == "convnext_tiny_modified":
        layer_names[-2] = "linear"
    return layer_names


distances = ["jsd_100", "cka"]
nn_model_names = [
    "convnext_tiny",
    "convnext_tiny_modified",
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
