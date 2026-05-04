import numpy as np
import os
from pathlib import Path
from BayesCompare.distances import DISTANCES
from BayesCompare.dist_utils import simplify_string
import matplotlib.pyplot as plt
import seaborn as sns
import pandas as pd
import json
from .plot_style import (
    apply_style,
    get_fig,
    PALETTE,
)

home_path = Path.home()

figure_saving_dir = os.path.join(home_path, "figures/")
distance_files_dir = os.path.join(home_path, "results/dists")
grouped_layername_dir = os.path.join(home_path, "layer_name_files")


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


LAYER_ORDERS_ABB_W_RARE_BLOCKS = {
    "resnet50": [
        "IL",
        "C1",
        "BN1",
        "RL1",
        "C2",
        "BN2",
        "RL2",
        "C3",
        "BN3",
        "Add1",
        "RL3",
        "LL",
    ],
    "vit_b_16": [
        "IL",
        "LN1",
        "Att1",
        "Add1",
        "LN2",
        "Lin1",
        "GL1",
        "Lin2",
        "Add2",
        "LL",
    ],
    "swin_t": [
        "IL",
        "LN1",
        "Att1",
        "Add1",
        "LN2",
        "Lin1",
        "GL1",
        "Lin2",
        "Add2",
        "PM1",
        "PM2",
        "LL",
    ],
    "swin_v2_s": [
        "IL",
        "Att1",
        "LN1",
        "Add1",
        "Lin1",
        "GL1",
        "Lin2",
        "LN2",
        "Add2",
        "PM1",
        "PM2",
        "LL",
    ],
    "convnext_tiny": [
        "IL",
        "DC1",
        "LN1",
        "C1",
        "GL1",
        "C2",
        "Add1",
        "DS1",
        "DS2",
        "LL",
    ],
    "efficientnet_v2_s": [
        "IL",
        "C1",
        "BN1",
        "SL1",
        "C2",
        "BN2\nNS",
        "BN2\nS",
        "SL2",
        "SE1",
        "C3",
        "BN3\nNS",
        "BN3\nS",
        "Add1",
        "LL",
    ],
}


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

    return directories


def create_df(values_mtx, elem_dict, metric_name, model_name):
    element_names = list(elem_dict.keys())

    df = pd.DataFrame(
        {
            "layer_name": np.repeat(element_names, values_mtx.shape[0]),
            "Layer Group": np.repeat(
                [elem_dict[name] for name in element_names], values_mtx.shape[0]
            ),
            "Distance": values_mtx.T.flatten(),
            "Metric": metric_name,
        }
    )

    filtered_df = df[df["Layer Group"].isin(LAYER_ORDERS[model_name])]

    return filtered_df


MODEL_IDX_DICT = {
    "resnet50": [10, 22],
    "vit_b_16": [1, 4, 11, 14],
    "swin_t": [1, 4, 11, 14],
    "swin_v2_s": [3, 8, 13, 18],
    "convnext_tiny": [0, 0],
    "efficientnet_v2_s": [5, 12, 19, 26],
}

MODEL_TICKS_TO_MARK = {
    "resnet50": [10],
    "vit_b_16": [1, 4],
    "swin_t": [1, 4],
    "swin_v2_s": [3, 8],
    "convnext_tiny": [7, 8],
    "efficientnet_v2_s": [5, 10, 12],
}


def box_plot(df, distance, model_name, noise_level, plot_type):

    layer_order = LAYER_ORDERS[model_name]

    # group_order = df.groupby("Layer Group")["Distance"].mean().sort_values().index

    apply_style()
    fig, ax = get_fig()
    ax = sns.boxplot(
        data=df,
        x="Layer Group",
        y="Distance",
        hue="Metric",
        palette={"jsd": "#648FFF", "cka": "#FFB000"},
        order=layer_order,  # layer_order,
        width=0.8,
        showfliers=True,
    )
    ax.legend_.remove()
    ax.set_xticklabels(LAYER_ORDERS_ABB_W_RARE_BLOCKS[model_name])
    # plt.xticks(labels=LAYER_ORDERS_ABB[model_name], rotation=90)
    ymax = 0.8
    ymin = 0
    y_offset = 0.05 * (ymax - ymin)

    for t in MODEL_TICKS_TO_MARK[model_name]:
        ax.text(
            t,
            0.4,  # slightly above plot
            "*",
            ha="center",
            va="bottom",
            color="#f5420cff",
            fontsize=16,
            fontweight="bold",
        )

    for i, label in enumerate(ax.get_xticklabels()):
        if i in MODEL_TICKS_TO_MARK[model_name]:
            label.set_fontweight("bold")

    plt.ylim(bottom=0, top=1)
    plt.xlabel("Layer Group")
    plt.ylabel("Distance")
    plt.grid(axis="y", color="gray", alpha=0.3, linewidth=0.5, zorder=5)
    plt.tight_layout()
    # plt.legend(title="Metric")

    ax = plt.gca()
    ax.spines["top"].set_visible(False)
    ax.spines["right"].set_visible(False)

    plt.savefig(
        os.path.join(figure_saving_dir, "appendix_figures/")
        + model_name
        + "_box_plot.svg",
        dpi=800,
    )
    plt.close()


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
noise_levels = [100]
plot_type = "box"


for model_name in nn_model_names:
    for distance in distances:

        with open(
            os.path.join(
                grouped_layername_dir,
                model_name + "_all_layers_grouped_nogroup_split.json",
            ),
            "r",
            encoding="utf-8",
        ) as f:
            grouped_layer_names = json.load(f)

        if distance in DISTANCES["ours"]:

            for noise_level in noise_levels:

                stacked_dist_dir = os.path.join(
                    figure_saving_dir,
                    model_name,
                    distance,
                    distance + "_" + str(noise_level) + "_stacked_dists.npy",
                )

                stacked_dist = np.load(stacked_dist_dir)
                df_jsd = create_df(
                    stacked_dist, grouped_layer_names, distance, model_name
                )

        elif distance in DISTANCES["others"]:

            stacked_dist_dir = os.path.join(
                figure_saving_dir,
                model_name,
                distance,
                distance + "_stacked_dists.npy",
            )

            stacked_dist = np.load(stacked_dist_dir)
            df_cka = create_df(stacked_dist, grouped_layer_names, distance, model_name)

    merged_df = pd.concat([df_jsd, df_cka], axis=0)
    box_plot(
        merged_df, distances, model_name, noise_level=[20, None], plot_type=plot_type
    )
