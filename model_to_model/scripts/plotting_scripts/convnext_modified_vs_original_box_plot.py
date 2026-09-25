import numpy as np
import os
from pathlib import Path
from BayesCompare.distances import DISTANCES
from BayesCompare.dist_utils import simplify_string
import matplotlib.pyplot as plt
import seaborn as sns
import pandas as pd
import json
from plot_style import (
    apply_style,
    get_fig,
    PALETTE,
)

home_path = Path.home()

figure_saving_dir = os.path.join(home_path, "figures/")
distance_files_dir = os.path.join(home_path, "results/dists")
grouped_layername_dir = os.path.join(home_path, "layer_name_files")

LAYER_ORDERS = {
    "convnext_tiny": [
        "initial_layers",
        "dconv1",
        "layernorm1",
        "conv1",
        "gelu1",
        "conv2",
        "add1",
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


LAYER_ORDERS_ABB = {
    "convnext_tiny": [
        "IL",
        "DC1",
        "LN1",
        "C1",
        "GL1",
        "C2",
        "Add1",
        "LL",
    ],
    "convnext_tiny_modified": [
        "IL",
        "LN1",
        "DC1",
        "C1",
        "GL1",
        "C2",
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
            "Layer Name": np.repeat(element_names, values_mtx.shape[0]),
            "Layer Group": np.repeat(
                [elem_dict[name] for name in element_names], values_mtx.shape[0]
            ),
            "Distance": values_mtx.T.flatten(),
            "Metric": metric_name + "_" + model_name,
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
    "convnext_tiny_modified": [0, 0],
    "efficientnet_v2_s": [5, 12, 19, 26],
}

MODEL_TICKS_TO_MARK = {
    "resnet50": [10],
    "vit_b_16": [1, 4],
    "swin_t": [1, 4],
    "swin_v2_s": [3, 8],
    "convnext_tiny": [0, 0],
    "convnext_tiny_modified": [1],
    "efficientnet_v2_s": [5, 12],
}


def box_plot(df, distance, model_name, noise_level, plot_type):

    layer_order = LAYER_ORDERS[model_name]

    apply_style()
    fig, ax = get_fig()
    ax = sns.boxplot(
        data=df,
        x="Layer Group",
        y="Distance",
        hue="Metric",
        palette={
            "jsd_convnext_tiny": "#2E3872",
            "jsd_convnext_tiny_modified": "#8796E7",
            "cka_convnext_tiny": "#FF7300",
            "cka_convnext_tiny_modified": "#F7C31A",
        },
        hue_order=[
            "jsd_convnext_tiny",
            "jsd_convnext_tiny_modified",
            "cka_convnext_tiny",
            "cka_convnext_tiny_modified",
        ],
        order=layer_order,
        width=0.8,
        showfliers=False,
    )

    # ax.legend(
    #     [
    #         "JSD - ConvNext Original",
    #         "CKA - ConvNext Original",
    #         "JSD - ConvNext Modified",
    #         "CKA - ConvNext Modified",
    #     ],
    # )
    ax.legend_.remove()
    ax.set_xticklabels(LAYER_ORDERS_ABB[model_name])
    ymax = 0.8
    ymin = 0
    y_offset = 0.05 * (ymax - ymin)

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
        figure_saving_dir + model_name + "_box_plot_convnext_modified_vs_original.svg",
        dpi=800,
    )
    plt.close()


distances = [
    "jsd",
    "cka",
]
nn_model_names = [
    "convnext_tiny",
    "convnext_tiny_modified",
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

        if model_name == "convnext_tiny":

            if distance in DISTANCES["ours"]:

                for noise_level in noise_levels:

                    stacked_dist_dir = os.path.join(
                        figure_saving_dir,
                        model_name,
                        distance,
                        "4models_"
                        + distance
                        + "_"
                        + str(noise_level)
                        + "_stacked_dists.npy",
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
                    "4models_" + distance + "_stacked_dists.npy",
                )

                stacked_dist = np.load(stacked_dist_dir)
                df_cka = create_df(
                    stacked_dist, grouped_layer_names, distance, model_name
                )
        else:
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
                df_cka = create_df(
                    stacked_dist, grouped_layer_names, distance, model_name
                )

    if model_name == "convnext_tiny":
        merged_df_convnext = pd.concat([df_jsd, df_cka], axis=0)
    if model_name == "convnext_tiny_modified":
        merged_df_convnext_modified = pd.concat([df_jsd, df_cka], axis=0)

merged_df = pd.concat([merged_df_convnext, merged_df_convnext_modified], axis=0)
box_plot(merged_df, distances, model_name, noise_level=[20, None], plot_type=plot_type)
