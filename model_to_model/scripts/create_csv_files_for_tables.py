import numpy as np
import os
from pathlib import Path
from BayesCompare.distances import DISTANCES
from BayesCompare.dist_utils import simplify_string
import pandas as pd
import json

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


def create_df(values_mtx, elem_dict, metric_name, model_name):
    element_names = list(elem_dict.keys())

    df = pd.DataFrame(
        {
            "layer Name": np.repeat(element_names, values_mtx.shape[0]),
            "Layer Group": np.repeat(
                [elem_dict[name] for name in element_names], values_mtx.shape[0]
            ),
            "Distance": values_mtx.T.flatten(),
            "Metric": metric_name,
        }
    )

    filtered_df = df[df["Layer Group"].isin(LAYER_ORDERS[model_name])]

    return filtered_df


def create_csv(df, model_name):

    ## JSD means and STDs
    mean_jsd = (
        df[df["Metric"] == "jsd"]
        .groupby("Layer Group", as_index=False)["Distance"]
        .mean()
        .sort_values("Distance")
        .rename(columns={"Distance": "Mean"})
    )
    std_jsd = (
        df[df["Metric"] == "jsd"]
        .groupby("Layer Group", as_index=False)["Distance"]
        .std()
        .rename(columns={"Distance": "Std"})
    )

    all_jsd = mean_jsd.merge(std_jsd, on="Layer Group")

    all_jsd.to_csv(figure_saving_dir + model_name + "_jsd_means_std_df.csv")

    ## CKA means and STDs
    mean_cka = (
        df[df["Metric"] == "cka"]
        .groupby("Layer Group", as_index=False)["Distance"]
        .mean()
        .sort_values("Distance")
        .rename(columns={"Distance": "Mean"})
    )

    std_cka = (
        df[df["Metric"] == "cka"]
        .groupby("Layer Group", as_index=False)["Distance"]
        .std()
        .rename(columns={"Distance": "Std"})
    )

    all_cka = mean_cka.merge(std_cka, on="Layer Group")

    all_cka.to_csv(figure_saving_dir + model_name + "_cka_means_std_df.csv")

    ## Jaccard means and STDs
    mean_jaccard = (
        df[df["Metric"] == "jaccard"]
        .groupby("Layer Group", as_index=False)["Distance"]
        .mean()
        .sort_values("Distance")
        .rename(columns={"Distance": "Mean"})
    )

    std_jaccard = (
        df[df["Metric"] == "jaccard"]
        .groupby("Layer Group", as_index=False)["Distance"]
        .std()
        .rename(columns={"Distance": "Std"})
    )

    all_jaccard = mean_jaccard.merge(std_jaccard, on="Layer Group")

    all_jaccard.to_csv(figure_saving_dir + model_name + "_jaccard_means_std_df.csv")


distances = [
    "jsd",
    "cka",
    "jaccard",
]
nn_model_names = [
    "resnet50",
    "vit_b_16",
    "swin_t",
    "swin_v2_s",
    "convnext_tiny",
    "convnext_tiny_modified",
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

            if distance == "cka":
                df_cka = create_df(
                    stacked_dist, grouped_layer_names, distance, model_name
                )
            if distance == "jaccard":
                df_jaccard = create_df(
                    stacked_dist, grouped_layer_names, distance, model_name
                )

    merged_df = pd.concat([df_jsd, df_cka, df_jaccard], axis=0)
    create_csv(merged_df, model_name)
