import glob
import json
import os

import pandas as pd

from dotenv import load_dotenv

pd.set_option("display.max_columns", None)
pd.set_option("display.width", None)
pd.set_option("display.max_colwidth", None)


def get_layer_group(row):
    model = row["architecture"]
    layer = row["layer_only"]
    with open(
        f"{models_path}/layers/{model}_all_layers_grouped_nogroup_split.json", "r"
    ) as f:
        layer_groups = json.load(f)
    return layer_groups[layer]


def layer_stability(row):
    layer_group = row["layer_group"]
    if layer_group in stable_dict[row["architecture"]]:
        status = "stable"
    else:
        status = "unstable"
    return status


if __name__ == "__main__":
    # Parameters
    load_dotenv("env_variables.sh")
    DATA_PATH = os.environ["DATA_PATH"]
    project_path = os.path.join(DATA_PATH, "bayes-compare/nsd_data")
    stim_path = os.path.join(project_path, "image_sets")
    models_path = os.path.join(project_path, "models/")
    features_path = os.path.join(models_path, "cub2002011")
    layers_path = os.path.join(models_path, "layers")

    stable_dict = {
        "resnet50": ["relu3"],
        "vit_b_16": ["layernorm1", "layernorm2"],
        "swin_t": ["layernorm1", "layernorm2"],
        "swin_v2_s": ["add1", "add2"],
        "efficientnet_v2_s": ["batchnorm2_noskip", "batchnorm3_noskip", "add1"],
        "convnext_tiny": [],
        "convnext_tiny_modified": ["layernorm1"],
    }

    results_files = glob.glob("cub*.csv")
    all_dfs = []
    for results_file in results_files:
        all_dfs.append(pd.read_csv(results_file))
    results_df = pd.concat(all_dfs)
    results_df["layer_only"] = results_df["layer"].str.split("-").str[-1]

    # Get avg value across the 5 instances for each model and layer
    avg_df = (
        results_df.groupby(["architecture", "layer_only", "method"])[
            "test_balanced_accuracy"
        ]
        .agg(mean_accuracy="mean", std_accuracy="std", n_models="count")
        .reset_index()
    )
    avg_df["layer_group"] = avg_df.apply(get_layer_group, axis=1)
    avg_df["stability"] = avg_df.apply(layer_stability, axis=1)

    # Grand avg of per-layer instance-std, by stability, across all architectures
    instance_std_summary = avg_df.groupby(["method", "stability"])["std_accuracy"].agg(
        ["mean", "std", "count"]
    )
    print("STD acros instancess summary")
    print(instance_std_summary)
    print()

    # Per-architecture version, mirroring per_arch_summary but for std_accuracy
    per_arch_instance_std = (
        avg_df.groupby(["architecture", "method", "stability"])["std_accuracy"]
        .agg(["mean", "std", "count"])
        .unstack("stability")
    )
    per_arch_instance_std.columns = [
        f"{stat}_{stability}" for stat, stability in per_arch_instance_std.columns
    ]
    per_arch_instance_std = per_arch_instance_std.reset_index()
    print("STD across instances per architecture")
    print(per_arch_instance_std)

    # Get grand avg for both stable and unstable layers across all architectures
    summary = avg_df.groupby(["method", "stability"])["mean_accuracy"].agg(
        ["mean", "std", "count"]
    )
    print(summary)
    print()

    avg_df_noconvnext = avg_df[avg_df["architecture"] != "convnext_tiny"]
    summary_noconvnext = avg_df_noconvnext.groupby(["method", "stability"])[
        "mean_accuracy"
    ].agg(["mean", "std", "count"])
    print(summary_noconvnext)
    print()

    per_arch_summary = (
        avg_df.groupby(["architecture", "method", "stability"])["mean_accuracy"]
        .agg(["mean", "std", "count"])
        .unstack("stability")  # columns become a MultiIndex: (stat, stability)
    )

    # Flatten the MultiIndex columns into something like "mean_stable", "std_unstable", etc.
    per_arch_summary.columns = [
        f"{stat}_{stability}" for stat, stability in per_arch_summary.columns
    ]

    per_arch_summary = per_arch_summary.reset_index()
    cols_to_show = [c for c in per_arch_summary.columns if not c.startswith("count_")]
    print(per_arch_summary)

    # Separate table per architecture: MultiIndex (layer_group, method), columns mean/std
    def group_stability(architecture, layer_group):
        return "stable" if layer_group in stable_dict[architecture] else "unstable"

    per_arch_tables = {}
    for architecture, arch_df in avg_df.groupby("architecture"):
        table = (
            arch_df.groupby(["layer_group", "method"])["mean_accuracy"]
            .agg(mean="mean", std="std", count="count")
            .sort_index()
        )
        table["stability"] = [
            group_stability(architecture, layer_group)
            for layer_group, method in table.index
        ]
        per_arch_tables[architecture] = table

    # Print each one
    for architecture, table in per_arch_tables.items():
        print(f"=== {architecture} ===")
        print(table)
        print()
