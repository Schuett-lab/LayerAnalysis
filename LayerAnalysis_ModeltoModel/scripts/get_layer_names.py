import os
import json
import torch
import torchvision
import torchlens as tl
from pathlib import Path

home_path = Path.home()

## Global definitions

LAYER_TYPES = {
    "resnet50": [
        "conv2d",
        "batchnorm",
        "relu",
        "add",
        "input",
        "avgpool",
        "linear",
    ],
    "vit_b_16": [
        "input",
        "linear",
        "add",
        "gelu",
        "layernorm",
        "attention",
        "conv2d",
    ],
    "swin_t": [
        "layernorm",
        "add",
        "input",
        "conv2d",
        "avgpool",
        "linear",
        "contiguous",  # output of attention block
        "gelu",
    ],
    "swin_v2_s": [
        "layernorm",
        "add",
        "input",
        "conv2d",
        "gelu",
        "avgpool",
        "linear",
        "contiguous",  # output of attention block
    ],
    "convnext_tiny": [
        "layernorm",
        "add",
        "input",
        "conv2d",
        "gelu",
        "avgpool",
        "linear",
    ],
    "efficientnet_v2_s": [
        "input",
        "iadd",
        "conv2d" "silu",
        "batchnorm",
        "mul",  # output of squeeze excitation block
        "avgpool",
        "linear",
    ],
}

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
    ],
}


## Helper functions


def get_model(model_name):

    if torch.cuda.is_available():
        device = "cuda"
    else:
        device = "cpu"

    if model_name == "resnet50":
        model = torchvision.models.get_model(
            model_name, weights=torchvision.models.ResNet50_Weights.IMAGENET1K_V1
        ).to(torch.device(device))

    elif model_name == "vit_b_16":
        model = torchvision.models.get_model(
            model_name, weights=torchvision.models.ViT_B_16_Weights.IMAGENET1K_V1
        ).to(torch.device(device))

    elif model_name == "swin_t":
        model = torchvision.models.get_model(
            model_name, weights=torchvision.models.Swin_T_Weights.IMAGENET1K_V1
        ).to(torch.device(device))

    elif model_name == "swin_v2_s":
        model = torchvision.models.get_model(
            model_name, weights=torchvision.models.Swin_V2_S_Weights.IMAGENET1K_V1
        ).to(torch.device(device))

    elif model_name == "convnext_tiny":
        model = torchvision.models.get_model(
            model_name, weights=torchvision.models.ConvNeXt_Tiny_Weights.IMAGENET1K_V1
        ).to(torch.device(device))

    elif model_name == "efficientnet_v2_s":
        model = torchvision.models.get_model(
            model_name,
            weights=torchvision.models.EfficientNet_V2_S_Weights.IMAGENET1K_V1,
        ).to(torch.device(device))

    return model.eval()


def get_all_layers_ungrouped(model_name, all_layers):
    wanted_layer_names = []
    wanted_layer_indices = []

    if model_name == "resnet50":

        downsample_modules = [
            "conv2d_5_13",
            "batchnorm_5_14",
            "conv2d_15_45",
            "batchnorm_15_46",
            "conv2d_28_87",
            "batchnorm_28_88",
            "conv2d_47_149",
            "batchnorm_47_150",
        ]

        for i, layer in enumerate(all_layers):

            if any(ref in layer for ref in LAYER_TYPES[model_name]):
                if layer not in downsample_modules:
                    wanted_layer_names.append(layer)
                    wanted_layer_indices.append(i)

    elif model_name == "vit_b_16":

        for i, layer in enumerate(all_layers):

            if any(ref in layer for ref in LAYER_TYPES[model_name]):
                if "linear" in layer:
                    if i <= (len(all_layers) - 4):
                        if "transpose" in all_layers[i + 2]:
                            wanted_layer_names.append(all_layers[i + 2])
                            wanted_layer_indices.append(i + 2)
                        elif "transpose" in all_layers[i - 1]:
                            continue
                        else:
                            wanted_layer_names.append(layer)
                            wanted_layer_indices.append(i)
                    else:
                        wanted_layer_names.append(layer)
                        wanted_layer_indices.append(i)
                else:
                    wanted_layer_names.append(layer)
                    wanted_layer_indices.append(i)

    elif model_name == "swin_t":

        for i, layer in enumerate(all_layers):

            if any(ref in layer for ref in LAYER_TYPES[model_name]):

                if "linear" in layer:
                    if "reshape" not in all_layers[i - 1]:
                        wanted_layer_names.append(layer)
                        wanted_layer_indices.append(i)
                    else:
                        continue
                elif "contiguous" in layer:
                    if "identity" in all_layers[i + 1]:
                        wanted_layer_names.append(layer)
                        wanted_layer_indices.append(i)
                    else:
                        continue
                elif "add" in layer:
                    if "identity" in all_layers[i - 1]:
                        wanted_layer_names.append(layer)
                        wanted_layer_indices.append(i)
                    else:
                        continue
                else:
                    wanted_layer_names.append(layer)
                    wanted_layer_indices.append(i)

    elif model_name == "swin_v2_s":

        for i, layer in enumerate(all_layers):

            if any(ref in layer for ref in LAYER_TYPES[model_name]):

                if "linear" in layer:
                    if (
                        ("reshape" not in all_layers[i - 1])
                        and (
                            "relu" not in all_layers[i - 1]
                            and "relu" not in all_layers[i + 1]
                        )
                        and ("zero" not in all_layers[i - 1])
                    ):
                        wanted_layer_names.append(layer)
                        wanted_layer_indices.append(i)
                    else:
                        continue
                elif "contiguous" in layer:
                    if "layernorm" in all_layers[i + 1]:
                        wanted_layer_names.append(layer)
                        wanted_layer_indices.append(i)
                    else:
                        continue
                elif "add" in layer:
                    if "identity" in all_layers[i - 1]:
                        wanted_layer_names.append(layer)
                        wanted_layer_indices.append(i)
                    else:
                        continue
                else:
                    wanted_layer_names.append(layer)
                    wanted_layer_indices.append(i)

    elif model_name == "convnext_tiny":

        for i, layer in enumerate(all_layers):

            if any(ref in layer for ref in LAYER_TYPES[model_name]):
                wanted_layer_names.append(layer)
                wanted_layer_indices.append(i)

    elif model_name == "efficientnet_v2_s":

        wanted_layer_indices = [
            0,
            1,
            4,
            5,
            6,
            9,
            10,
            12,
            13,
            16,
            17,
            19,
            20,
            23,
            24,
            25,
            28,
            40,
            43,
            44,
            45,
            48,
            50,
            62,
            65,
            66,
            67,
            70,
            93,
            96,
            97,
            98,
            101,
            103,
            104,
            107,
            108,
            109,
            112,
            113,
            119,
            120,
            123,
            212,
            215,
            216,
            217,
            220,
            221,
            227,
            228,
            231,
            233,
            234,
            237,
            238,
            239,
            242,
            243,
            249,
            250,
            253,
            408,
            411,
            412,
            413,
            416,
            417,
            423,
            424,
            427,
            429,
            430,
            433,
            434,
            435,
            438,
            439,
            445,
            446,
            449,
            736,
            739,
            740,
            741,
            744,
            745,
            751,
            752,
            755,
            757,
            758,
            761,
            762,
            763,
            766,
        ]

        wanted_layer_names = [
            all_layers[selected_layer_idxs]
            for selected_layer_idxs in wanted_layer_indices
        ]

    return dict(zip(wanted_layer_names, wanted_layer_indices))


def group_layers(model_name, ungrouped_layers, all_layers):
    wanted_layer_groups = []
    all_ungrouped_names = list(ungrouped_layers.keys())

    if model_name == "resnet50":
        i = 0
        while i < len(all_ungrouped_names):
            layer = all_ungrouped_names[i]
            if i > 3:
                if layer == "conv2d_2_5":
                    wanted_layer_groups.append("conv1")
                    wanted_layer_groups.append("batchnorm1")
                    wanted_layer_groups.append("relu1")
                    i += 3
                elif "conv" in layer and "add" in all_ungrouped_names[i - 2]:
                    wanted_layer_groups.append("conv1")
                    wanted_layer_groups.append("batchnorm1")
                    wanted_layer_groups.append("relu1")
                    i += 3
                elif "conv" in layer and "add" in all_ungrouped_names[i + 2]:
                    wanted_layer_groups.append("conv3")
                    wanted_layer_groups.append("batchnorm3")
                    wanted_layer_groups.append("add1")
                    wanted_layer_groups.append("relu3")
                    i += 4
                elif (
                    "conv" in layer
                    and "conv" in all_ungrouped_names[i + 3]
                    and "conv" in all_ungrouped_names[i + 3]
                ):
                    wanted_layer_groups.append("conv2")
                    wanted_layer_groups.append("batchnorm2")
                    wanted_layer_groups.append("relu2")
                    i += 3
                else:
                    # wanted_layer_groups.append("nogroup")
                    wanted_layer_groups.append("last_layers")
                    i += 1
            else:
                # wanted_layer_groups.append("nogroup")
                wanted_layer_groups.append("initial_layers")
                i += 1

    elif model_name == "vit_b_16":
        for i, layer in enumerate(all_ungrouped_names):
            if i < len(all_ungrouped_names) - 2 and i > 2:
                if "layernorm" in layer and "attention" in all_ungrouped_names[i + 1]:
                    wanted_layer_groups.append("layernorm1")
                elif "layernorm" in layer and "linear" in all_ungrouped_names[i + 1]:
                    wanted_layer_groups.append("layernorm2")
                elif "linear" in layer and "gelu" in all_ungrouped_names[i + 1]:
                    wanted_layer_groups.append("linear1")
                elif "linear" in layer and "gelu" in all_ungrouped_names[i - 1]:
                    wanted_layer_groups.append("linear2")
                elif "add" in layer and "attention" in all_ungrouped_names[i - 1]:
                    wanted_layer_groups.append("add1")
                elif "add" in layer and "linear" in all_ungrouped_names[i - 1]:
                    wanted_layer_groups.append("add2")
                elif "gelu" in layer:
                    wanted_layer_groups.append("gelu1")
                elif "attention" in layer:
                    wanted_layer_groups.append("attention1")
            # else:
            #     wanted_layer_groups.append("nogroup")
            elif i <= 2:
                wanted_layer_groups.append("initial_layers")
            elif i >= len(all_ungrouped_names) - 2:
                wanted_layer_groups.append("last_layers")

    elif model_name == "swin_t":

        patch_merge_elements = [
            "layernorm_6_119",
            "linear_9_120",
            "layernorm_11_236",
            "linear_18_237",
            "layernorm_24_571",
            "linear_43_572",
        ]

        for i, layer in enumerate(all_ungrouped_names):
            if i < len(all_ungrouped_names) - 2 and i > 2:
                if (
                    "layernorm" in layer
                    and "contiguous" in all_ungrouped_names[i + 1]
                    and layer not in patch_merge_elements
                ):
                    wanted_layer_groups.append("layernorm1")
                elif (
                    "layernorm" in layer
                    and "linear" in all_ungrouped_names[i + 1]
                    and layer not in patch_merge_elements
                ):
                    wanted_layer_groups.append("layernorm2")
                elif "layernorm" in layer and layer in patch_merge_elements:
                    wanted_layer_groups.append("patchmerge1")
                elif (
                    "linear" in layer
                    and "gelu" in all_ungrouped_names[i + 1]
                    and layer not in patch_merge_elements
                ):
                    wanted_layer_groups.append("linear1")
                elif (
                    "linear" in layer
                    and "gelu" in all_ungrouped_names[i - 1]
                    and layer not in patch_merge_elements
                ):
                    wanted_layer_groups.append("linear2")
                elif "linear" in layer and layer in patch_merge_elements:
                    wanted_layer_groups.append("patchmerge2")
                elif "add" in layer and "contiguous" in all_ungrouped_names[i - 1]:
                    wanted_layer_groups.append("add1")
                elif "add" in layer and "linear" in all_ungrouped_names[i - 1]:
                    wanted_layer_groups.append("add2")
                elif "gelu" in layer:
                    wanted_layer_groups.append("gelu1")
                elif "contiguous" in layer:
                    wanted_layer_groups.append("attention1")

            # else:
            #     wanted_layer_groups.append("nogroup")
            elif i <= 2:
                wanted_layer_groups.append("initial_layers")
            elif i >= len(all_ungrouped_names) - 2:
                wanted_layer_groups.append("last_layers")

    elif model_name == "swin_v2_s":

        patch_merge_elements = [
            "linear_13_157",
            "layernorm_6_158",
            "linear_26_312",
            "layernorm_11_313",
            "linear_135_1643",
            "layernorm_48_1644",
        ]

        for i, layer in enumerate(all_ungrouped_names):
            if i < len(all_ungrouped_names) - 2 and i > 2:
                if (
                    "layernorm" in layer
                    and "contiguous" in all_ungrouped_names[i - 1]
                    and layer not in patch_merge_elements
                ):
                    wanted_layer_groups.append("layernorm1")
                elif (
                    "layernorm" in layer
                    and "linear" in all_ungrouped_names[i - 1]
                    and layer not in patch_merge_elements
                ):
                    wanted_layer_groups.append("layernorm2")
                elif "layernorm" in layer and layer in patch_merge_elements:
                    wanted_layer_groups.append("patchmerge2")
                elif (
                    "linear" in layer
                    and "gelu" in all_ungrouped_names[i + 1]
                    and layer not in patch_merge_elements
                ):
                    wanted_layer_groups.append("linear1")
                elif (
                    "linear" in layer
                    and "gelu" in all_ungrouped_names[i - 1]
                    and layer not in patch_merge_elements
                ):
                    wanted_layer_groups.append("linear2")
                elif "linear" in layer and layer in patch_merge_elements:
                    wanted_layer_groups.append("patchmerge1")
                elif "add" in layer and "contiguous" in all_ungrouped_names[i - 2]:
                    wanted_layer_groups.append("add1")
                elif "add" in layer and "linear" in all_ungrouped_names[i - 2]:
                    wanted_layer_groups.append("add2")
                elif "gelu" in layer:
                    wanted_layer_groups.append("gelu1")
                elif "contiguous" in layer:
                    wanted_layer_groups.append("attention1")

            # else:
            #     wanted_layer_groups.append("nogroup")
            elif i <= 2:
                wanted_layer_groups.append("initial_layers")
            elif i >= len(all_ungrouped_names) - 2:
                wanted_layer_groups.append("last_layers")

    elif model_name == "convnext_tiny":
        downsample_modules = [
            "layernorm_5_36",
            "conv2d_5_38",
            "layernorm_9_70",
            "conv2d_9_72",
            "layernorm_19_164",
            "conv2d_19_166",
        ]

        for i, layer in enumerate(all_ungrouped_names):
            if i < len(all_ungrouped_names) - 2 and i > 2:
                if "conv" in layer and layer not in downsample_modules:
                    wanted_layer_groups.append("conv1")
                elif "conv" in layer and layer in downsample_modules:
                    wanted_layer_groups.append("downsample2")
                elif "linear" in layer and "layernorm" in all_ungrouped_names[i - 1]:
                    wanted_layer_groups.append("linear1")
                elif "linear" in layer and "gelu" in all_ungrouped_names[i - 1]:
                    wanted_layer_groups.append("linear2")
                elif "layernorm" in layer and layer not in downsample_modules:
                    wanted_layer_groups.append("layernorm1")
                elif "layernorm" in layer and layer in downsample_modules:
                    wanted_layer_groups.append("downsample1")
                elif "gelu" in layer:
                    wanted_layer_groups.append("gelu1")
                elif "add" in layer:
                    wanted_layer_groups.append("add1")

            # else:
            #     wanted_layer_groups.append("nogroup")
            elif i <= 2:
                wanted_layer_groups.append("initial_layers")
            elif i >= len(all_ungrouped_names) - 2:
                wanted_layer_groups.append("last_layers")

    elif model_name == "efficientnet_v2_s":
        wanted_layer_groups = [
            # "nogroup",
            # "nogroup",
            # "nogroup",
            # "nogroup",
            "initial_layers",
            "initial_layers",
            "initial_layers",
            "initial_layers",
            "conv1",
            "batchnorm1",
            "silu1",
            "add1",
            "conv1",
            "batchnorm1",
            "silu1",
            "add1",
            "conv1",
            "batchnorm1",
            "silu1",
            "conv2",
            "batchnorm2",
            "conv1",
            "batchnorm1",
            "silu1",
            "conv2",
            "batchnorm2",
            "add1",
            "conv1",
            "batchnorm1",
            "silu1",
            "conv2",
            "batchnorm2",
            "conv1",
            "batchnorm1",
            "silu1",
            "conv2",
            "batchnorm2",
            "add1",
            "conv1",
            "batchnorm1",
            "silu1",
            "conv2",
            "batchnorm2",
            "silu2",
            "squeezeexcitation1",
            "conv3",
            "batchnorm3",
            "conv1",
            "batchnorm1",
            "silu1",
            "conv2",
            "batchnorm2",
            "silu2",
            "squeezeexcitation1",
            "conv3",
            "batchnorm3",
            "add1",
            "conv1",
            "batchnorm1",
            "silu1",
            "conv2",
            "batchnorm2",
            "silu2",
            "squeezeexcitation1",
            "conv3",
            "batchnorm3",
            "conv1",
            "batchnorm1",
            "silu1",
            "conv2",
            "batchnorm2",
            "silu2",
            "squeezeexcitation1",
            "conv3",
            "batchnorm3",
            "add1",
            "conv1",
            "batchnorm1",
            "silu1",
            "conv2",
            "batchnorm2",
            "silu2",
            "squeezeexcitation1",
            "conv3",
            "batchnorm3",
            "conv1",
            "batchnorm1",
            "silu1",
            "conv2",
            "batchnorm2",
            "silu2",
            "squeezeexcitation1",
            "conv3",
            "batchnorm3",
            "add1",
            "conv1",
            "batchnorm1",
            "silu1",
            # "nogroup",
            # "nogroup",
            "last_layers",
            "last_layers",
        ]

    return dict(zip(all_ungrouped_names, wanted_layer_groups))


def main():

    model_names_list = [
        "resnet50",
        "vit_b_16",
        "swin_t",
        "swin_v2_s",
        "convnext_tiny",
        "efficientnet_v2_s",
    ]

    mock_input = torch.rand(1, 3, 224, 224)

    saving_dir = os.path.join(Path.cwd().parents[0], "layer_name_files/")
    Path(saving_dir).mkdir(parents=True, exist_ok=True)

    for model_name in model_names_list:

        model = get_model(model_name)

        if model_name == "resnet50" or model_name == "vit_b_16":
            with torch.inference_mode():
                model_history = tl.log_forward_pass(
                    model,
                    mock_input,
                    layers_to_save=None,
                    vis_opt="none",
                    detach_saved_tensors=True,
                    random_seed=42,
                )
        else:
            with torch.inference_mode():
                model_history = tl.log_forward_pass(
                    model,
                    mock_input,
                    layers_to_save=None,
                    vis_opt="none",
                    detach_saved_tensors=True,
                    random_seed=42,
                )

        all_layers = list(model_history.layer_dict_main_keys.keys())

        ungrouped_layers = get_all_layers_ungrouped(model_name, all_layers)

        grouped_layers = group_layers(model_name, ungrouped_layers, all_layers)

        with open(
            os.path.join(saving_dir, model_name + "_all_layers_ungrouped.json"),
            "w",
            encoding="utf-8",
        ) as f:
            json.dump(ungrouped_layers, f, ensure_ascii=False, indent=4)

        with open(
            os.path.join(
                saving_dir, model_name + "_all_layers_grouped_nogroup_split.json"
            ),
            "w",
            encoding="utf-8",
        ) as f:
            json.dump(grouped_layers, f, ensure_ascii=False, indent=4)


if __name__ == "__main__":
    main()
