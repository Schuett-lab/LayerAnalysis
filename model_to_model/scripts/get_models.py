import os
import torch
import torchvision
from EvaluateBayesComp.system_dirs import get_dirs
from modified_convnext import get_modified_convnext_tiny

DIRS = get_dirs()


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

    return model.eval()


def get_model_weights(model_weights_name):
    """
    Gets the pre-trained model weights. This weights instance can be used
    both for loading the pretrained weights as well as transforms for the input images.

    Parameters
    ----------
    model_weights_name (str): Model weights name as used for the PyTorch Vision Models.

    Returns
    -------
    weighs (torchvision.models._api.WeightsEnum): Pretrained torchvision model weights (e.g., ResNet, EfficientNet,
        Swin-T, ViT).
    """

    if model_weights_name == "ResNet50_IMAGENET1K_V1":
        weights = torchvision.models.ResNet50_Weights.IMAGENET1K_V1

    elif model_weights_name == "ResNet50_IMAGENET1K_V2":
        weights = torchvision.models.ResNet50_Weights.IMAGENET1K_V2

    elif model_weights_name == "ViT_B_16_IMAGENET1K_V1":
        weights = torchvision.models.ViT_B_16_Weights.IMAGENET1K_V1

    elif model_weights_name == "Swin_T_IMAGENET1K_V1":
        weights = torchvision.models.Swin_T_Weights.IMAGENET1K_V1

    elif model_weights_name == "Swin_V2_S_IMAGENET1K_V1":
        weights = torchvision.models.Swin_V2_S_Weights.IMAGENET1K_V1

    elif model_weights_name == "ConvNeXt_Tiny_IMAGENET1K_V1":
        weights = torchvision.models.ConvNeXt_Tiny_Weights.IMAGENET1K_V1

    elif model_weights_name == "EfficientNet_V2_S_IMAGENET1K_V1":
        weights = torchvision.models.EfficientNet_V2_S_Weights.IMAGENET1K_V1

    return weights


def load_models(
    model_name,
    model_weights_name,
    pretrain_flag,
    checkpoint_dirs=None,
    model_seeds=None,
):
    """
    Loads the pretrained models (both self-trained and PyTorch pretrained).

    Parameters
    ----------
    model_name (str): Name of the model. Should one from this list: ["resnet50", "vit_b_16", "swin_t", "swin_v2_s", "convnext_tiny", "efficientnet_v2_s"]
    model_weights_name (str): Model weights name required for loading the weights. Eg. "EfficientNet_V2_S_IMAGENET1K_V1"
    pretrain_bool (str): an indicator of which models to load: ["self-trained", "pytorch-trained", "all"]
    checkpoint_dirs Optional(list[str]): Directories of the self-trained model checkpoints
    model_seeds Optional(list[str]): List of strings for self-trained model seeds

    *Note:* The order of the checkpoint_dirs and model seeds should match.

    Returns
    -------
    models (list[nn.Module]): A list containing the loaded models in order.
    """

    if torch.cuda.is_available():
        device = "cuda"
    else:
        device = "cpu"

    print(f"Device is set as {device}")
    models = []

    if pretrain_flag == "all" or pretrain_flag == "self-trained":
        for i, model_filename in enumerate(checkpoint_dirs):
            model_dir = os.path.join(
                DIRS["checkpoint_main_path"],
                model_name,
                "checkpoints",
                "seed_" + model_seeds[i],
                model_filename,
            )
            models.append(load_trained_model(model_name, model_dir, device))

        if pretrain_flag == "all":
            weights = get_model_weights(model_weights_name)
            models.append(
                torchvision.models.get_model(model_name, weights=weights)
                .to(torch.device(device))
                .eval()
            )

    elif pretrain_flag == "pytorch-trained":
        weights = get_model_weights(model_weights_name)
        models.append(
            torchvision.models.get_model(model_name, weights=weights)
            .to(torch.device(device))
            .eval()
        )

    else:
        raise NotImplementedError(f"Invalid pretrain_flag argument {pretrain_flag}!")

    return models


ALL_MODELS_DICT = {
    "resnet50": {
        "checkpoint_dirs": [
            "snapshot_ep99_seed128_iter7.pth",
            "snapshot_ep99_seed333_iter8.pth",
            "snapshot_ep200_seed122_iter6.pth",
            "snapshot_ep200_seed400_iter4.pth",
        ],
        "model_name": "resnet50",
        "seeds": ["128", "333", "122", "400"],
        "model_weights_name": "ResNet50_IMAGENET1K_V1",
    },
    "vit_b_16": {
        "checkpoint_dirs": [
            "snapshot_ep199_seed111_iter4.pth",
            "snapshot_ep199_seed222_iter6.pth",
            "snapshot_ep200_seed888_iter4.pth",
            "snapshot_ep200_seed999_iter4.pth",
        ],
        "model_name": "vit_b_16",
        "seeds": ["111", "222", "888", "999"],
        "model_weights_name": "ViT_B_16_IMAGENET1K_V1",
    },
    "swin_t": {
        "checkpoint_dirs": [
            "snapshot_ep294_seed890_iter1.pth",
            "snapshot_ep293_seed789_iter1.pth",
            "snapshot_ep300_seed741_iter1.pth",
            "snapshot_ep299_seed963_iter1.pth",
        ],
        "model_name": "swin_t",
        "seeds": ["890", "789", "741", "963"],
        "model_weights_name": "Swin_T_IMAGENET1K_V1",
    },
    "swin_v2_s": {
        "checkpoint_dirs": [
            "snapshot_ep294_seed777_iter3.pth",
            "snapshot_ep300_seed888_iter2.pth",
            "snapshot_ep290_seed999_iter2.pth",
            "snapshot_ep297_seed963_iter2.pth",
        ],
        "model_name": "swin_v2_s",
        "seeds": ["777", "888", "999", "963"],
        "model_weights_name": "Swin_V2_S_IMAGENET1K_V1",
    },
    "convnext_tiny": {
        "checkpoint_dirs": [
            "snapshot_ep577_seed555_iter3.pth",
            "snapshot_ep297_seed600_iter2.pth",
            "snapshot_ep288_seed700_iter2.pth",
            "snapshot_ep293_seed800_iter2.pth",
        ],
        "model_name": "convnext_tiny",
        "seeds": ["555", "600", "700", "800"],
        "model_weights_name": "ConvNeXt_Tiny_IMAGENET1K_V1",
    },
    "efficientnet_v2_s": {
        "checkpoint_dirs": [
            "snapshot_ep341_seed800_iter3.pth",
            "snapshot_ep350_seed900_iter3.pth",
            "snapshot_ep346_seed888_iter3.pth",
            "snapshot_ep345_seed999_iter2.pth",
        ],
        "model_name": "efficientnet_v2_s",
        "seeds": ["800", "900", "888", "999"],
        "model_weights_name": "EfficientNet_V2_S_IMAGENET1K_V1",
    },
    "alexnet": {
        "checkpoint_dirs": [
            "snapshot_ep90_seed100_iter1.pth",
            "snapshot_ep90_seed200_iter1.pth",
            "snapshot_ep90_seed300_iter1.pth",
            "snapshot_ep90_seed400_iter1.pth",
        ],
        "model_name": "alexnet",
        "seeds": ["100", "200", "300", "400"],
        "model_weights_name": "AlexNet_IMAGENET1K_V1",
    },
    "convnext_tiny_modified": {
        "checkpoint_dirs": [
            "snapshot_ep555_seed555_iter2.pth",
            "snapshot_ep269_seed600_iter2.pth",
            "snapshot_ep289_seed700_iter2.pth",
            "snapshot_ep300_seed800_iter1.pth",
        ],
        "model_name": "convnext_tiny_modified",
        "seeds": ["555", "600", "700", "800"],
        "model_weights_name": "ConvNeXt_Tiny_IMAGENET1K_V1",
    },
}


def get_models(model_name, pretrain_flag):

    all_models = load_models(
        model_name=model_name,
        model_weights_name=ALL_MODELS_DICT[model_name]["model_weights_name"],
        pretrain_flag=pretrain_flag,
        checkpoint_dirs=ALL_MODELS_DICT[model_name]["checkpoint_dirs"],
        model_seeds=ALL_MODELS_DICT[model_name]["seeds"],
    )

    return all_models
