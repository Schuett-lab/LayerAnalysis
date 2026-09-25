import os, re, PIL, json, tqdm, pickle, warnings, argparse
from .get_models import get_models, get_model_weights
from EvaluateBayesComp.system_dirs import get_dirs
import BayesCompare as bc
from pathlib import Path
import torchlens as tl
import numpy as np
import torch

DIRS = get_dirs()

NUM_IMS = 1000
IMS_SEEDS = 648546621
NOISE_BS = [100]
IMS_BATCH_SIZE = 100
SHARED_BY_MODEL = {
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
        "wanted_layers_dir": "swin_t_all_layers_ungrouped.json",
        "covs_filename": "covs_swin_t_all_layers",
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
        "wanted_layers_dir": "swin_v2_s_all_layers_ungrouped.json",
        "covs_filename": "covs_swin_v2_s_all_layers",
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
        "wanted_layers_dir": "convnext_tiny_all_layers_ungrouped.json",
        "covs_filename": "covs_convnext_tiny_all_layers",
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
        "wanted_layers_dir": "convnext_tiny_modified_all_layers_ungrouped.json",
        "covs_filename": "covs_convnext_tiny_modified_all_layers",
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
        "wanted_layers_dir": "efficientnet_v2_s_all_layers_ungrouped.json",
        "covs_filename": "covs_efficientnet_v2_s_all_layers",
    },
}


def create_config(model_name):

    config_dict = {}
    config_dict = SHARED_BY_MODEL[str(model_name)].copy()
    config_dict["ims_seed"] = IMS_SEEDS
    config_dict["num_ims"] = NUM_IMS
    config_dict["noise_bs"] = NOISE_BS
    config_dict["im_batch_size"] = IMS_BATCH_SIZE

    return config_dict


def check_work_done(job_config):

    output_dir = os.path.join(DIRS["covs_path"], job_config["model_name"])

    cov_full_filename = os.path.join(
        output_dir,
        "",
        job_config["covs_filename"]
        + "_imseed_"
        + str(job_config["ims_seed"])
        + "_N_"
        + str(job_config["num_ims"])
        + ".pkl",
    )

    if os.path.exists(cov_full_filename):
        print(f"Covariance file at {cov_full_filename} already exists.")
        return False
    else:
        print(f"Now computing the covariance for {cov_full_filename}.")
        return True


def get_seed_from_filename(filename):

    pattern = re.compile(r"image_filenames_seed_(\d+)_N_\d+\.txt$")
    m = pattern.match(filename)
    if m:
        seed = int(m.group(1))
        return seed
    else:
        raise ValueError(f"Invalid filename format: {filename}")


def save_im_filenames(selected_files, seed, N, im_folder):

    output_txt_filename = "image_filenames_seed_" + str(seed) + "_N_" + str(N) + ".txt"
    output_txt_path = os.path.join(im_folder, "im_filename_files", output_txt_filename)

    if Path(output_txt_path).exists():
        print(f"{output_txt_path} already exists")

    else:
        print(f"Image filename list is saved at {output_txt_path}")
        with open(output_txt_path, "w") as f:
            for name in selected_files:
                f.write(name + "\n")


def load_ims(model_args):

    ims_filename_file = model_args.get("ims_filename_file", None)
    im_folder = os.path.join(DIRS["input_images"])
    N = model_args["num_ims"]

    if ims_filename_file == None:

        seed = model_args.get(
            "ims_seed", np.random.SeedSequence().generate_state(1, dtype=np.uint32)[0]
        )

        print(f"Seed for the images is {seed}")

        rng = np.random.default_rng(seed)
        all_file_names = os.listdir(im_folder + "/mscoco/")
        selected_files = rng.choice(all_file_names, size=N, replace=False)

        save_im_filenames(selected_files, seed, N, im_folder)

    else:

        with open(os.path.join(im_folder, "im_filename_files", ims_filename_file)) as f:
            selected_files = [line.strip() for line in f]

        seed = get_seed_from_filename(ims_filename_file)

    ims = [
        PIL.Image.open(os.path.join(im_folder, "mscoco", f_name))
        for f_name in selected_files
    ]

    weights = get_model_weights(model_args["model_weights_name"])
    transforms = weights.transforms()
    transformed_ims = [transforms(im.convert("RGB")) for im in ims]
    act_ims = torch.stack(transformed_ims)

    return act_ims, seed


def cov_computer(activations, N=None):

    if torch.is_tensor(list(activations.values())[0]):
        module = torch
    elif isinstance(list(activations.values())[0], np.ndarray):
        module = np
    else:
        raise NotImplementedError(
            "Activations must be either a torch tensor or a numpy array."
        )

    covs = {}

    for layer_name, layer_acts in activations.items():
        layer_cov = module.matmul(layer_acts, layer_acts.T)
        covs[layer_name] = layer_cov

    return covs


def get_covs_from_acts_models(models_list, input_ims, im_seed, model_args):

    with open(
        os.path.join(DIRS["all_layers_config_path"], model_args["wanted_layers_dir"]),
        "r",
        encoding="utf-8",
    ) as f:
        wanted_layers = json.load(f)

    wanted_layer_names = list(wanted_layers.keys())
    wanted_layer_indices = list(wanted_layers.values())

    all_covs = []

    for model in tqdm.tqdm(models_list, desc="Models", position=1):

        model_activations = {}
        batch_activations = None

        for batch in tqdm.tqdm(
            torch.split(input_ims, model_args["im_batch_size"]),
            desc="Batches",
            position=2,
        ):

            new_batch = []

            with torch.inference_mode():

                model_history = tl.log_forward_pass(
                    model,
                    batch,
                    layers_to_save="all",
                    vis_opt="none",
                    detach_saved_tensors=True,
                    random_seed=42,
                )

            all_layers = list(model_history.layer_dict_main_keys.keys())

            for k, idx in enumerate(wanted_layer_indices):
                if all_layers[idx] == wanted_layer_names[k]:
                    activations = model_history[idx].tensor_contents
                    new_batch.append(
                        torch.reshape(activations, [activations.shape[0], -1])
                    )
                else:
                    warnings.warn(
                        f"At index {idx} the wanted layer name {wanted_layer_names[k]} and layer name {all_layers[idx]} do not match!"
                    )
            if batch_activations is None:
                batch_activations = new_batch
            else:
                batch_activations = [
                    torch.cat((old, new), dim=0)
                    for old, new in zip(batch_activations, new_batch)
                ]

        model_activations = dict(zip(wanted_layer_names, batch_activations))
        model_activations = {k: v.detach().cpu() for k, v in model_activations.items()}
        model_covs = cov_computer(model_activations)

        all_covs.append(model_covs)

    # Save the models_covs_list which have all the wanted activations for all models
    cov_full_filename = (
        model_args["covs_filename"]
        + "_imseed_"
        + str(im_seed)
        + "_N_"
        + str(model_args["num_ims"])
        + ".pkl"
    )

    cov_dir = os.path.join(
        DIRS["covs_path"], model_args["model_name"], cov_full_filename
    )

    Path(cov_dir).parent.mkdir(parents=True, exist_ok=True)

    print(f"Covariance filename is {cov_full_filename}")

    with open(cov_dir, "wb") as f:
        pickle.dump(all_covs, f, protocol=pickle.HIGHEST_PROTOCOL)


def normalize_covs(model_args, im_seed):

    cov_full_filename = (
        model_args["covs_filename"]
        + "_imseed_"
        + str(im_seed)
        + "_N_"
        + str(model_args["num_ims"])
    )

    with open(
        os.path.join(
            DIRS["covs_path"],
            model_args["model_name"],
            cov_full_filename + ".pkl",
        ),
        "rb",
    ) as f:
        covs_dicts_list = pickle.load(f)

    covs = []

    for cov_dict in covs_dicts_list:
        covs.append(list(cov_dict.values()))

    covs = np.stack(covs)
    covs = covs.reshape(covs.shape[0] * covs.shape[1], covs.shape[2], covs.shape[3])

    for noise_b in tqdm.tqdm(
        model_args["noise_bs"], desc="Noise_Levels - Normalize Covs", position=1
    ):

        normed_cov_full_filename = cov_full_filename + "_bval_" + str(noise_b) + ".pkl"
        file_path = os.path.join(
            DIRS["covs_path"],
            model_args["model_name"],
            normed_cov_full_filename,
        )

        if Path(file_path).exists():
            print(f"File at {file_path} already exists.")

        else:
            b = 1 / noise_b
            noise_level = model_args["num_ims"] * b / (1 + (model_args["num_ims"] * b))
            print(
                f"Normalized covariance file {normed_cov_full_filename} has the noise level = {noise_level}"
            )
            normalized_covs = bc.cov_utils.cov_trace_norm_sigma_N(
                covs, noise_var=noise_level
            )

            with open(file_path, "wb") as pkl_file:
                pickle.dump(normalized_covs, pkl_file)


def compute_covs_from_acts(job_config):

    ims, ims_seed = load_ims(job_config)
    models_list = get_models(job_config["model_name"], pretrain_flag="all")

    get_covs_from_acts_models(models_list, ims, ims_seed, job_config)
    normalize_covs(job_config, ims_seed)


def main(model_name):

    job_config = create_config(model_name)
    if check_work_done(job_config):
        print(
            f"Getting the covariances for for model {job_config["model_name"]} for noise levels: {str(job_config["noise_bs"])}"
        )
        compute_covs_from_acts(job_config)


if __name__ == "__main__":

    parser = argparse.ArgumentParser()
    parser.add_argument(
        "--model_name",
        type=str,
        required=True,
        help="Model name to get the covariances for",
    )
    args = parser.parse_args()

    main(args.model_name)
