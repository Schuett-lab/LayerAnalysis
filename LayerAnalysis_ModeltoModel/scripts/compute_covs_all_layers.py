from .get_models import get_models, get_model_weights
import os, re, PIL, json, tqdm, pickle, argparse
from EvaluateBayesComp.system_dirs import get_dirs
import BayesCompare as bc
from pathlib import Path
import numpy as np
import torch

DIRS = get_dirs()

NUM_IMS = 1000
IMS_SEEDS = 648546621
NOISE_BS = [100]
SHARED_BY_MODEL = {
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
        "wanted_layers_dir": "resnet50_all_layers_ungrouped.json",
        "covs_filename": "covs_resnet50_all_layers",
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
        "wanted_layers_dir": "vit_b_16_all_layers_ungrouped.json",
        "covs_filename": "covs_vit_b_16_all_layers",
    },
}


def create_config(model_name):

    config_dict = {}
    config_dict = SHARED_BY_MODEL[model_name].copy()
    config_dict["ims_seed"] = IMS_SEEDS
    config_dict["num_ims"] = NUM_IMS
    config_dict["noise_bs"] = NOISE_BS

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


def get_covs_from_models(models_list, input_ims, im_seed, model_args):

    with open(
        os.path.join(DIRS["all_layers_config_path"], model_args["wanted_layers_dir"]),
        "r",
        encoding="utf-8",
    ) as f:
        wanted_layers = json.load(f)

    wanted_layer_names = list(wanted_layers.keys())

    models_covs_list = []

    # For each model, get the cov_dict for all wanted layers and collect them into the models_covs_list
    for model in tqdm.tqdm(models_list, desc="Models", position=1):

        cov_dict = bc.cov_extractor(model, wanted_layer_names, input_ims)
        models_covs_list.append(cov_dict)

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
        pickle.dump(models_covs_list, f, protocol=pickle.HIGHEST_PROTOCOL)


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


def compute_covs(job_config):

    ims, ims_seed = load_ims(job_config)
    models_list = get_models(job_config["model_name"], pretrain_flag="all")

    get_covs_from_models(models_list, ims, ims_seed, job_config)
    normalize_covs(job_config, ims_seed)


def main(model_name):

    job_config = create_config(model_name)
    if check_work_done(job_config):

        print(
            f"Getting the covariances for for model {job_config["model_name"]} for noise levels: {str(job_config["noise_bs"])}"
        )
        compute_covs(job_config)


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
