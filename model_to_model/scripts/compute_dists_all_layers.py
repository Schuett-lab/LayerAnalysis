from BayesCompare.distances import simplify_string
from EvaluateBayesComp.system_dirs import get_dirs
from BayesCompare.distances import DISTANCES
import os, h5py, argparse, random
import BayesCompare as bc
import numpy as np

DIRS = get_dirs()

NUM_IMS = 1000
IMS_SEEDS = 648546621
NOISE_BS = [100]
MEASURES = ["jsd", "cka"]
SHARED_BY_MODEL = {
    "resnet50": {
        "model_name": "resnet50",
        "covs_filename": "covs_resnet50_all_layers",
    },
    "vit_b_16": {
        "model_name": "vit_b_16",
        "covs_filename": "covs_vit_b_16_all_layers",
    },
    "swin_t": {
        "model_name": "swin_t",
        "covs_filename": "covs_swin_t_all_layers",
    },
    "swin_v2_s": {
        "model_name": "swin_v2_s",
        "covs_filename": "covs_swin_v2_s_all_layers",
    },
    "convnext_tiny": {
        "model_name": "convnext_tiny",
        "covs_filename": "covs_convnext_tiny_all_layers",
    },
    "efficientnet_v2_s": {
        "model_name": "efficientnet_v2_s",
        "covs_filename": "covs_efficientnet_v2_s_all_layers",
    },
    "convnext_tiny_modified": {
        "model_name": "convnext_tiny_modified",
        "covs_filename": "covs_convnext_tiny_modified_all_layers",
    },
}


def create_config(model_name):

    all_dicts = []

    for measure in MEASURES:

        if measure in DISTANCES["ours"]:

            for noise_b in NOISE_BS:
                config_dict = {}
                config_dict = SHARED_BY_MODEL[model_name].copy()
                config_dict["noise_bs"] = [noise_b]
                config_dict["measure"] = [measure]
                config_dict["ims_seed"] = IMS_SEEDS
                config_dict["num_ims"] = NUM_IMS

                all_dicts.append(config_dict)

        elif measure in DISTANCES["others"]:
            config_dict = {}
            config_dict = SHARED_BY_MODEL[model_name].copy()
            config_dict["measure"] = [measure]
            config_dict["ims_seed"] = IMS_SEEDS
            config_dict["num_ims"] = NUM_IMS

            all_dicts.append(config_dict)

    return all_dicts


def comp_dist(config):

    measure_name = simplify_string(config["measure"][0])

    if measure_name in DISTANCES["ours"]:

        covs_dir = os.path.join(DIRS["covs_path"], config["model_name"])

        cov_full_filename = os.path.join(
            covs_dir,
            config["covs_filename"]
            + "_imseed_"
            + str(config["ims_seed"])
            + "_N_"
            + str(config["num_ims"])
            + "_bval_"
            + str(config["noise_bs"][0])
            + ".pkl",
        )

        if not os.path.exists(cov_full_filename):
            raise FileNotFoundError(f"File not found: {cov_full_filename}")

        try:
            print(f"Now computing {measure_name} for the cov file: {cov_full_filename}")

            bc.measure_dist_parallel(
                covs_dir=cov_full_filename,
                output_dir=os.path.join(
                    DIRS["dist_path"], "dists", config["model_name"]
                ),
                meas_name=config["measure"],
                normalize=False,
                samples_jsd_tvd=10000,
                generator=np.random.Generator(np.random.SFC64(100)),
            )

        except (OSError, BlockingIOError) as e:
            print("Distance is used by another job.")

    elif measure_name in DISTANCES["others"]:

        covs_dir = os.path.join(DIRS["covs_path"], config["model_name"])

        cov_full_filename = os.path.join(
            covs_dir,
            config["covs_filename"]
            + "_imseed_"
            + str(config["ims_seed"])
            + "_N_"
            + str(config["num_ims"])
            + ".pkl",
        )

        if not os.path.exists(cov_full_filename):
            raise FileNotFoundError(f"File not found: {cov_full_filename}")

        try:

            print(f"Now computing {measure_name} for the cov file: {cov_full_filename}")

            if measure_name != "procrustes" and measure_name != "nbs":
                bc.measure_dist_parallel(
                    covs_dir=cov_full_filename,
                    output_dir=os.path.join(
                        DIRS["dist_path"], "dists", config["model_name"]
                    ),
                    meas_name=config["measure"],
                    normalize=True,  # because these cov matrices used for "others" are neither normalized nor noise added, they should be normalized for the "other" distances, but no noise is added
                    lmbd=0.01,
                    k=10,
                )
            elif measure_name == "procrustes" or measure_name == "nbs":
                bc.measure_dist_parallel(
                    covs_dir=cov_full_filename,
                    output_dir=os.path.join(
                        DIRS["dist_path"], "dists", config["model_name"]
                    ),
                    meas_name=config["measure"],
                    normalize=False,  # for procrustes and nbs, we need the covariance matrices to be unnormalized and no noise added!!
                )

        except (OSError, BlockingIOError) as e:
            print("Distance is used by another job.")


def check_work_done(job_config):

    measure_name = simplify_string(job_config["measure"][0])

    if measure_name in DISTANCES["ours"]:
        hdf_filename = os.path.join(
            DIRS["dist_path"],
            "dists",
            job_config["model_name"],
            "dist_"
            + job_config["covs_filename"]
            + "_imseed_"
            + str(job_config["ims_seed"])
            + "_N_"
            + str(job_config["num_ims"])
            + "_bval_"
            + str(job_config["noise_bs"][0])
            + "_"
            + measure_name
            + ".hdf5",
        )

        if os.path.exists(hdf_filename):

            print(f"File already exists: {hdf_filename}")

            try:
                with h5py.File(hdf_filename, "r") as f:

                    dist = f["dist"][...]

                    tril_idx = np.tril_indices(dist.shape[0], k=-1)
                    nan_mask = np.isnan(dist[tril_idx])
                    indices = [
                        [int(i), int(j)]
                        for i, j in zip(tril_idx[0][nan_mask], tril_idx[1][nan_mask])
                    ]

                if len(indices) == 0:
                    print(f"Distance {job_config["measure"][0]} already calculated.")
                    return False
                elif len(indices) > 0:
                    print(
                        f"This distance {job_config["measure"][0]} is not fully computed. Continuing computation."
                    )
                    return True

            except (OSError, BlockingIOError) as e:
                print("Distance is used by another job.")
                return False
        else:
            return True

    elif measure_name in DISTANCES["others"]:
        hdf_filename = os.path.join(
            DIRS["dist_path"],
            "dists",
            job_config["model_name"],
            "dist_"
            + job_config["covs_filename"]
            + "_imseed_"
            + str(job_config["ims_seed"])
            + "_N_"
            + str(job_config["num_ims"])
            + "_"
            + measure_name
            + ".hdf5",
        )

        if os.path.exists(hdf_filename):

            try:
                with h5py.File(hdf_filename, "r") as f:

                    dist = f["dist"][...]

                    tril_idx = np.tril_indices(dist.shape[0], k=-1)
                    nan_mask = np.isnan(dist[tril_idx])
                    indices = [
                        [int(i), int(j)]
                        for i, j in zip(tril_idx[0][nan_mask], tril_idx[1][nan_mask])
                    ]

                if len(indices) == 0:
                    print(f"Distance {job_config["measure"][0]} already calculated.")
                    return False
                elif len(indices) > 0:
                    print(
                        f"This distance {job_config["measure"][0]} is not fully computed. Continuing computation."
                    )
                    return True

            except (OSError, BlockingIOError) as e:
                print("Distance is used by another job.")
                return False
        else:
            return True


def main(model_name):

    all_job_configs = create_config(model_name)
    # random.shuffle(all_job_configs)

    # iterate through all the jobs
    for job_config in all_job_configs:

        if check_work_done(job_config):
            if simplify_string(job_config["measure"][0]) in DISTANCES["ours"]:
                print(
                    f"Calculating {job_config["measure"][0]} distance for model {job_config["model_name"]} for noise level: {str(job_config["noise_bs"][0])}"
                )
                comp_dist(job_config)
            elif simplify_string(job_config["measure"][0]) in DISTANCES["others"]:
                print(
                    f"Calculating {job_config["measure"][0]} distance for model {job_config["model_name"]}"
                )
                comp_dist(job_config)

        else:
            continue


if __name__ == "__main__":

    parser = argparse.ArgumentParser()
    parser.add_argument(
        "--model_name",
        type=str,
        required=True,
        help="Model name to calculated the distances for",
    )
    args = parser.parse_args()

    main(args.model_name)
