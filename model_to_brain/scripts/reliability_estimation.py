import os

import numpy as np
import pandas as pd

from itertools import groupby
from joblib import Parallel, delayed


def _check_consistent_repetitions(stim_list):
    """Check if all elements of the list are repeated the same number of times"""

    counts = np.array([len(list(group)) for _, group in groupby(stim_list)])
    constant = (counts[0] == counts).all()
    return constant, counts


def noise_estimation(data, split_param):
    """
    Estimate the variance of each voxel attributed to the noise. Expressed as
    the mean of the variances of each image across their repetitions.
    """
    # Divides array into sub_arrays for each stim
    split_data = np.split(data, split_param)

    # Differences with the mean (images with 1 repetition do not contribute)
    diff = np.concatenate(
        [split - np.mean(split) for split in split_data if len(split) > 1]
    )

    # Outer sum and division by total reps
    sum_of_reps = len(data) - len(split_data)  # n_trials - n_imgs
    sigma_noise = np.sum(np.dot(diff, diff)) / sum_of_reps

    return sigma_noise


def voxel_reliability(voxel_data, stim_list, n_jobs=-1):
    """
    Calculate voxel reliability by estimating noise variance across repetitions
    of the same stimuli.

    Note: This function assumes that the elements of stim_list are grouped by
    stimulus (i.e. all occurrences of the same stimulus are consecutive)

    Parameters
    ----------

    voxel_data: NDArray, shape (n_voxels, n_stim)
        The data array, with each row representing the activation profile of
        a single voxel and each colum representing the activation patterns of
        a single presentation of stimuli

    stim_list: NDArray, shape (n_stim,)
        Array containing the stim_id of each column of voxel_data

    Returns
    -------

    reliability: np.array, shape (n_voxels,)
        Reliability score for each voxel

    sigma_noise: np.array, shape (n_voxels,)
        Estimated noise variance for each voxel

    sigma_tot: np.array, shape (n_voxels,)
        Total estimated variance for each voxel

    """

    consistent_reps, counts = _check_consistent_repetitions(stim_list)
    if consistent_reps:
        split_param = counts.shape[0]
    else:
        split_param = np.cumsum(counts)[:-1]
    sigma_noise = Parallel(n_jobs=n_jobs, verbose=10)(
        delayed(noise_estimation)(voxel, split_param) for voxel in voxel_data
    )
    sigma_noise = np.array(sigma_noise)

    sigma_tot = np.var(voxel_data, ddof=1, axis=1)
    reliability = 1 - (sigma_noise / sigma_tot)

    return reliability, sigma_noise, sigma_tot


if __name__ == "__main__":
    # Paths
    NSD_PATH = os.environ["NSD_PATH"]
    BASE_PATH = os.environ["BASE_PATH"]
    DATA_PATH = os.environ["DATA_PATH"]
    PAPER_PATH = os.path.join(BASE_PATH, "gitrepos/external/DeepNSD")
    SAVE_DIR = os.path.join(DATA_PATH, "bayes-compare/nsd_data")
    paper_data_path = os.path.join(PAPER_PATH, "publication/source_data")

    # Variables
    space = "func1pt8mm"
    roi_group = "nsdgeneral"
    file_extension = "clean_brain_data.pkl"
    sub_list = ["subj01", "subj02", "subj05", "subj07"]
    voxel_set = "deepnsd"
    img_subset = "shared1000_all"
    data_path = f"{SAVE_DIR}/voxel_sets/{voxel_set}/{img_subset}"

    for sub in sub_list:
        # Load file
        filename = f"{data_path}/{sub}_activations.pkl"
        sub_data = pd.read_pickle(os.path.join(SAVE_DIR, filename))

        # Reliability estimation
        voxel_data = sub_data.values
        stim_list = sub_data.columns.values
        sub_reliability, sub_noise_var, sub_total_var = voxel_reliability(
            voxel_data, stim_list
        )

        # Convert to dataframe and save (keep voxel_id as index)
        reliability_df = pd.DataFrame(
            {
                "reliability": sub_reliability,
                "sigma_e": sub_noise_var,
                "sigma_tot": sub_total_var,
            }
        )

        save_filename = f"{sub}_reliability.pkl"
        reliability_df.to_pickle(os.path.join(data_path, save_filename))
