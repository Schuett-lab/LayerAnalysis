import os
import pickle

import numpy as np
import pandas as pd

from numpy.typing import NDArray
from scipy.optimize import minimize
from scipy.stats import beta
from typing import Tuple


def parse_nsd_annotations(
    raw_info,
    sub_n,
    n_reps=3,
    cols_to_keep=["cocoId", "shared1000", "nsdId"],
    idx_col="cocoId",
    val_name="trialID",
):
    """
    Parse the NSD raw annotations to find the order of stim presented to each
    participant
    """

    col_group = [f"subject{sub_n}_rep{rep}" for rep in range(n_reps)]

    # Get only data presented to the subject (i.e. any of the "subjectX_repY"
    # are non-zero)
    condition = False
    for col in col_group:
        condition = condition | (raw_info[col] > 0)

    cond_info = raw_info[condition]

    # Expand the repetitions into a single column
    long_info = cond_info.melt(
        id_vars=cols_to_keep, value_vars=col_group, value_name=val_name
    )

    # Sort the value according to the trial ID and change the index
    annotations = long_info.sort_values(val_name).set_index(idx_col)

    return annotations


def clean_voxel_data(sub_data, sub_metadata, sub_annotations, sub_paper_metadata):
    """Clean the metadata from DeepNSD code"""

    # Keep only the voxels used by the original study
    all_voxel_ids = sub_paper_metadata["voxel_id"].values
    ids_to_keep = [  # go from 'SN-X-Y-Z' to '(X,Y,Z)'. Yes, very readable, I know
        f"({','.join(voxel_id.split('-')[1:])})" for voxel_id in all_voxel_ids
    ]
    kept_data = sub_data.loc[ids_to_keep]

    # Get trials for the shared1000 images only
    shared1000_idx = sub_annotations[sub_annotations["shared1000"]].index.unique()
    clean_data = kept_data[shared1000_idx]  # should be (n_voxels, 3000)

    return clean_data, sub_metadata


def sanitize_model_string(model_string, rep_char="-"):
    """
    Substitute characters like `/` for others in order to use the model_string
    in paths
    """
    clear_string = model_string.replace("/", rep_char)
    return clear_string


def load_covs(model_string, data_path, normalized=True):
    """
    Get pre-computed covariances from the DeepDive model string
    """
    clear_string = sanitize_model_string(model_string)

    if normalized:
        suffix = "_norm"
    else:
        suffix = ""

    filename = os.path.join(data_path, f"{clear_string}/covs{suffix}.pkl")

    with open(filename, "rb") as handle:
        cov_data = pickle.load(handle)

    covs = cov_data["covs"]
    covs_meta = cov_data["metadata"]

    return covs, covs_meta


def make_sub_imgpaths(sub, stim_path, data_path, extension="png"):
    """
    Get the list of paths to images seen by one subject in the NSD dataset
    """
    if sub == "common":
        sub_datafile = os.path.join(data_path, "shared1000/subj01_activations.pkl")
    else:
        sub_datafile = os.path.join(data_path, f"{sub}_all_activations.pkl")
    sub_imgs = pd.read_pickle(sub_datafile).columns.unique()
    stim_set = [f"{stim_path}/{img}.{extension}" for img in sub_imgs]

    return stim_set


def get_target_layers(model_name, model_layers):
    if model_name == "resnet50":
        target_layers = []
        for i, layer_name in enumerate(model_layers):
            if "relu" in layer_name and "add" in model_layers[i - 1]:
                target_layers.append(layer_name)

    elif model_name == "vit_b_16":
        target_layers = [layer for layer in model_layers if "layernorm" in layer]
    else:
        raise NotImplementedError(f"Unsupported model {model_name}")

    return target_layers


def neg_loglik(a, x):
    if a <= 0:
        return np.inf
    return -(len(x) * np.log(a) + (a - 1) * np.sum(np.log(x)))


def sample_noise_values(
    noise_var: NDArray,
    total_var: NDArray,
    n_vals: int = 10,
    method: str = "mle",
    return_params: bool = False,
) -> Tuple[NDArray, float, float] | NDArray:
    """
    Obtain noise values to use on the analysis. A beta-distribution is q fitted
    to the participant's SNR and values are sampled from the inverse CDF in
    order to sample more densely where the noise distribution's likelihood is
    higher
    """
    noise_ratio = noise_var / total_var
    # Estimate parameters for beta distribution from mean and variance
    if method == "derive":
        mu = noise_ratio.mean()
        var = noise_ratio.var()
        a = ((1 - mu) / var - 1 / mu) * mu**2
        b = a * (1 / mu - 1)
    # Fix b=1 and estimate a via maximum likelihood estimation
    elif method == "mle":
        optimizer = minimize(
            neg_loglik, x0=np.array([1.0]), args=(noise_ratio,), bounds=[(1e-6, None)]
        )
        a = optimizer.x[0]
        b = 1.0
    else:
        raise NotImplementedError(f"Invalid method {method}")

    # Sample from the CDF and obtain the corresponding values in the X-axis
    n_bins = 2 * n_vals
    y_vals = np.linspace(1 / n_bins, (n_bins - 1) / n_bins, n_vals)
    noise_vals = beta.ppf(y_vals, a, b)

    if return_params:
        return noise_vals, a, b
    else:
        return noise_vals


def remove_nan_voxels(voxel_data, voxel_axis=0):
    """Return voxel data without the voxels that contain nan values"""
    nan_idxs = np.argwhere(np.isnan(voxel_data))  # Gives 2-element tuples
    nan_voxels = np.unique(nan_idxs[:, voxel_axis])  # Unique voxel idxs containing nan
    print(f"Found {len(nan_voxels)} voxels containing NaN values")

    return np.delete(voxel_data, nan_voxels, axis=voxel_axis)
