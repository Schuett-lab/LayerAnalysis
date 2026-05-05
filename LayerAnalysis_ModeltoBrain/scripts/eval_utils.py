import h5py

import numpy as np
import pandas as pd

from numpy.typing import NDArray


def get_from_hdf5(hdf5_filename, target_indices):
    """Gets arbitrary rows from array stored in hdf5, preserving order"""
    # Get original order
    order = np.argsort(target_indices)
    sorted_indices = target_indices[order]

    with h5py.File(hdf5_filename, "r") as input_file:
        features = input_file["activations"]
        tmp_features = features[sorted_indices]

    filter_features = tmp_features[np.argsort(order)]

    return filter_features


def limit_repetitions(data_df: pd.DataFrame, limits: NDArray) -> pd.DataFrame:
    # Make a boolean mask of each column of data_df. The value indicates whether
    # the column is beyond the n-th repetition for its ID present in limits
    cols = pd.Series(data_df.columns)
    limit_dict = {img_id: limits[i] for i, img_id in enumerate(cols.unique())}
    mask = cols.groupby(cols).cumcount() < cols.map(limit_dict)

    data_df = data_df.loc[:, mask.values]


def load_data(
    sub,
    model,
    data_path,
    model_path,
    iterations_path,
    eval_method="bayes",
    image_set="shared1000",
    subsample_type=1000,
    subsample_iter=0,
    reps_method="consistent_reps",
):
    """
    Loads brain activations and model features/covariance matrix. The activations
    contain the desired stimuli and the features contain the same stimuli in the
    same order as in the activations.
    """
    if "allnsd" in image_set:
        activity_fname = f"{data_path}/{sub}_all_activations.pkl"
    elif image_set == "shared1000":
        activity_fname = f"{iterations_path}/{sub}_activations.pkl"

    if eval_method == "bayes":
        model_fname = f"{model_path}/covs-{model}.npy"
    elif eval_method == "freq":
        model_fname = f"{model_path}/feats-{model}.hdf5"

    model_images_fname = f"{model_path}/../{sub}_image_order.npy"  # Which imgs were used to calculate cov in order

    # Load activations and covariance
    rep_imgs = np.load(model_images_fname).astype(np.int64)
    sub_activations = pd.read_pickle(activity_fname)
    print("\nActivations loaded")

    ## Filter activations (exception for shared1000 with 1000 images)
    if image_set == "shared1000" and subsample_type == 1000:
        iter_imgs = np.array(sub_activations.columns.unique())
        filter_activations = sub_activations
        print("Special set shared1000 with 1000 imgs, so no activations to filter")
    else:
        # Which images where included in each random permutation
        images_fname = (
            f"{iterations_path}/{subsample_type}/{sub}_permutations_{reps_method}.npy"
        )
        limits_fname = (
            f"{iterations_path}/{subsample_type}/{sub}_limits_{reps_method}.npy"
        )
        iter_imgs = np.load(images_fname)[subsample_iter]
        limits = np.load(limits_fname)

        # Get only relevant images and limit repetitions if needed
        filter_activations = sub_activations.loc[:, iter_imgs]

        # Shared1000 with 1000 images cannot be filtered ^
        filter_activations = limit_repetitions(filter_activations, limits=limits)
        print(f"Filtered activations for permutation {subsample_iter}")

    # Filter representations (keep only values for the imgs used on this iteration)
    img_id_dict = {img_id: i for i, img_id in enumerate(rep_imgs)}
    target_indices = np.array([img_id_dict[img_id] for img_id in iter_imgs])

    if eval_method == "bayes":
        cov = np.load(model_fname)
        filter_rep = cov[target_indices, :][:, target_indices]
        print("Loaded and subsampled cov matrix")
    elif eval_method == "freq":
        filter_rep = get_from_hdf5(model_fname, target_indices)
        print("\nExtracted relevant features")

    return filter_activations, filter_rep
