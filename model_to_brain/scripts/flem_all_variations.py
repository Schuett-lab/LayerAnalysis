import argparse
import os

import numpy as np
import pandas as pd

from dotenv import load_dotenv
from sklearn.decomposition import PCA
from sklearn.linear_model import RidgeCV
from sklearn.model_selection import KFold
from sklearn.preprocessing import StandardScaler
from sklearn.random_projection import SparseRandomProjection

from eval_utils import load_data


def freq_lem(
    X, y, dim_reduction="SRP", frac_ridge=False, return_estimator=False, random_state=42
):
    """
    Fit frequentist linearizing encoding model and predict on all available
    images. Images are split into 5 consecutive folds. In each fold, 20%
    of the images are used as test and the remaining is used as train. Each
    image is used as test exactly once.

    The inner validation is handled through RidgeCV, which optimizes the Ridge
    regularization parameter for every voxel.
    """
    # Outer split: Use 20% of the data for testing. Use each image once
    kf = KFold(n_splits=5)
    preds_list = []
    est_list = []
    for i, (train_idx, test_idx) in enumerate(kf.split(X)):
        print(f"\nStarted fold {i + 1}")
        X_train, y_train = X[train_idx], y[train_idx]
        X_test, _ = X[test_idx], y[test_idx]

        # Dimensionality reduction and scaling
        if dim_reduction == "PCA":
            dim_scaler = PCA(
                n_components=0.99, svd_solver="full", random_state=random_state
            )
        elif dim_reduction == "SRP":
            dim_scaler = SparseRandomProjection(random_state=random_state)
        else:
            raise NotImplementedError(f"Invalid dim_reduction value {dim_reduction}")

        try:
            X_train = dim_scaler.fit_transform(X_train)
            X_test = dim_scaler.transform(X_test)
            print("Dimensionality reduction applied to model features")
        except ValueError:  # SRP error if the array has few features
            print("SRP would produce more features than already present")
            print("No dimensionality reduction applied")

        scaler = StandardScaler()
        X_train = scaler.fit_transform(X_train)
        X_test = scaler.transform(X_test)
        print("Scaled train and test input data")

        # Inner split: grid search for Ridge regularization
        if frac_ridge:
            est = FracRidgeRegressorCV(cv=5)
        else:
            est = RidgeCV(alphas=np.logspace(-8, 10, 100), alpha_per_target=True)
        est.fit(X_train, y_train)
        y_pred = est.predict(X_test)
        preds_list.append(y_pred)
        est_list.append(est)
        print("Predictions added to general pred array")

    # Concatenate all predictions
    all_preds = np.concatenate(preds_list)

    if return_estimator:
        return all_preds, est_list
    else:
        return all_preds


if __name__ == "__main__":
    # Argument parser
    parser = argparse.ArgumentParser(
        description="Evaluate evidence using a file for analysis variations"
    )
    parser.add_argument("--file", "-f", required=True, type=str)
    args = parser.parse_args()
    analysis_file = args.file

    # Paths to everything relevant here
    load_dotenv("env_variables.sh")
    DATA_PATH = os.environ["DATA_PATH"]
    project_path = os.path.join(DATA_PATH, "bayes-compare/nsd_data")

    # Open the file with all analysis variations and shuffle the lines
    variations_df = pd.read_csv(f"{project_path}/{analysis_file}.csv")
    random_variations = variations_df.sample(frac=1)

    for variation in random_variations.values:
        # Unpack the analysis variables
        (
            sub,
            voxel_set,
            image_set,
            model,
            subsample_type,
            subsample_iter,
            _,
            reps_method,
        ) = variation

        # Create necessary paths
        data_path = os.path.join(project_path, f"voxel_sets/{voxel_set}")
        model_name = "-".join(model.split("-")[:2])
        model_sub_folder = "common"

        model_path = os.path.join(
            project_path, f"models/{model_sub_folder}/{model_name}"
        )

        iterations_path = os.path.join(data_path, image_set)
        if not os.path.exists(iterations_path):
            os.makedirs(iterations_path)

        results_path = os.path.join(
            iterations_path,
            f"flem_results/{subsample_type}/{sub}/{reps_method}/{model_name}",
        )
        if not os.path.exists(results_path):
            os.makedirs(results_path)

        output_filename = os.path.join(
            results_path,
            f"flem_{model}_iter{subsample_iter}.npy",
        )

        # Skip iteration if it already exists
        if os.path.isfile(output_filename):
            print(f"\nIteration with output file {output_filename} already exists")
            continue

        # Analysis starts
        print("\nStarting analysis iteration with the following parameters:")
        print(f"    Sub: {sub}")
        print(f"    Model: {model}")
        print(f"    Image set: {image_set}")
        print(f"    Voxel set: {voxel_set}")
        print(f"    Subsample type: {subsample_type}")
        print(f"    Image repetitions: {reps_method}")
        print(f"    Iteration: {subsample_iter}")

        # Load activations and features
        activations, features = load_data(
            sub=sub,
            model=model,
            data_path=data_path,
            model_path=model_path,
            iterations_path=iterations_path,
            eval_method="freq",
            image_set=image_set,
            subsample_type=subsample_type,
            subsample_iter=subsample_iter,
            reps_method=reps_method,
        )

        # Mean activation by image
        mean_activations = activations.groupby(
            by=activations.columns,
            axis=1,
            sort=False,
        ).mean()

        # Analysis Start
        X = features.reshape(features.shape[0], -1)  # (n_images, n_features)
        y = mean_activations.values.T  # (n_images, n_voxels)

        y_pred, ridge_list = freq_lem(X, y, dim_reduction="SRP", return_estimator=True)
        voxel_var = np.var(y, axis=0)
        pred_var = np.var(y_pred, axis=0)
        error_var = np.var(y - y_pred, axis=0)

        # Save results
        results = np.stack([voxel_var, pred_var, error_var], axis=1)
        np.save(output_filename, results)
        print(f"Saved results in {output_filename}")

    print("That's all, folks!")
