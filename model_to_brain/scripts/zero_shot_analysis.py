import argparse
import glob
import os
import joblib
import torchvision

import h5py
import numpy as np
import pandas as pd

from sklearn.decomposition import PCA
from sklearn.linear_model import LogisticRegression
from sklearn.preprocessing import StandardScaler, normalize
from sklearn.metrics import accuracy_score, balanced_accuracy_score
from sklearn.model_selection import StratifiedKFold, GridSearchCV
from sklearn.neighbors import KNeighborsClassifier
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import Normalizer

from dotenv import load_dotenv


def align_cub_df(img_paths, cub_df, dataset_path):
    """
    Reorders the rows of cub_df due to the images from torchvision.datasets.ImageFolder
    having a different order and some duplicates with respect to images.txt

    Parameters
    ----------
    img_paths : sequence of str
        Absolute (or dataset_path-relative) paths returned by
        `full_dataset.imgs`, in the same order as the extracted features.
    cub_df : pd.DataFrame
        Merged images.txt / image_class_labels.txt / train_test_split.txt,
        with a column "image_path" (relative to the CUB "images/" folder).
    dataset_path : str
        The root folder passed to ImageFolder (used to compute paths
        relative to the CUB "images/" folder).

    Returns
    -------
    cub_df_aligned : pd.DataFrame
        cub_df reordered/filtered to match img_paths order. Has the same
        columns as cub_df, plus "extracted_path" and a boolean "in_official"
        is implicitly guaranteed True for every row (rows with no official
        match are dropped, not kept as NaN) and "feature_idx" giving the
        position in img_paths / X_all each row corresponds to.
    dropped_paths : list of str
        Extracted paths with no match in cub_df (e.g. "_rgb" duplicates),
        for your records / paper footnote.

    Raises
    ------
    ValueError
        If img_paths contains duplicate relative paths (would cause
        ambiguous alignment), or if any official cub_df image has no
        matching extracted path (real data loss, not a harmless extra).
    """
    rel_paths = [
        os.path.relpath(p, dataset_path).replace(os.sep, "/") for p in img_paths
    ]

    # Check for duplicates
    seen = {}
    duplicates = []
    for idx, p in enumerate(rel_paths):
        if p in seen:
            duplicates.append(p)
        seen[p] = idx
    if duplicates:
        raise ValueError(
            f"Duplicate relative paths found in img_paths, alignment would "
            f"be ambiguous: {duplicates[:5]}..."
        )

    # Identify images in images.txt (from cub_df) that do not appear in the relative paths
    official_paths = set(cub_df["image_path"])
    extracted_paths = set(rel_paths)
    missing = official_paths - extracted_paths
    dropped_paths = sorted(extracted_paths - official_paths)

    if missing:
        raise ValueError(
            f"{len(missing)} official CUB images have no extracted feature "
            f"(cannot proceed): {sorted(missing)[:5]}..."
        )

    path_to_feature_idx = {p: i for i, p in enumerate(rel_paths)}

    cub_df_aligned = cub_df.copy()
    cub_df_aligned["feature_idx"] = cub_df_aligned["image_path"].map(
        path_to_feature_idx
    )
    cub_df_aligned = cub_df_aligned.sort_values("feature_idx").reset_index(drop=True)

    return cub_df_aligned, dropped_paths


def fit_pca_train_test(
    X_train, X_test, pca_variance=0.99, random_state=0, overflow_threshold=2_000_000_000
):
    """
    Fits PCA on X_train, transforms X_train/X_test, choosing the solver
    adaptively:
      - full SVD (exact, supports n_components as a variance fraction
        directly) when n_samples * n_features is small enough to avoid
        the LAPACK int32 overflow.
      - randomized SVD, with an adaptively increasing component count,
        when the full solver would overflow. Starts with a modest guess
        and doubles until the variance target is hit or the true
        max-possible-components ceiling is reached, so we never request
        far more components than actually needed.
    """
    n_train_samples, n_features = X_train.shape
    max_possible = min(n_train_samples - 1, n_features)

    if n_train_samples * n_features <= overflow_threshold:
        # Small/medium layer: full SVD directly supports variance-fraction API
        pca = PCA(
            n_components=pca_variance, svd_solver="full", random_state=random_state
        )
        X_train_r = pca.fit_transform(X_train)
        X_test_r = pca.transform(X_test)
        return X_train_r, X_test_r, pca.n_components_

    # Large layer: adaptive randomized SVD, starting small and growing
    print("  Layer dimensionality would produce overflow with full SVD solver")
    print("  Running randomized solver...")
    pca = PCA(
        n_components=max_possible,
        svd_solver="randomized",
        random_state=random_state,
    )
    X_train_full = pca.fit_transform(X_train)
    cum_var = np.cumsum(pca.explained_variance_ratio_)

    n_keep = int(np.searchsorted(cum_var, pca_variance) + 1)
    n_keep = min(n_keep, max_possible)
    X_train_r = X_train_full[:, :n_keep]
    X_test_r = pca.transform(X_test)[:, :n_keep]
    if cum_var[-1] < pca_variance:
        print(
            f"  NOTE: only reached {cum_var[-1]:.4f} cumulative variance "
            f"at max possible {max_possible} components; using all of them."
        )
    else:
        print(
            f" Randomized PCA with {n_keep} components achieved the target "
            f"{pca_variance} explained variance."
        )
    return X_train_r, X_test_r, n_keep


def nearest_centroid(X_train, y_train, X_test, y_test, metric="cosine"):
    """
    Computes per-class prototypes (mean feature vector) from X_train/y_train
    and classifies X_test by nearest prototype. No gradient-based fitting.

    metric: "cosine" (recommended, scale-invariant) or "euclidean"
    """
    classes = np.unique(y_train)
    n_features = X_train.shape[1]
    prototypes = np.zeros((len(classes), n_features), dtype=np.float64)

    for i, c in enumerate(classes):
        prototypes[i] = X_train[y_train == c].mean(axis=0)

    X_test_eval = X_test
    protos_eval = prototypes

    if metric == "cosine":
        # L2-norm makes cosine == euclidean
        X_test_eval = normalize(X_test, axis=1)
        protos_eval = normalize(prototypes, axis=1)

    # Pairwise squared distances: (n_test, n_classes)
    dists = (
        (X_test_eval**2).sum(axis=1, keepdims=True)
        - 2 * X_test_eval @ protos_eval.T
        + (protos_eval**2).sum(axis=1)
    )

    pred_idx = dists.argmin(axis=1)
    y_pred = classes[pred_idx]

    acc = accuracy_score(y_test, y_pred)
    bal_acc = balanced_accuracy_score(y_test, y_pred)

    return {
        "accuracy": acc,
        "balanced_accuracy": bal_acc,
        "prototypes": prototypes,
        "classes": classes,
    }


def linear_probe(
    X_train,
    y_train,
    X_test,
    y_test,
    n_splits=5,
    random_state=0,
    max_iter=2000,
):
    """
    Train a linear classifier on frozen features. 5-fold CV on the training set
    for hyperparameter selection + predict on the best estimator
    """
    C_grid = np.logspace(-3, 3, 13)  # 0.001 ... 1000

    cv = StratifiedKFold(n_splits=n_splits, shuffle=True, random_state=random_state)

    pipe = Pipeline(
        [
            ("scale", StandardScaler()),
            ("clf", LogisticRegression(max_iter=max_iter)),
        ]
    )

    param_grid = {"clf__C": C_grid}

    search = GridSearchCV(
        pipe,
        param_grid,
        cv=cv,
        scoring="accuracy",
        n_jobs=-1,
        refit=True,
    )
    search.fit(X_train, y_train)

    best_pipe = search.best_estimator_
    y_pred = best_pipe.predict(X_test)

    return {
        "method": "linear_probe",
        "best_C": search.best_params_["clf__C"],
        "cv_best_accuracy": search.best_score_,
        "cv_results": search.cv_results_,
        "test_accuracy": accuracy_score(y_test, y_pred),
        "test_balanced_accuracy": balanced_accuracy_score(y_test, y_pred),
        "fitted_pipeline": best_pipe,
    }


def knn(
    X_train,
    y_train,
    X_test,
    y_test,
    metric="cosine",
    n_splits=5,
    random_state=0,
):
    """
    KNN classifier with 5-fold cv for hyperparameter selection. Metric can be
    "cosine" (implemented via L2-normalize + euclidean) or any metric supported
    by sklearn's KNeighborsClassifier (e.g. "euclidean", "manhattan").
    """
    k_grid = [1, 3, 5, 10, 20]

    cv = StratifiedKFold(n_splits=n_splits, shuffle=True, random_state=random_state)

    if metric == "cosine":
        pipe = Pipeline(
            [
                ("normalize", Normalizer(norm="l2")),
                ("clf", KNeighborsClassifier(metric="euclidean")),
            ]
        )
    else:
        pipe = Pipeline(
            [
                ("clf", KNeighborsClassifier(metric=metric)),
            ]
        )

    param_grid = {"clf__n_neighbors": k_grid}

    search = GridSearchCV(
        pipe,
        param_grid,
        cv=cv,
        scoring="accuracy",
        n_jobs=-1,
        refit=True,
    )
    search.fit(X_train, y_train)

    best_pipe = search.best_estimator_
    y_pred = best_pipe.predict(X_test)

    return {
        "method": "knn",
        "metric": metric,
        "best_k": search.best_params_["clf__n_neighbors"],
        "cv_best_accuracy": search.best_score_,
        "cv_results": search.cv_results_,
        "test_accuracy": accuracy_score(y_test, y_pred),
        "test_balanced_accuracy": balanced_accuracy_score(y_test, y_pred),
        "fitted_pipeline": best_pipe,
    }


def process_layer(
    X,
    y,
    train_mask,
    test_mask,
    architecture,
    model_name,
    layer_name,
    pca_variance=0.99,
    random_state=0,
):
    """
    Runs PCA (fit on train only, applied to both splits) followed by all
    three classification methods on one (architecture, model, layer).
    Returns a list of result records (one per method) in long format.
    """
    X_train, y_train = X[train_mask], y[train_mask]
    X_test, y_test = X[test_mask], y[test_mask]

    X_train, X_test, n_components = fit_pca_train_test(
        X_train, X_test, pca_variance=pca_variance, random_state=random_state
    )
    print(f"  PCA: {X.shape[1]} -> {n_components} dims")

    records = []
    nc_result = nearest_centroid(X_train, y_train, X_test, y_test, metric="cosine")
    records.append(
        {
            "architecture": architecture,
            "model_name": model_name,
            "layer": layer_name,
            "method": "nearest_centroid",
            "test_accuracy": nc_result["accuracy"],
            "test_balanced_accuracy": nc_result["balanced_accuracy"],
            "n_pca_components": n_components,
        }
    )
    print("  Done with nearest centroid")

    lp_result = linear_probe(X_train, y_train, X_test, y_test)
    records.append(
        {
            "architecture": architecture,
            "model_name": model_name,
            "layer": layer_name,
            "method": "linear_probe",
            "test_accuracy": lp_result["test_accuracy"],
            "test_balanced_accuracy": lp_result["test_balanced_accuracy"],
            "best_C": lp_result["best_C"],
            "cv_best_accuracy": lp_result["cv_best_accuracy"],
            "n_pca_components": n_components,
        }
    )
    print("  Done with linear probe")

    knn_result = knn(X_train, y_train, X_test, y_test, metric="cosine")
    records.append(
        {
            "architecture": architecture,
            "model_name": model_name,
            "layer": layer_name,
            "method": "knn",
            "test_accuracy": knn_result["test_accuracy"],
            "test_balanced_accuracy": knn_result["test_balanced_accuracy"],
            "best_k": knn_result["best_k"],
            "cv_best_accuracy": knn_result["cv_best_accuracy"],
            "n_pca_components": n_components,
        }
    )
    print("  Done with KNN")

    return records


if __name__ == "__main__":
    # Argument Parser
    parser = argparse.ArgumentParser(
        description="Script to extract model features and cov matrices"
    )
    parser.add_argument(
        "--model",
        "-m",
        required=True,
        type=str,
    )
    args = parser.parse_args()
    architecture = args.model

    # Parameters
    load_dotenv("env_variables.sh")
    DATA_PATH = os.environ["DATA_PATH"]
    project_path = os.path.join(DATA_PATH, "bayes-compare/nsd_data")
    stim_path = os.path.join(project_path, "image_sets")
    models_path = os.path.join(project_path, "models/")
    features_path = os.path.join(models_path, "cub2002011")
    layers_path = os.path.join(models_path, "layers")

    cub_root = os.path.join(
        stim_path, "datasets/wenewone/cub2002011/versions/7/CUB_200_2011"
    )
    images = pd.read_csv(
        os.path.join(cub_root, "images.txt"),
        sep=" ",
        header=None,
        names=["image_id", "image_path"],
    )
    labels = pd.read_csv(
        os.path.join(cub_root, "image_class_labels.txt"),
        sep=" ",
        header=None,
        names=["image_id", "class_label"],
    )
    split = pd.read_csv(
        os.path.join(cub_root, "train_test_split.txt"),
        sep=" ",
        header=None,
        names=["image_id", "is_train"],
    )
    cub_df = images.merge(labels, on="image_id").merge(split, on="image_id")
    cub_df["is_train"] = cub_df["is_train"].astype(bool)

    dataset_path = f"{cub_root}/images"
    full_dataset = torchvision.datasets.ImageFolder(dataset_path)
    img_paths, _ = zip(*full_dataset.imgs)

    aligned_df, dropped = align_cub_df(img_paths, cub_df, dataset_path)
    feature_idx = aligned_df["feature_idx"].values
    y_all = aligned_df["class_label"].values
    train_mask = aligned_df["is_train"].values
    test_mask = ~train_mask

    all_records = []

    model_paths = sorted(glob.glob(f"{features_path}/{architecture}*"))

    for model_path in model_paths:
        model_name = os.path.basename(model_path)
        layer_files = sorted(glob.glob(f"{model_path}/*.hdf5"))

        for layer_file in layer_files:
            layer_name = os.path.splitext(os.path.basename(layer_file))[0]

            with h5py.File(layer_file, "r") as f:
                X = f["activations"][()]

            X_clean = X[feature_idx]  # align to aligned_df order, in ONE go

            print(f"Processing {layer_name} " f"(X shape: {X_clean.shape})")

            records = process_layer(
                X_clean,
                y_all,
                train_mask,
                test_mask,
                architecture,
                model_name,
                layer_name,
            )
            all_records.extend(records)

    results_df = pd.DataFrame(all_records)
    results_df.to_csv(f"cub_zeroshot_results_{architecture}.csv", index=False)
    print(results_df.head())
