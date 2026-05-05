import argparse
import gc
import itertools
import os

import numpy as np
import pandas as pd

from scipy.stats import zscore

from dotenv import load_dotenv
from BayesCompare.cov_utils import trace_norm
from BayesCompare.inference import loglik_score

from reliability_estimation import voxel_reliability
from utils import sample_noise_values
from eval_utils import load_data


if __name__ == "__main__":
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

    # These subjects have seen all imgs 3 times and require special handling
    full_rep_subs = ["subj01", "subj02", "subj05", "subj07"]

    # Open the file with all analysis variations and shuffle the lines
    variations_df = pd.read_csv(f"{project_path}/{analysis_file}.csv")
    random_variations = variations_df.sample(frac=1)

    # Iterate over rows of the dataframe
    for variation in random_variations.values:
        # Unpack the analysis variables
        (
            sub,
            voxel_set,
            image_set,
            model,
            subsample_type,
            subsample_iter,
            bayes_method,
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
            f"results/{subsample_type}/{sub}/{reps_method}/{model_name}",
        )
        if not os.path.exists(results_path):
            os.makedirs(results_path)

        output_filename = os.path.join(
            results_path,
            f"evidence_{model}_{bayes_method}_iter{subsample_iter}.npy",
        )

        # Skip iteration if it already exists
        if os.path.isfile(output_filename):
            print(f"\nIteration with output file {output_filename} already exists")
            continue

        # Analysis starts
        print("\nStarting analysis iteration with the following parameters:")
        print(f"    Sub: {sub}")
        print(f"    Model: {model_name}")
        print(f"    Layer: {model}")
        print(f"    Image set: {image_set}")
        print(f"    Voxel set: {voxel_set}")
        print(f"    Subsample type: {subsample_type}")
        print(f"    Analysis method: {bayes_method}")
        print(f"    Image repetitions: {reps_method}")
        print(f"    Iteration: {subsample_iter}")

        # Load brain activations and covariance
        activations, cov = load_data(
            sub=sub,
            model=model,
            data_path=data_path,
            model_path=model_path,
            iterations_path=iterations_path,
            eval_method="bayes",
            image_set=image_set,
            subsample_type=subsample_type,
            subsample_iter=subsample_iter,
            reps_method=reps_method,
        )

        # Remove nan values from brain data if present
        clean_activations = activations.dropna()

        # Re-normalize data
        norm_activations = pd.DataFrame(
            zscore(clean_activations.values, axis=1),
            clean_activations.index,
            clean_activations.columns,
        )

        # Estimate noise variance
        voxel_data = norm_activations.values
        stim_list = norm_activations.columns.values
        reliability, noise_var, total_var = voxel_reliability(voxel_data, stim_list)
        signal_var = total_var - noise_var

        # Mean activation by image
        mean_activations = norm_activations.groupby(
            by=norm_activations.columns,
            axis=1,
            sort=False,
        ).mean()

        # Prepare evidence function input
        norm_cov = trace_norm(cov)
        y = mean_activations.values

        # Get image counts in order
        img_weights = np.array(
            [
                len(list(group))
                for _, group in itertools.groupby(norm_activations.columns.values)
            ]
        )

        # Sample a-values from noise ratio distribution
        a_vals = sample_noise_values(
            noise_var=noise_var, total_var=total_var, n_vals=100
        )
        print("A-values sampled for single-noise method")
        print(f"A-vals:\n    {a_vals}")
        evidence_list = []  # shape (a_vals, n_voxels)
        for a_val in a_vals:
            print(
                f"\nComputing evidence using single-noise strategy and (a-value: {a_val})"
            )
            score = loglik_score(
                norm_cov=norm_cov,
                activations=y,
                noise_var=a_val,
                img_weights=img_weights,
            )
            evidence_list.append(score)
        evidence_score = np.stack(evidence_list, axis=0)

        print(f"Evidence computed, shape: {evidence_score.shape}")

        # Save results
        np.save(output_filename, evidence_score)
        print(f"\nIteration results saved in {output_filename}")

        # Delete some big files to avoid memory errors
        del activations
        del cov
        del evidence_score
        gc.collect()

    print("That's all, folks!")
