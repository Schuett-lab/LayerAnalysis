import argparse
import os
import pickle

import nibabel as nib
import pandas as pd
import numpy as np

from joblib import Parallel, delayed
from scipy import stats
from utils import parse_nsd_annotations


def load_brain_data(sub, space, voxel_metadata, annotations, n_jobs=10):
    """
    Load the brain data for a number of subjects. Returns a single
    dataframe for all subjects
    """
    sub_sessions_dict = {
        "subj01": 40,
        "subj02": 40,
        "subj03": 32,
        "subj04": 30,
        "subj05": 40,
        "subj06": 32,
        "subj07": 40,
        "subj08": 30,
    }

    sub_sessions = sub_sessions_dict[sub]

    # Load and normalize session data
    def _load_betas(session):
        beta_filename = os.path.join(
            BETADIR,
            f"{sub}/{space}/{BETA_VERSION}/betas_session{session:02d}.nii.gz",
        )
        betas = nib.load(beta_filename).get_fdata()
        included_voxels = voxel_metadata[sub]["included_voxels"]
        included_3d = np.reshape(included_voxels, betas.shape[:3])
        included_betas = np.squeeze(betas[included_3d])
        norm_betas = stats.zscore(included_betas, axis=1)
        return norm_betas

    all_sessions_betas = Parallel(n_jobs=n_jobs, verbose=100)(
        delayed(_load_betas)(session) for session in range(1, sub_sessions + 1)
    )

    # Make dataframe containing the data
    stacked_betas = np.float32(np.hstack(all_sessions_betas))
    brain_data_df = pd.DataFrame(data=stacked_betas)
    brain_data_df.index = voxel_metadata[sub]["included_indices"]
    brain_data_df.columns = np.array(annotations.index)[: brain_data_df.shape[1]]

    return brain_data_df


def filter_subset(data, subset, annotations):
    if "shared1000" in subset:
        shared1000_ids = annotations[annotations["shared1000"]].index.unique()
        cols_to_keep = [img_id for img_id in shared1000_ids if img_id in data.columns]
        voxel_subset = data[cols_to_keep]
        print(f"Found {len(cols_to_keep)} shared1000 images for this subject")
    else:
        raise NotImplementedError(f"Subset {img_subset} not implemented")

    return voxel_subset


if __name__ == "__main__":
    # Argparse stuff
    parser = argparse.ArgumentParser(
        description="Script that generates info for the chosen voxel set"
    )
    parser.add_argument("--voxel-set", "-v", required=True, type=str)
    parser.add_argument("--img-subset", "-i", required=True, type=str)
    args = parser.parse_args()

    # Paths
    NSD_PATH = os.environ["NSD_PATH"]
    BASE_PATH = os.environ["BASE_PATH"]
    DATA_PATH = os.environ["DATA_PATH"]
    STIM_PATH = os.path.join(NSD_PATH, "nsddata/experiments/nsd")
    SAVE_DIR = os.path.join(DATA_PATH, "bayes-compare/nsd_data")
    DATADIR = f"{NSD_PATH}/nsddata/ppdata/"
    SURFDIR = f"{NSD_PATH}/nsddata/freesurfer"
    BETADIR = f"{NSD_PATH}/nsddata_betas/ppdata/"
    BETA_VERSION = "betas_fithrf_GLMdenoise_RR"

    sub_list = [
        "subj01",
        "subj02",
        "subj03",
        "subj04",
        "subj05",
        "subj06",
        "subj07",
        "subj08",
    ]

    space = "func1pt8mm"
    voxel_set = args.voxel_set
    img_subset = args.img_subset
    activations_filename = "all_activations.pkl"
    voxel_set_path = f"{SAVE_DIR}/voxel_sets/{voxel_set}"

    # Load metadata (pre-computed)
    voxel_info_filename = f"{voxel_set_path}/voxel_info.pkl"
    with open(voxel_info_filename, "rb") as handle:
        roi_metadata = pickle.load(handle)

    stim_filename = os.path.join(STIM_PATH, "nsd_stim_info_merged.csv")
    stim_info = pd.read_csv(stim_filename)

    for sub in sub_list:
        sub_annotations = parse_nsd_annotations(raw_info=stim_info, sub_n=sub[-1])

        # Get all activations for subject and save. Load the file if it already exists
        all_activations_file = f"{voxel_set_path}/{sub}_all_activations.pkl"
        if os.path.exists(all_activations_file):
            print(f"\nFile already exists for {sub}, loading...")
            with open(all_activations_file, "rb") as handle:
                sub_data = pickle.load(handle)
            print(f"Loaded {os.path.basename(all_activations_file)}")
        else:
            print(f"\nGathering all activations for {sub}...")
            sub_data = load_brain_data(
                sub,
                space=space,
                voxel_metadata=roi_metadata,
                annotations=sub_annotations,
            )
            sub_data.to_pickle(all_activations_file)
            # with open(all_activations_file, "wb") as handle:
            #     pickle.dump(sub_data, handle, protocol=pickle.HIGHEST_PROTOCOL)
            print(f"Saved activations in {all_activations_file}")

        # Get image subset and save separately
        img_subset_path = f"{voxel_set_path}/{img_subset}"
        if not os.path.exists(img_subset_path):
            os.makedirs(img_subset_path)

        sub_subset_fname = f"{img_subset_path}/{sub}_activations.pkl"
        if os.path.exists(sub_subset_fname):
            with open(sub_subset_fname, "rb") as handle:
                voxel_subset = pickle.load(handle)
            print(f"\nLoaded filtered data for {sub} and subset {img_subset}")
        else:
            voxel_subset = filter_subset(
                data=sub_data, subset=img_subset, annotations=sub_annotations
            )
            voxel_subset.to_pickle(sub_subset_fname)
            print(f"\nSaved filtered data for {sub} and subset {img_subset}")
