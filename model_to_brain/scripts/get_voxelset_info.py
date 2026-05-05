import argparse
import copy
import os
import pickle

import nibabel as nib
import numpy as np
import pandas as pd


def get_sub_dims(sub, space):
    """Get the dimensions of the sub space"""
    mean_filename = f"{DATADIR}/{sub}/{space}/mean.nii.gz"
    sub_dims = nib.load(mean_filename).get_fdata().shape

    return sub_dims


def get_voxel_info(sub, space):
    """
    Load voxel information for a given subject, this information includes:
        - Noise-ceiling SNR (NCSNR)
        - Whether each voxel is part of the numerous NSD ROIs
        - For functional localizers, the t-contrast value of the voxel for that
          localizer

    Returns
    -------

    voxel_info: pd.DataFrame
        Dataframe containing the voxel info for every voxel of the subject. The
        different column types are:

        - ncsnr: Contains the noise-ceiling signal-to-noise ratio for each
            voxel
        - [roi_group]: Contains the numerical label of each voxel for the
            corresponding ROI group
        - [roi_group].label: Contains the ROI name for each voxel, according
            to the labels of each ROI group
        - [roi_group].tval: In the case of functional localizers, this
            columns contain the t-values for the associated
            contrast in each voxel

    """
    roi_dict = {}

    # Get ncsnr
    ncsnr_file = f"{BETADIR}/{sub}/{space}/{BETA_VERSION}/ncsnr.nii.gz"
    ncsnr = nib.load(ncsnr_file).get_fdata()
    roi_dict["ncsnr"] = ncsnr.reshape(-1)

    # Get t-values for the functional localizers
    for domain in ["faces", "bodies", "word", "places"]:
        tvals_file = f"{DATADIR}/{sub}/{space}/floc_{domain}tval.nii.gz"
        tvals = nib.load(tvals_file).get_fdata()
        if (
            domain[-1] != "s"
        ):  # for some reason the floc for words is called 'floc_wordtval'
            domain += "s"
        roi_dict[f"floc-{domain}.tval"] = tvals.reshape(-1)

        # Get ROI information
        roi_dir = f"{NSD_PATH}/nsddata/ppdata/{sub}/{space}/roi"
        roi_files = sorted(
            [
                filename
                for filename in os.listdir(roi_dir)
                if "lh" not in filename and "rh" not in filename
            ]
        )

    # Get all the annotation files
    annot_dir = f"{SURFDIR}/{sub}/label"
    annot_ext = ".mgz.ctab"
    annot_files = sorted(
        [filename for filename in os.listdir(annot_dir) if annot_ext in filename]
    )

    for roi_file in roi_files:
        # Add ROI information to the data dict
        roi_name = roi_file.split(".")[0]
        roi_data = nib.load(f"{roi_dir}/{roi_file}").get_fdata().reshape(-1)
        roi_dict[roi_name] = roi_data.astype(float)

        # Add corresponding labels from annotations if they exist
        if f"{roi_name}.mgz.ctab" in annot_files:
            annots_array = (
                pd.read_csv(f"{annot_dir}/{roi_name}{annot_ext}").iloc[:, 0].values
            )

            annots_dict = {}  # Parse the annotations
            for annot in annots_array:
                annot_elements = annot.split(" ")
                annots_dict[int(annot_elements[0])] = annot_elements[1].split("\t")[
                    0
                ]  # Some of them end in '\t', why not

            # Generate label column for roi_data
            roi_labels = []
            for voxel_annot in roi_data:
                if int(voxel_annot) <= 0:
                    roi_labels.append("n/a")
                else:
                    roi_labels.append(annots_dict[int(voxel_annot)])

            roi_dict[f"{roi_name}.label"] = np.array(roi_labels)

    voxel_info = pd.DataFrame(roi_dict)

    # Get XYZ coordinates from voxel indices
    sub_dims = get_sub_dims(sub, space)
    indices = np.empty(sub_dims, dtype=object)
    for i in range(sub_dims[0]):
        for j in range(sub_dims[1]):
            for k in range(sub_dims[2]):
                indices[i, j, k] = f"({i},{j},{k})"
    indices = indices.reshape(-1)

    voxel_info.index = indices

    return voxel_info


def get_ROI_metadata(voxel_info, roi_groups=["nsdgeneral"]):
    """
    Load metadata for all voxels included in one ROI group. The resulting
    dataframe uses the voxel coordinates as indices in x-y-z coordinates
    """
    all_metadata = {}
    for roi_group in roi_groups:
        roi_metadata = {}
        include_mask = voxel_info[roi_group].values > 0

        # Make metadata DF
        roi_df = voxel_info.iloc[include_mask]

        roi_metadata["metadata"] = roi_df
        roi_metadata["included_voxels"] = include_mask
        roi_metadata["included_indices"] = roi_df.index

        all_metadata[roi_group] = roi_metadata

    return all_metadata


def filter_from_roi_group(
    metadata, group_label, roi_names="All", logic="include", t_threshold=None
):
    """
    Get the indices corresponding to a group of ROIs from inside a ROI group,
    optionally including only those voxels that are below a t-value threshold

    Parameters
    ----------

    metadata: pf.DataFrame
        Dataframe containing the voxel data, must contain a column with
        the format `{group_label}.label`

    group_label: str
        Name of the ROI group to be filtered

    roi_names: list of str or "All", default "All"
        Names of ROIs to be included or excluded. Must be among the ROIs
        present in the group label. If "All" is passed, all the potential
        labels from the ROI are selected

    logic: str, ["include", "exclude"], default "include"
        Whether to include or exclude the selected ROI names from the group

    t_threshold: int, float or None, default None
        Optionally, exclude any voxel within the selected ROIs whose t-threshold
        is lower than this value. Only possible for functional localizers

    Returns
    -------

    excluded_idx: list of indexes
        The list of indexes to be excluded from the data in order to keep the
        selection
    """
    if roi_names == "All":
        roi_names = metadata[f"{group_label}.label"].unique()
    else:
        roi_names = np.array(roi_names)

    # Since we are returning indices to exclude, "include" here means to get the
    # indices that are not in the selected ROI group (a bit counter-intuitive)
    group_values = metadata[f"{group_label}.label"].values
    if logic == "include":
        condition = np.logical_not(np.isin(group_values, roi_names))
    elif logic == "exclude":
        condition = np.isin(group_values, roi_names)

    excluded_idx = np.squeeze(np.argwhere(condition))

    if t_threshold:
        lowt_idx = np.squeeze(
            np.argwhere(metadata[f"{group_label}.tval"].values < t_threshold)
        )
        excluded_idx = np.unique(np.concatenate((excluded_idx, lowt_idx)))

    return excluded_idx


def get_included_idx(
    rois_metadata, roi_filters=None, ncsnr_threshold=0.2, threshold_all=False
):
    """
    Get all the included indices per ROI group


    Parameters
    ----------

    rois_metadata: dict
        Metadata about each ROI group, must contain the followins fields:
            - "metadata": A pd.DataFrame with information about each voxel
            - "included_voxels": Boolean mask for voxels included in this ROI group

    roi_filters: dict
        Information about which ROI groups to filter according to different
        parameters. For each ROI group present as a key, the value is a tuple
        with the following parameters:
            - logic: Either "include" or "exclude", related to roi_names
            - t_threshold: Int or float for the t_threshold, or None
            - roi_names: List of roi names that are to be excluded or included

    ncsnr_threshold: float
        Noise-ceiling signal-to-noise ratio used as a threshold for voxels to keep

    threshold_all: bool, default False
        If True, apply the ncsnr_threshold to all ROI groups, and not only to the
        ones selected for filtering

    Returns
    -------

    included_indices: dict
        Each ROI group is a key, and the values are arrays of 0 for the non-included
        voxels, and different integers for the included voxels
    """
    # Handle empty roi_filters
    if not roi_filters:
        roi_filters = {}

    included_indices = {}
    for i, roi_group in enumerate(rois_metadata.keys()):
        # Get the included voxels for each ROI group
        roi_meta = rois_metadata[roi_group]["metadata"]
        roi_included_mask = copy.deepcopy(rois_metadata[roi_group]["included_voxels"])
        roi_included_mask = roi_included_mask.astype(int)
        roi_mask_idx = np.argwhere(roi_included_mask)

        # Optionally filter out based on ROI or t-statistic
        if roi_group not in roi_filters.keys():
            if threshold_all:
                excluded_idx = np.squeeze(
                    np.argwhere(roi_meta["ncsnr"].values < ncsnr_threshold)
                )
            else:
                excluded_idx = None

        else:
            logic, t_threshold, roi_names = roi_filters[roi_group]
            excluded_idx = filter_from_roi_group(
                metadata=roi_meta,
                group_label=roi_group,
                roi_names=roi_names,
                logic=logic,
                t_threshold=t_threshold,
            )

            # Apply ncsnr threshold
            lownc_idx = np.squeeze(
                np.argwhere(roi_meta["ncsnr"].values < ncsnr_threshold)
            )

            if excluded_idx is None:
                excluded_idx = lownc_idx
            else:
                excluded_idx = np.unique(np.concatenate((excluded_idx, lownc_idx)))

        # Set the excluded indices to zero
        if excluded_idx is not None:
            roi_included_mask[roi_mask_idx[excluded_idx]] = 0

        # Increase the kept voxels by i (for some reason)
        roi_included_mask[roi_included_mask == 1] += i

        included_indices[roi_group] = roi_included_mask

    return included_indices


def allnsd_voxel_meta(sub, ncsnr_threshold):
    """
    Generate a more general voxel set, including nsdgeneral, all streams,
    all functional localizers and early visual areas
    """

    roi_groups = [
        "nsdgeneral",
        "streams",
        "floc-faces",
        "floc-places",
        "floc-words",
        "floc-bodies",
        "prf-visualrois",
    ]

    # Get voxel info and metadata of each ROI group
    voxel_info = get_voxel_info(sub, space)
    all_metadata = get_ROI_metadata(voxel_info, roi_groups=roi_groups)

    # Get indices per ROI group
    include_idx_dict = get_included_idx(all_metadata, threshold_all=True)

    # Include all the voxels from every ROI
    all_included_idx = np.logical_or.reduce(
        [include_idx_dict[roi_group] for roi_group in include_idx_dict.keys()]
    )

    # Assemble the final metadata
    voxel_metadata = {}
    voxel_df = voxel_info.iloc[all_included_idx]
    voxel_metadata["metadata"] = voxel_df
    voxel_metadata["included_voxels"] = all_included_idx
    voxel_metadata["included_indices"] = voxel_df.index

    return voxel_metadata


if __name__ == "__main__":
    # Argparse stuff
    parser = argparse.ArgumentParser(
        description="Script that generates info for the chosen voxel set"
    )
    parser.add_argument("--voxel-set", "-v", required=True, type=str)
    args = parser.parse_args()

    # Variables
    NSD_PATH = os.environ["NSD_PATH"]
    DATA_PATH = os.environ["DATA_PATH"]
    BETA_VERSION = "betas_fithrf_GLMdenoise_RR"
    DATADIR = f"{NSD_PATH}/nsddata/ppdata/"
    SURFDIR = f"{NSD_PATH}/nsddata/freesurfer"
    BETADIR = f"{NSD_PATH}/nsddata_betas/ppdata/"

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
    output_filename = "voxel_info.pkl"
    voxel_set = args.voxel_set

    if voxel_set == "allnsd_threshold":
        ncsnr_threshold = 0.2
        voxelset_info_func = allnsd_voxel_meta
    elif voxel_set == "allnsd_nothreshold":
        ncsnr_threshold = 0
        voxelset_info_func = allnsd_voxel_meta
    else:
        raise NotImplementedError(f"Invalid voxel set: {voxel_set}")

    # Save path
    output_path = os.path.join(
        DATA_PATH, f"bayes-compare/nsd_data/voxel_sets/{voxel_set}"
    )
    if not os.path.exists(output_path):
        os.makedirs(output_path)

    all_metadata = {}
    for sub in sub_list:
        all_metadata[sub] = voxelset_info_func(sub, ncsnr_threshold)

    # Save file
    with open(f"{output_path}/{output_filename}", "wb") as handle:
        pickle.dump(all_metadata, handle, protocol=pickle.HIGHEST_PROTOCOL)
