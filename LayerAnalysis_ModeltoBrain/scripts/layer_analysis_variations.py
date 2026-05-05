import itertools
import glob
import os

import pandas as pd

from dotenv import load_dotenv

load_dotenv("env_variables.sh")
DATA_PATH = os.environ["DATA_PATH"]
project_path = f"{DATA_PATH}/bayes-compare/nsd_data"
models_path = f"{project_path}/models"

subjects = [f"subj0{i}" for i in [1, 2, 5, 7]]
voxel_sets = ["allnsd_threshold"]
img_sets = ["shared1000"]

layer_ext = ".hdf5"
file_list = glob.glob(f"{models_path}/common/*/*{layer_ext}")
layers = [os.path.splitext(os.path.basename(fname))[0] for fname in file_list]
# Remove analysis-dependent parts of filename to get layer names
layers = ["-".join(layer.split("-")[1:]) for layer in layers]

subset_types = [1000]
permutations = [1]
bayes_methods = ["single_noise"]
rep_types = ["consistent_reps"]

col_names = [
    "subject",
    "voxel_set",
    "img_set",
    "model",
    "subset_type",
    "permutation_n",
    "bayes_method",
    "rep_type",
]

variations_iterator = itertools.product(
    subjects,
    voxel_sets,
    img_sets,
    layers,
    subset_types,
    permutations,
    bayes_methods,
    rep_types,
)
variations_df = pd.DataFrame(variations_iterator, columns=col_names)
variations_df.to_csv(
    f"{project_path}/layer_coherence_analysis_variations.csv", index=False
)
