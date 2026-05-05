# Scripts for Model-to-Model Comparisons (Layer Stability Analysis)

This folder contains scripts to analyze and compare the stability of layers between neural network models, as described in our paper.

---

## Prerequisites


1. **Install BayesCompare:**  
   Ensure BayesCompare is installed in editable mode before running any scripts:
   ```bash
   pip install BayesCompare -e .
   ```
2. **Model Training & Checkpoints:**
    
    All relevant models should already be trained. Checkpoints must be present.

3. **NSD Image Dataset:**
    We do not provide information on how to obtain the NSD dataset. Pleaase refer to the [official webpage][https://naturalscenesdataset.org/] for details on how to obtain the dataset.

4. **Edit Directory Paths:**
    Update `env_variables.sh` with the correct paths for:
    - NSD root folder
    - Base folder ($HOME in linux systems) 
    - Data directory (save/load output from scripts)

## Feature Extraction
To obtain neural network activations in the form of covariance matrices, run the following command:

```
$ cd scripts/
$ python compute_covs.py -v allnsd_threshold -i shared1000 -m [model] -ch True -l long -f ['covs', 'feats']
```

Run the command for each model ('resnet50', 'vit_b_16', 'swin_t', 'swin_v2_s', 'convnext_tiny', 'efficientnet_v2_s'). The last argument extracts covariance matrices ('covs') for the Bayesian analysis or
layer representations ('feats') directly for the frequentist analysis.

## Preparing fMRI Data
After downloading the NSD dataset, extract the relevant metadata and fMRI activations by running:

```
$ cd scripts/
$ python get_voxelset_info.py -v allnsd_threshold -i shared1000
$ python get_voxelset.py -v allnsd_threshold -i shared1000
```

This will save activations files for each subject and a file with all relevant metadata for all subjects

## Brain Similarity Analysis
Before running the analysis itself, generate a file that contains all variations to be run with the following command:

```
$ cd scripts/
$ python layer_analysis_variations.py
```

This will generate a file named `layer_coherence_analysis_variations.csv`. This file will be read by the evaluation scripts, that can be run with:

```
$ cd scripts/
$ python evidence_all_variations.py -f layer_coherence_analysis_variations
$ python flem_all_variations.py -f layer_coherence_analysis_variations
```

The first script runs the Bayesian analysis, while the second one runs the frequentist analysis.

## Plotting and results
The code to compute results and plot Figures 3 and 4 from the main article are in `./figures/layer_analysis_results.ipynb`
