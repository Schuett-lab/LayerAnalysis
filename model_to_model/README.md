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

3. **Image Dataset:**

    MS COCO (or another image dataset for obtaining model representations) should be downloaded and placed in the appropriate directory.

4. **Edit Directory Paths:**
    Update `system_dirs.py` with the correct paths for:
    - Saved checkpoints
    - Image datasets
    - Output/results directories


## Covariance Matrix Extraction

To obtain neural network activations in the form of covariance matrices, use the following scripts:

- **`compute_covs_all_layers.py`**: For **ResNet50** and **ViT-B/16** models.
- **`compute_covs_from_acts_all_layers.py`**: For **Swin Transformer Tiny**, **Swin Transformer V2 Small**, **ConvNeXt Tiny**, **ConvNeXt Tiny Modified** and **EfficientNet V2 Small**.
  

This separation is due to compatibility issues with TorchLens for certain models.

## Distance Computation

To compute layer-wise distances using both `BayesCompare` and `CKA`, run:

```bash
python ./compute_dists_all_layers.py --model_name <model_name>
```
where `model_name` is one of `["resnet50", "vit_b_16", "swin_t", "swin_v2_s", "convnext_tiny", "convnext_tiny_modified", "efficientnet_v2_s"]`


## Other Scripts

- **Layer Names:**  
  `get_layer_names.py` saves the names of grouped and ungrouped layers as `.json` files in the `layer_name_files` folder.

- **Plotting:**  
  Scripts in the `plotting_scripts` directory can be used to generate the plots included in the paper.
  `figures` folder has the files for stacked distances required for the plotting functions.

- **CSV files for tables:**  
  Script named `create_csv_files_for_tables.py` is for getting the mean and standard deviations presented in the tables in the paper as CSV files per model and per metric.