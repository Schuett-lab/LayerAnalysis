## Scripts for Training Vision Neural Network Models

This directory contains source code for training the following neural networks on **ImageNet1k**:

- **ResNet50**
- **ViT-B/16** 
- **Swin Transformer Tiny**
- **Swin Transformer V2 Small**
- **ConvNeXt Tiny**
- **Modified ConvNeXt Tiny**
- **EfficientNet V2 Small**

### Training Recipes

Training configuration files (`.json`) are available in the `inputs` subfolder for each architecture.  
- **Each architecture includes four distinct recipes,** stored as `.json` files.
- For **ResNet**, recipes named `seed128` and `seed333` require training for 100 epochs **twice** due to their learning rate schedules.

### How To Train

1. Place the directory names for ImageNet and checkpoint saving in the `system_dirs` directory under the `scripts` folder.
2. To launch training, use:
   ```bash
   torchrun --standalone --nproc_per_node=4 /scripts/main_training_code.py --config_dir <config_dir_for_model_recipe>
   # Replace <config_dir_for_model_recipe> with the path to your desired .json configuration directory.

* For training modified ConvNeXt Tiny, you must launch training using:
   ```bash
   torchrun --standalone --nproc_per_node=4 /scripts/train_modified_convnext.py --config_dir <config_dir_for_model_recipe>
   # Replace <config_dir_for_model_recipe> with the path to your desired .json configuration directory.