# Which Neural Network Layers Have Stable Representations?

This repository accompanies our research on identifying stable layers in vision neural networks (NN) and evaluating their predictive power for brain representations.

## Repository Structure

- `/BayesCompare` — Source code for the BayesCompare toolbox
- `/ModelTraining` — Scripts and configs for training vision models
- `/model_to_model` — Scripts for layer stability and model-to-model comparisons
- `/model_to_brain` — Scripts for model-to-brain agreement and ranking comparisons and transfer learning analysis
- `/layer_name_files` — Dictionaries for grouped and ungrouped layer names across all 7 NN architectures

## Usage

1. **Install BayesCompare:**  
   Follow instructions in `/BayesCompare/README.md` to install the toolbox.

2. **Train Vision Models:**  
   Use scripts in `/ModelTraining` to obtain trained model instances.

3. **Layer Stability/Comparison Analyses:**  
   After training, run scripts in `/model_to_model` for model-to-model or in `/model_to_brain` for model-to-brain comparisons.

*See individual folder READMEs for detailed instructions and options.*

## License

MIT License.
