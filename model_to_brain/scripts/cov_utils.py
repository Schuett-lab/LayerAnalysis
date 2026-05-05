from tqdm import tqdm
import numpy as np
from typing import List, Union
import warnings
import torch
import torchlens as tl


def cov_computer(activations, N=None):

    if torch.is_tensor(list(activations.values())[0]):
        module = torch
    elif isinstance(list(activations.values())[0], np.ndarray):
        module = np
    else:
        raise NotImplementedError(
            "Activations must be either a torch tensor or a numpy array."
        )

    covs = {}

    for layer_name, layer_acts in activations.items():
        layer_cov = module.matmul(layer_acts, layer_acts.T)
        covs[layer_name] = layer_cov

    return covs


def get_act_covs(
    model: torch.nn.Module,
    layer_list_keys: List[str],
    layer_list_vals: List[int],
    inputs: Union[torch.Tensor, np.ndarray],
    batch_size: int = 10,
    cov_or_act: str = "cov",
    random_seed: int = 42,
):

    model_activations = {}
    batch_activations = None

    for batch in tqdm.tqdm(
        torch.split(inputs, batch_size),
        desc="Batches",
        position=1,
    ):

        new_batch = []

        with torch.inference_mode():

            model_history = tl.log_forward_pass(
                model,
                batch,
                layers_to_save="all",
                vis_opt="none",
                detach_saved_tensors=True,
                random_seed=42,
            )

        all_layers = list(model_history.layer_dict_main_keys.keys())

        for k, idx in enumerate(layer_list_vals):
            if all_layers[idx] == layer_list_keys[k]:
                activations = model_history[idx].tensor_contents

                # if the output should be covs, flatten activations
                if cov_or_act == "cov":
                    new_batch.append(
                        torch.reshape(activations, [activations.shape[0], -1])
                    )
                # if the output should be activations, DO NOT flatten the activations
                elif cov_or_act == "act":
                    new_batch.append(activations)
                else:
                    raise NotImplementedError(
                        f"Invalid cov_or_act input {cov_or_act}: Parameter only accepts 'cov' or 'act' as input!"
                    )
            else:
                warnings.warn(
                    f"At index {idx} the wanted layer name {layer_list_keys[k]} and layer name {all_layers[idx]} do not match!"
                )
        if batch_activations is None:
            batch_activations = new_batch
        else:
            batch_activations = [
                torch.cat((old, new), dim=0)
                for old, new in zip(batch_activations, new_batch)
            ]

    model_activations = dict(zip(layer_list_keys, batch_activations))
    model_activations = {k: v.detach().cpu() for k, v in model_activations.items()}

    if cov_or_act == "act":
        return model_activations

    elif cov_or_act == "cov":
        model_covs = cov_computer(model_activations)
        return model_covs

    else:
        raise NotImplementedError(
            f"Invalid cov_or_act input {cov_or_act}: Parameter only accepts 'cov' or 'act' as input!"
        )
