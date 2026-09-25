import torch
import torchvision
from torchvision.transforms import v2 as tvt
from torch.utils.data.distributed import DistributedSampler
from torch.nn.parallel import DistributedDataParallel as DDP
from torch.distributed import init_process_group, destroy_process_group
from torch.utils.tensorboard import SummaryWriter
from ModelTraining import pytorch_utils as pu
from dataclasses import dataclass, fields
from typing import Union, Optional, get_origin
from system_dirs import get_dirs
import tqdm
import argparse
import re
import os
import glob
import json

DIRS = get_dirs()


def count_nan_inf_grads(model):
    nan_count = 0
    posinf_count = 0
    neginf_count = 0
    total_count = 0

    for p in model.parameters():
        if p.grad is None:
            continue
        g = p.grad

        total_count += g.numel()
        nan_count += torch.isnan(g).sum().item()
        posinf_count += torch.sum(g == float("inf")).item()
        neginf_count += torch.sum(g == float("-inf")).item()

    return nan_count, posinf_count, neginf_count, total_count


def load_config(config_path):
    """
    Loads the configuration file, which is a JSON file containing parameter values for model training.
    Parses the command-line argument '--config_dir' to get the directory containing the config file.

    Returns:
        dict: Configuration parameters loaded from the JSON file.
    """
    with open(config_path) as file:
        print("Training is done with the configuration file: " + str(config_path))
        config = json.load(file)

    return config


def ddp_setup():
    """
    Setting up the DDP environment
    """
    init_process_group(backend="nccl")
    torch.cuda.set_device(int(os.environ["LOCAL_RANK"]))


def writer_init(folder_path, seed):
    """
    Initializes a SummaryWriter for logging training information.
    Args:
        folder_path (str): The base directory where logs should be stored.
        seed (int): The random seed value used for the current training run.
    Returns:
        SummaryWriter: An instance of SummaryWriter configured to write logs to the specified path.
    Side Effects:
        Creates the log directory if it does not already exist.
    """

    writer_path = folder_path + "logs/seed_" + str(seed) + "/"
    writer = SummaryWriter(writer_path)

    if not os.path.exists(writer_path):
        os.makedirs(writer_path, exist_ok=True)

    return writer


@dataclass
class TrainObjs:
    """
    A container for storing objects required for the training process.

    Attributes
    ----------
    model : torch.nn.Module
        The neural network model to be trained.
    model_ema : pu.ExponentialMovingAverage
        Exponential moving average of the model parameters.
    optimizer : torch.optim.Optimizer
        Optimizer used for training.
    criterion : torch.nn.CrossEntropyLoss
        Loss function used for training.
    lr_scheduler : torch.optim.lr_scheduler.LRScheduler
        Learning rate scheduler.
    scaler : Optional[torch.amp.GradScaler]
        Gradient scaler for mixed precision training (optional).
    gpu_id : int
        GPU device identifier.
    epochs_run : Optional[int]
        Number of epochs already run (optional, defaults to 0).
    val_loss : Optional[int]
        Validation loss from the last evaluation.
    val_acc : Optional[int]
        Validation accuracy from the last evaluation.
    model_ema_loss : Optional[int]
        Validation loss for the model EMA from the last evaluation.
    model_ema_acc : Optional[int]
        Validation accuracy for the model EMA from the last evaluation.

    Methods
    -------
    check_filled()
        Checks if all the non-optional fields are filled and not None.
        Raises ValueError if any required field is None.
    """

    model: torch.nn.Module = None
    model_ema: pu.ExponentialMovingAverage = None
    optimizer: torch.optim.Optimizer = None
    criterion: torch.nn.CrossEntropyLoss = None
    lr_scheduler: torch.optim.lr_scheduler.LRScheduler = None
    gpu_id: int = None
    num_batches: Optional[int] = None
    scaler: Optional[torch.amp.GradScaler] = None
    epochs_run: Optional[int] = 0
    val_loss: Optional[int] = None
    val_acc: Optional[int] = None
    model_ema_loss: Optional[int] = None
    model_ema_acc: Optional[int] = None

    def check_filled(self):
        """
        Checks if all the non-optional fields are filled and not None.

        Raises:
            ValueError: If any required field is None.
        """
        for f in fields(self):
            value = getattr(self, f.name)

            if get_origin(f.type) is Union:
                continue
            else:
                if value is None:
                    raise ValueError(f"Field {f.name} cannot be None")


def save_snapshot(train_obj: TrainObjs, snapshot_path: str, seed, iter):
    """
    Saves a training snapshot containing model state, optimizer state, learning rate scheduler state,
    number of epochs run and scaler state (if exists).
    Args:
        train_obj (TrainObjs): An object containing the model, optimizer, lr_scheduler, scaler (if exists), epochs_run.
        snapshot_path (str): Directory path where the snapshot file will be saved.
        seed: The random seed used for training, included in the filename.
        iter: The current iteration, included in the filename.
    Saves:
        A file named "snapshot_ep{epochs_run}_seed{seed}_iter{iter}.pth" containing the training state dictionary.
    """

    snapshot = {
        "model": train_obj.model.module.state_dict(),
        "model_ema": train_obj.model_ema.state_dict(),
        "optimizer": train_obj.optimizer.state_dict(),
        "lr_scheduler": train_obj.lr_scheduler.state_dict(),
        "epochs_run": train_obj.epochs_run,
        "val_loss": train_obj.val_loss,
        "val_acc": train_obj.val_acc,
        "model_ema_loss": train_obj.model_ema_loss,
        "model_ema_acc": train_obj.model_ema_acc,
    }

    if train_obj.scaler is not None:
        snapshot["scaler"] = train_obj.scaler.state_dict()

    filename = (
        "snapshot_ep"
        + str(train_obj.epochs_run)
        + "_seed"
        + str(seed)
        + "_iter"
        + str(iter)
        + ".pth"
    )
    torch.save(snapshot, snapshot_path + filename)
    print(f"Epoch {train_obj.epochs_run} | Training snapshot saved at {filename}")


def load_snapshot(train_objs, snapshot_path, gpu_id) -> TrainObjs:
    """
    Loads a training snapshot from the specified file and restores the model, optimizer,
    learning rate scheduler, and other training objects to their previous states. It alters
    the initialized train_objs instance.
    Args:
        train_objs (TrainObjs dataclass): TrainObjs instance that has the initialized training objects.
        snapshot_path (str): Path to the snapshot file to be loaded.
        gpu_id (int): GPU device ID to map the loaded objects to.
    Returns:
        None
    Side Effects:
        Prints a message indicating the epoch from which training is resumed.
    """

    snapshot = torch.load(snapshot_path, map_location=f"cuda:{gpu_id}")

    train_objs.model.load_state_dict(snapshot["model"])
    train_objs.model_ema.load_state_dict(snapshot["model_ema"])
    train_objs.optimizer.load_state_dict(snapshot["optimizer"])
    train_objs.lr_scheduler.load_state_dict(snapshot["lr_scheduler"])
    train_objs.gpu_id = gpu_id
    train_objs.epochs_run = snapshot["epochs_run"]

    if "scaler" in snapshot:
        train_objs.scaler.load_state_dict(snapshot["scaler"])

    print(f"Resuming training from snapshot at Epoch {train_objs.epochs_run}")


def find_latest_snapshot(snapshot_filepath):
    """
    Finds the latest snapshot file based on the highest epoch number in the filename.
    Args:
        snapshot_filepath (str): The file path pattern (can include wildcards) to search for snapshot files.
    Returns:
        list: A list containing the filename of the snapshot with the highest epoch number.
              Returns an empty list if no matching files are found.
    Notes:
        - The function expects snapshot filenames to contain an epoch number in the format 'ep{number}'.
        - Only files matching the provided pattern and containing a valid epoch number are considered.
    """

    latest_save_file = []
    matching_files = [f for f in glob.glob(snapshot_filepath) if os.path.isfile(f)]

    if (
        matching_files
    ):  # maybe add something about checking the epoch number in filename as well?
        max_ep = 0
        for filename in matching_files:
            ep_pattern = re.compile(r"(?:(?<=_)|^)ep(\d+)(?=(_|\.|$))", re.IGNORECASE)
            number = ep_pattern.search(filename)
            epoch_number = int(number.group(1)) if number else None
            if max_ep < epoch_number:
                max_ep = epoch_number
                latest_save_file = [filename]

    return latest_save_file


def check_snapshot(train_objs, snapshot_path, gpu_id):
    """
    Checks for existing snapshot files in the specified directory and loads the latest snapshot (with the highest epoch number in its filename) if available.
    It alters the initialized train_objs instance.
    If the snapshot directory does not exist, it is created by the GPU 0 and no snapshot is loaded.
    Args:
        train_objs (TrainObjs dataclass): TrainObjs instance that has the initialized training objects.
        snapshot_path (str): Path to the directory containing snapshot files.
        gpu_id (int): Identifier for the GPU to be used when loading the snapshot.
    Returns:
        None
    Side Effects:
        Prints a message indicating the snapshot file from which training is resumed.
    """

    if not os.path.exists(snapshot_path) and gpu_id == 0:
        os.makedirs(snapshot_path)

    elif os.path.exists(snapshot_path):

        snapshot_file_path = snapshot_path + "snapshot*.pth"
        latest_save_file = find_latest_snapshot(snapshot_file_path)

        if latest_save_file:
            print("Loading snapshot file at " + str(latest_save_file[0]))
            load_snapshot(train_objs, latest_save_file[0], gpu_id)


def init_train_objects(configs):
    """
    Initializes training objects for distributed ImageNet model training.
    This function sets up data loaders, samplers, model, optimizer, learning rate scheduler,
    criterion, model EMA, and mixed precision scaler (if enabled). It also supports resuming
    from a previous training snapshot.
    Args:
        configs (dict): Dictionary of configuration parameters:
            - model_name (str): Name of the model architecture.
            - seed (int): Random seed.
            - batch_size (int): Batch size for data loaders.
            - num_batches (int): Number of backpropagation before optimizer step. By default it is 1.
            - optimizer (str): Optimizer type ('sgd', 'adamw' or 'rmsprop').
            - learning_rate (float): Initial learning rate.
            - epochs (int): Total number of training epochs.
            - lr_warmup_epochs (int): Number of warmup epochs for LR scheduler.
            - lr_warmup_decay (float): Warmup decay factor for LR scheduler.
            - lr_min (float): Minimum learning rate for cosine annealing.
            - num_workers (int): Number of worker processes for data loading.
            - interpolation (str): Interpolation mode for image preprocessing.
            - train_crop_size (int): Crop size for training images.
            - auto_augment_policy (str): Auto augmentation policy.
            - ra_magnitude (int): Magnitude of the random augmentation. By default it is 9.
            - random_erase_prob (float): Probability of random erasing.
            - val_crop_size (int): Crop size for validation images.
            - val_resize_size (int): Resize size for validation images.
            - ra_reps (int): Number of repetitions for RASampler. By default it is None.
            - mixup_alpha (float): Mixup alpha parameter.
            - cutmix_alpha (float): CutMix alpha parameter.
            - label_smoothing (float): Label smoothing factor for loss.
            - bias_weight_decay (float, optional): Weight decay for bias parameters.
            - transformer_embedding_decay (float, optional): Weight decay for transformer embeddings.
            - weight_decay (float): Weight decay for optimizer.
            - norm_weight_decay (float): Weight decay for normalization layers.
            - scaler (bool): Whether to use mixed precision training.
            - clip_grad_norm (int): The maximum gradient norm.
    Returns:
        tuple: (trainloader, valloader, train_objects)
            - trainloader (torch.utils.data.DataLoader): DataLoader for training data.
            - valloader (torch.utils.data.DataLoader): DataLoader for validation data.
            - train_objects (TrainObjs): Object containing model, optimizer, scheduler, EMA, scaler, gpu_id and epochs_run.
    Raises:
        RuntimeError: If an invalid optimizer is specified.
        ValueError: If any required field inside the TrainObjs is None.
    """

    gpu_id = int(os.environ["LOCAL_RANK"])

    # set number of batches per backprop to 1 by default if it is not specified
    num_batches = configs.get("num_batches", 1)

    ## DataLoader initialization
    interpolation = tvt.functional.InterpolationMode(configs["interpolation"])

    preset_train = pu.ClassificationPresetTrain(
        crop_size=configs["train_crop_size"],
        interpolation=interpolation,
        auto_augment_policy=configs["auto_augment_policy"],
        random_erase_prob=configs["random_erase_prob"],
        ra_magnitude=configs.get("ra_magnitude", 9),
        augmix_severity=3,
        backend="PIL",
        use_v2=False,
    )

    preset_val = pu.ClassificationPresetEval(
        crop_size=configs["val_crop_size"],
        resize_size=configs["val_resize_size"],
        interpolation=interpolation,
        backend="PIL",
        use_v2=False,
    )

    ra_reps = configs.get("ra_reps", None)

    traindata = torchvision.datasets.ImageFolder(
        DIRS["imagenet_train_dir"], preset_train
    )

    if ra_reps is not None:
        print("DataLoader with RASampler")
        trainsampler = pu.RASampler(
            traindata,
            shuffle=True,
            repetitions=configs["ra_reps"],
            seed=configs["seed"],
        )
    else:
        print("DataLoader wo/RASampler")
        trainsampler = torch.utils.data.distributed.DistributedSampler(traindata)

    num_classes = len(traindata.classes)

    if configs["mixup_alpha"] == 0 and configs["cutmix_alpha"] == 0:
        collate_fn = torch.utils.data.dataloader.default_collate
    else:
        mixup_cutmix = pu.get_mixup_cutmix(
            mixup_alpha=configs["mixup_alpha"],
            cutmix_alpha=configs["cutmix_alpha"],
            num_classes=num_classes,
        )

        def collate_fn(batch):
            return mixup_cutmix(*torch.utils.data.dataloader.default_collate(batch))

    trainloader = torch.utils.data.DataLoader(
        traindata,
        batch_size=configs["batch_size"],
        sampler=trainsampler,
        pin_memory=True,
        num_workers=configs["num_workers"],
        collate_fn=collate_fn,
    )

    valdata = torchvision.datasets.ImageFolder(DIRS["imagenet_val_dir"], preset_val)
    valsampler = DistributedSampler(valdata, shuffle=False)
    valloader = torch.utils.data.DataLoader(
        valdata,
        batch_size=configs["batch_size"],
        sampler=valsampler,
        pin_memory=True,
        num_workers=configs["num_workers"],
    )

    ## Model initialization
    model = torchvision.models.get_model(
        configs["model_name"], weights=None, num_classes=num_classes
    )
    model.to(gpu_id)

    ## Optimizer initialization
    custom_keys_weight_decay = []
    if configs["bias_weight_decay"] is not None:
        custom_keys_weight_decay.append(("bias", configs["bias_weight_decay"]))
    if configs["transformer_embedding_decay"] is not None:
        for key in [
            "class_token",
            "position_embedding",
            "relative_position_bias_table",
        ]:
            custom_keys_weight_decay.append(
                (key, configs["transformer_embedding_decay"])
            )

    parameters = pu.set_weight_decay(
        model,
        weight_decay=configs["weight_decay"],
        norm_weight_decay=configs["norm_weight_decay"],
        custom_keys_weight_decay=(
            custom_keys_weight_decay if len(custom_keys_weight_decay) > 0 else None
        ),
    )

    if configs["optimizer"] == "sgd":
        optimizer = torch.optim.SGD(
            parameters,
            lr=configs["learning_rate"],
            momentum=0.9,
            weight_decay=configs["weight_decay"],
        )
    elif configs["optimizer"] == "adamw":
        optimizer = torch.optim.AdamW(
            parameters,
            lr=configs["learning_rate"],
            weight_decay=configs["weight_decay"],
        )
    elif configs["optimizer"] == "rmsprop":
        optimizer = torch.optim.RMSprop(
            parameters,
            lr=configs["learning_rate"],
            momentum=configs["momentum"],
            weight_decay=configs["weight_decay"],
            eps=0.0316,
            alpha=0.9,
        )
    else:
        raise RuntimeError(
            f"Invalid optimizer {configs['optimizer']}. Only SGD, RMSprop and AdamW are supported."
        )

    ## Criterion initialization
    criterion = torch.nn.CrossEntropyLoss(label_smoothing=configs["label_smoothing"])
    criterion.to(gpu_id)

    ## LR Scheduler initialization
    if configs.get("lr_step_size", False):
        lr_scheduler = torch.optim.lr_scheduler.StepLR(
            optimizer, step_size=configs["lr_step_size"], gamma=configs["lr_gamma"]
        )
    else:
        main_lr_scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(
            optimizer,
            T_max=configs["epochs"] - configs["lr_warmup_epochs"],
            eta_min=configs["lr_min"],
        )
        warmup_lr_scheduler = torch.optim.lr_scheduler.LinearLR(
            optimizer,
            start_factor=configs["lr_warmup_decay"],
            total_iters=configs["lr_warmup_epochs"],
        )
        lr_scheduler = torch.optim.lr_scheduler.SequentialLR(
            optimizer,
            schedulers=[warmup_lr_scheduler, main_lr_scheduler],
            milestones=[configs["lr_warmup_epochs"]],
        )

    ## Model EMA initialization
    # Constant values among models just written in: model_ema_steps = 32, model_ema_decay = 0.99998
    adjust = 1 * configs["batch_size"] * 32 / configs["epochs"]
    alpha = 1.0 - 0.99998
    alpha = min(1.0, alpha * adjust)
    model_ema = pu.ExponentialMovingAverage(model, device="cuda", decay=1.0 - alpha)

    ## Scaler initialization (if true)
    scaler = torch.amp.GradScaler("cuda") if configs["scaler"] == True else None

    train_objects = TrainObjs(
        model=model,
        model_ema=model_ema,
        optimizer=optimizer,
        criterion=criterion,
        lr_scheduler=lr_scheduler,
        scaler=scaler,
        gpu_id=gpu_id,
        num_batches=num_batches,
    )

    ## Check if there is a previous snapshot
    check_snapshot(
        train_objects,
        DIRS["output_path"]
        + configs["model_name"]
        + "/"
        + "checkpoints/seed_"
        + str(configs["seed"])
        + "/",
        gpu_id,
    )

    # Model should be wrapped with DDP after loading the snapshot (if snapshot exists)
    train_objects.model = DDP(train_objects.model, device_ids=[gpu_id])

    # Check if all necessary objects are defined
    train_objects.check_filled()

    return trainloader, valloader, train_objects


def validate(train_objs: TrainObjs, valloader, model_ema_bool: bool = False):
    """
    Validates the model or its Exponential Moving Average (EMA) version on the provided validation data loader.
    Args:
        train_objs (TrainObjs): An object containing training components such as model, model_ema, criterion, gpu_id, and metrics.
        valloader (torch.utils.data.DataLoader): DataLoader for the validation dataset.
        model_ema_bool (bool, optional): If True, validates the EMA version of the model; otherwise, validates the main model. Defaults to False.
    Returns:
        None: Updates validation loss and accuracy attributes in `train_objs` for the main model or EMA model on GPU 0.
    """

    if model_ema_bool:
        train_objs.model_ema.eval()
    else:
        train_objs.model.eval()

    local_loss_sum = torch.tensor([0], dtype=torch.float32, device=train_objs.gpu_id)
    local_correct = torch.tensor([0], dtype=torch.float32, device=train_objs.gpu_id)
    local_total = torch.tensor([0], dtype=torch.float32, device=train_objs.gpu_id)

    disable_tqdm = True if train_objs.gpu_id != 0 else False

    tqdm_desc = "Validation (Model EMA)" if model_ema_bool else "Validation"

    with torch.inference_mode():

        for _, (data, targets) in enumerate(
            tqdm.tqdm(valloader, desc=tqdm_desc, disable=disable_tqdm, position=1)
        ):

            data = data.to(train_objs.gpu_id)
            targets = targets.to(train_objs.gpu_id)

            batch_size = targets.size(0)

            if model_ema_bool:
                output = train_objs.model_ema(data)
            else:
                output = train_objs.model(data)

            loss = train_objs.criterion(output, targets)
            local_loss_sum += loss.detach().clone() * batch_size

            _, predicted = torch.max(output, 1)
            local_total += batch_size
            local_correct += (predicted == targets).sum().item()

    if model_ema_bool:
        print(
            " Model EMA | GPU {:d} | Local Loss Sum: {:.4f} | Local Correct: {:d}".format(
                int(train_objs.gpu_id), local_loss_sum.item(), int(local_correct.item())
            )
        )
    else:
        print(
            "GPU {:d} | Local Loss Sum: {:.4f} | Local Correct: {:d}".format(
                int(train_objs.gpu_id), local_loss_sum.item(), int(local_correct.item())
            )
        )

    torch.distributed.all_reduce(local_loss_sum, op=torch.distributed.ReduceOp.SUM)
    torch.distributed.all_reduce(local_correct, op=torch.distributed.ReduceOp.SUM)
    torch.distributed.all_reduce(local_total, op=torch.distributed.ReduceOp.SUM)

    if train_objs.gpu_id == 0 and not model_ema_bool:
        train_objs.val_loss = local_loss_sum.item() / local_total.item()
        train_objs.val_acc = 100 * local_correct.item() / local_total.item()

    elif train_objs.gpu_id == 0 and model_ema_bool:
        train_objs.model_ema_loss = local_loss_sum.item() / local_total.item()
        train_objs.model_ema_acc = 100 * local_correct.item() / local_total.item()


def train(trainloader, valloader, train_objs: TrainObjs, configs):
    """
    Trains a model using the provided training and validation data loaders, training objects, and additional keyword arguments.
    Args:
        trainloader (torch.utils.data.DataLoader): DataLoader for the training dataset.
        valloader (torch.utils.data.DataLoader): DataLoader for the validation dataset.
        train_objs (TrainObjs): An object containing model, optimizer, criterion, scheduler, model EMA, GPU id, and other training-related attributes.
        configs (dict): Dictionary that contains the training configuration.
    Returns:
        None
    Side Effects:
        - Logs training and validation metrics to TensorBoard.
        - Saves model checkpoints.
        - Updates model parameters, optimizer, scheduler, and model EMA.
        - Performs distributed loss reduction across GPUs.
    """

    ## Writer initialization
    if train_objs.gpu_id == 0:
        writer = writer_init(
            DIRS["output_path"] + configs["model_name"] + "/", configs["seed"]
        )

    disable_tqdm = True if train_objs.gpu_id != 0 else False

    for epoch in tqdm.tqdm(
        range(train_objs.epochs_run, configs["epochs"]),
        position=0,
        desc="Epochs",
        disable=disable_tqdm,
    ):

        trainloader.sampler.set_epoch(epoch)

        train_objs.model.train()

        epochs_local_loss = torch.tensor(
            [0], dtype=torch.float32, device=train_objs.gpu_id
        )

        for batch_idx, (data, targets) in enumerate(
            tqdm.tqdm(trainloader, position=1, desc="Batches", disable=disable_tqdm)
        ):

            data = data.to(train_objs.gpu_id)
            targets = targets.to(train_objs.gpu_id)

            if configs["scaler"] is not None:

                with torch.amp.autocast("cuda", enabled=True):

                    output = train_objs.model(data)
                    loss = train_objs.criterion(output, targets)

                # get the local loss in each GPU
                epochs_local_loss += loss.detach().clone() * targets.size(0)

                train_objs.scaler.scale(loss).backward()

                if int(batch_idx + 1) % train_objs.num_batches == 0:

                    if configs["clip_grad_norm"] is not None:

                        train_objs.scaler.unscale_(train_objs.optimizer)

                        nan_c, posinf_c, neginf_c, total_c = count_nan_inf_grads(
                            train_objs.model
                        )

                        if nan_c > 0 or posinf_c > 0 or neginf_c > 0:
                            print("Before clipping")
                            print(
                                f"[Rank {train_objs.gpu_id}] NaNs: {nan_c}, +Inf: {posinf_c}, -Inf: {neginf_c}, "
                                f"total grad entries: {total_c}"
                            )

                        torch.nn.utils.clip_grad_norm_(
                            train_objs.model.parameters(), configs["clip_grad_norm"]
                        )

                        nan_c, posinf_c, neginf_c, total_c = count_nan_inf_grads(
                            train_objs.model
                        )

                        if nan_c > 0 or posinf_c > 0 or neginf_c > 0:
                            print("After clipping")
                            print(
                                f"[Rank {train_objs.gpu_id}] NaNs: {nan_c}, +Inf: {posinf_c}, -Inf: {neginf_c}, "
                                f"total grad entries: {total_c}"
                            )

                    train_objs.scaler.step(train_objs.optimizer)
                    train_objs.scaler.update()

                    train_objs.optimizer.zero_grad(set_to_none=True)

            else:

                output = train_objs.model(data)
                loss = train_objs.criterion(output, targets)

                # get the local loss in each GPU
                epochs_local_loss += loss.detach().clone() * targets.size(0)

                loss.backward()

                if configs["clip_grad_norm"] is not None:
                    torch.nn.utils.clip_grad_norm_(
                        train_objs.model.parameters(), configs["clip_grad_norm"]
                    )

                if int(batch_idx + 1) % train_objs.num_batches == 0:

                    train_objs.optimizer.step()

                    train_objs.optimizer.zero_grad(set_to_none=True)

            # Constant values among models just written in: model_ema_steps = 32
            if batch_idx % 32 == 0:

                train_objs.model_ema.update_parameters(train_objs.model)

                if epoch < configs["lr_warmup_epochs"]:
                    # Reset ema buffer to keep copying weights during warmup period
                    train_objs.model_ema.n_averaged.fill_(0)

        # sum up those local GPU losses
        torch.distributed.all_reduce(
            epochs_local_loss, op=torch.distributed.ReduceOp.SUM
        )

        # compute the average loss over all GPUs
        avg_loss = epochs_local_loss.cpu().numpy()[0] / len(trainloader.dataset)

        # log the loss to tensorboard (using GPU 0)
        if train_objs.gpu_id == 0:
            writer.add_scalar("Loss/train", avg_loss, epoch)

        train_objs.lr_scheduler.step()

        validate(train_objs, valloader, model_ema_bool=False)
        validate(train_objs, valloader, model_ema_bool=True)

        # log validation losses to tensorboard (using GPU 0)
        if train_objs.gpu_id == 0:
            writer.add_scalar("Loss/val", train_objs.val_loss, epoch)
            writer.add_scalar("Accuracy/val", train_objs.val_acc, epoch)
            writer.add_scalar("Loss/val_model_ema", train_objs.model_ema_loss, epoch)
            writer.add_scalar("Accuracy/val_model_ema", train_objs.model_ema_acc, epoch)
            writer.add_scalar(
                "Learning rate", float(train_objs.lr_scheduler.get_last_lr()[0]), epoch
            )

        train_objs.epochs_run += 1

        # save checkpoint after each epoch (using GPU:0)
        if train_objs.gpu_id == 0:
            save_snapshot(
                train_objs,
                snapshot_path=DIRS["output_path"]
                + configs["model_name"]
                + "/"
                + "checkpoints/seed_"
                + str(configs["seed"])
                + "/",
                seed=configs["seed"],
                iter=configs["iter"],
            )

    if train_objs.gpu_id == 0:
        writer.flush()
        writer.close()


def main(configs):

    ddp_setup()

    torch.cuda.manual_seed_all(configs["seed"])
    torch.manual_seed(configs["seed"])

    # First, initialize the training parameters and DataLoaders
    trainloader, valloader, train_objects = init_train_objects(configs)

    torch.cuda.manual_seed_all(configs["seed"])
    torch.manual_seed(configs["seed"])

    # Then, do the training using the initialized parameters and DataLoaders
    train(trainloader, valloader, train_objects, configs)

    destroy_process_group()


if __name__ == "__main__":

    parser = argparse.ArgumentParser()
    parser.add_argument(
        "--config_dir", type=str, required=True, help="Path to config file"
    )
    args = parser.parse_args()

    config = load_config(args.config_dir)

    main(config)
