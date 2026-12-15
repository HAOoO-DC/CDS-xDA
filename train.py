import argparse
import importlib
import os
import random
from collections.abc import Callable, Iterable, Mapping
from pathlib import Path
from typing import Any

import numpy as np
import torch
import torch.distributed as dist
import torch.multiprocessing as mp
from torch import Tensor, nn
from torch.nn.parallel import DistributedDataParallel
from torch.utils.data import DistributedSampler
from tqdm.auto import tqdm

from cds_xda.adaptation.plfc import PseudoLabelCache
from cds_xda.data.augmentation import RandomStreamingAugmentation
from cds_xda.data.preprocessing import preprocess_image, preprocess_label
from cds_xda.method import CDSXDA
from cds_xda.settings import MethodSettings
from cds_xda.utils.schedules import cosine_learning_rate


def _seed_everything(seed: int) -> None:
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)


def _load_experiment_setup(specification: str) -> Callable[..., Mapping[str, Any]]:
    module_name, function_name = specification.split(":", maxsplit=1)
    module = importlib.import_module(module_name)
    return getattr(module, function_name)


def _cycle(loader: Iterable[Mapping[str, Any]]):
    while True:
        yield from loader


def _identifiers(batch: Mapping[str, Any]) -> list[str]:
    identifiers = batch["id"]
    if isinstance(identifiers, Tensor):
        return [str(value.item()) for value in identifiers]
    return [str(value) for value in identifiers]


def _dataset_size(experiment: Mapping[str, Any], key: str, loader: Any) -> int:
    configured_size = experiment.get(f"{key}_size")
    if configured_size is not None:
        return int(configured_size)
    return len(loader.dataset)


def _labeled_batch(
    batch: Mapping[str, Any],
    device: torch.device,
    size: int,
) -> tuple[Tensor, Tensor]:
    image = preprocess_image(batch["image"].to(device), size)
    label = preprocess_label(batch["label"].to(device), size)
    return image, label


def _optimizer_step(
    model: nn.Module,
    optimizer: torch.optim.Optimizer,
    scaler: torch.amp.GradScaler,
    accumulated: int,
) -> None:
    scaler.unscale_(optimizer)
    inverse = 1.0 / accumulated
    for parameter in model.parameters():
        if parameter.grad is not None:
            parameter.grad.mul_(inverse)
    scaler.step(optimizer)
    scaler.update()
    optimizer.zero_grad(set_to_none=True)


def _set_epoch(loader: Any, epoch: int) -> None:
    sampler = getattr(loader, "sampler", None)
    if isinstance(sampler, DistributedSampler):
        sampler.set_epoch(epoch)


def _check_distributed_loader(loader: Any, name: str, distributed: bool) -> None:
    if distributed and not isinstance(getattr(loader, "sampler", None), DistributedSampler):
        raise ValueError(f"{name} must use DistributedSampler for multi-GPU training")


@torch.no_grad()
def _validate(
    model: CDSXDA,
    loader: Iterable[Mapping[str, Any]],
    device: torch.device,
    settings: MethodSettings,
    mode: str,
    seed: int,
) -> float:
    cpu_rng_state = torch.random.get_rng_state()
    cuda_rng_state = torch.cuda.get_rng_state(device)
    torch.manual_seed(seed)
    torch.cuda.manual_seed(seed)
    model.eval()
    scores: list[Tensor] = []
    try:
        for batch in tqdm(
            loader,
            desc="Validation",
            leave=False,
            dynamic_ncols=True,
        ):
            image, label = _labeled_batch(batch, device, settings.image_size)
            if mode == "diffusion":
                prediction = model.sample(image)[:, 0] >= 0.5
            else:
                prediction = model.segment(image).argmax(dim=1) > 0
            target = label > 0
            intersection = (prediction & target).flatten(1).sum(dim=1).float()
            denominator = prediction.flatten(1).sum(dim=1) + target.flatten(1).sum(dim=1)
            scores.append((2.0 * intersection + 1e-8) / (denominator.float() + 1e-8))
    finally:
        model.train()
        torch.random.set_rng_state(cpu_rng_state)
        torch.cuda.set_rng_state(cuda_rng_state, device)
    return float(torch.cat(scores).mean().item())


def _checkpoint(
    model: CDSXDA,
    seed: int,
    epoch: int,
    best_validation_dice: float | None,
    validation_mode: str | None,
) -> dict[str, Any]:
    return {
        "model": model.state_dict(),
        "seed": seed,
        "epoch": epoch,
        "best_validation_dice": best_validation_dice,
        "validation_mode": validation_mode,
    }


def _train(local_rank: int, world_size: int, args: argparse.Namespace) -> None:
    distributed = world_size > 1
    if distributed and not dist.is_initialized():
        backend = "nccl" if torch.cuda.is_available() and dist.is_nccl_available() else "gloo"
        dist.init_process_group(backend=backend)
    device = torch.device("cuda", local_rank)
    torch.cuda.set_device(device)
    rank = dist.get_rank() if distributed else 0
    _seed_everything(args.seed + rank)

    settings = MethodSettings(epochs=args.epochs)
    experiment = _load_experiment_setup(args.experiment)(
        device=device,
        rank=rank,
        world_size=world_size,
        seed=args.seed,
    )
    for name in ("source_loader", "target_loader"):
        _check_distributed_loader(experiment[name], name, distributed)
    if args.adaptation == "ssda":
        _check_distributed_loader(experiment["variable_loader"], "variable_loader", distributed)
    validation_loader = experiment["validation_loader"] if args.adaptation == "ssda" else None
    if distributed and isinstance(getattr(validation_loader, "sampler", None), DistributedSampler):
        raise ValueError("validation_loader must cover the complete validation set on rank 0")

    cds_model = CDSXDA(experiment["network"], settings).to(device)
    model: CDSXDA | DistributedDataParallel = cds_model
    if distributed:
        model = DistributedDataParallel(cds_model, device_ids=[local_rank])
    optimizer = torch.optim.AdamW(
        model.parameters(),
        lr=settings.learning_rate,
        weight_decay=settings.weight_decay,
    )
    cache = PseudoLabelCache(
        int(experiment["target_size"]),
        settings.pseudo_confidence_threshold,
    )
    target_iterator = _cycle(experiment["target_loader"])
    variable_iterator = (
        _cycle(experiment["variable_loader"])
        if args.adaptation == "ssda"
        else None
    )
    source_dataset_size = _dataset_size(
        experiment,
        "source",
        experiment["source_loader"],
    )
    variable_dataset_size = (
        _dataset_size(experiment, "variable", experiment["variable_loader"])
        if args.adaptation == "ssda"
        else source_dataset_size
    )
    augmentation = RandomStreamingAugmentation(
        settings.uda_optional_probability,
        settings.uda_noise_std,
        settings.uda_elastic_base_amplitude,
    )
    scaler = torch.amp.GradScaler("cuda", enabled=True)
    checkpoint_path = Path(args.output)
    best_checkpoint_path = checkpoint_path.with_name("best.pt")
    if rank == 0:
        checkpoint_path.parent.mkdir(parents=True, exist_ok=True)
    best_validation_dice = float("-inf")

    epoch_iterator = tqdm(
        range(settings.epochs),
        desc="Training",
        disable=rank != 0,
        dynamic_ncols=True,
    )
    for epoch in epoch_iterator:
        for loader_name in ("source_loader", "target_loader", "variable_loader"):
            if loader_name in experiment:
                _set_epoch(experiment[loader_name], epoch)
        model.train()
        optimizer.zero_grad(set_to_none=True)
        accumulated = 0
        epoch_loss = 0.0
        batches = 0
        batch_iterator = tqdm(
            experiment["source_loader"],
            desc=f"Epoch {epoch + 1}",
            leave=False,
            disable=rank != 0,
            dynamic_ncols=True,
        )
        for source_batch in batch_iterator:
            target_batch = next(target_iterator)
            source_image, source_label = _labeled_batch(source_batch, device, settings.image_size)
            target_image = preprocess_image(target_batch["image"].to(device), settings.image_size)
            if args.adaptation == "ssda":
                variable_image, variable_label = _labeled_batch(
                    next(variable_iterator),
                    device,
                    settings.image_size,
                )
            else:
                variable_image, variable_label = augmentation(
                    source_image,
                    source_label,
                    target_image,
                )
            variable_image, variable_label, _ = cache.mix_variable_batch(
                variable_image,
                variable_label,
                variable_dataset_size,
            )
            with torch.autocast(device_type="cuda", dtype=torch.float16):
                losses = model(
                    source_image,
                    source_label,
                    variable_image,
                    variable_label,
                    target_image,
                    _identifiers(target_batch),
                    cache,
                    epoch,
                )
            scaler.scale(losses["total"]).backward()
            accumulated += 1
            if accumulated == settings.gradient_accumulation_steps:
                _optimizer_step(model, optimizer, scaler, accumulated)
                accumulated = 0
            epoch_loss += float(losses["total"].detach())
            batches += 1
            if rank == 0:
                batch_iterator.set_postfix(
                    loss=f"{epoch_loss / batches:.4f}",
                    refresh=False,
                )
        if accumulated:
            _optimizer_step(model, optimizer, scaler, accumulated)
        learning_rate = cosine_learning_rate(
            epoch + 1,
            settings.epochs,
            settings.learning_rate,
            settings.minimum_learning_rate,
        )
        for group in optimizer.param_groups:
            group["lr"] = learning_rate

        totals = torch.tensor([epoch_loss, float(batches)], device=device)
        if distributed:
            dist.reduce(totals, dst=0, op=dist.ReduceOp.SUM)
            dist.barrier()
        evaluation_model = model.module if isinstance(model, DistributedDataParallel) else model
        should_validate = validation_loader is not None and (
            (epoch + 1) % args.validation_every == 0 or epoch + 1 == settings.epochs
        )
        if rank == 0:
            mean_loss = totals[0].item() / max(1.0, totals[1].item())
            epoch_iterator.set_postfix(loss=f"{mean_loss:.4f}")
            if should_validate:
                validation_dice = _validate(
                    evaluation_model,
                    validation_loader,
                    device,
                    settings,
                    args.validation_mode,
                    args.seed,
                )
                tqdm.write(
                    f"epoch={epoch + 1:04d} "
                    f"validation_dice={validation_dice:.6f} "
                    f"mode={args.validation_mode}"
                )
                if validation_dice > best_validation_dice:
                    best_validation_dice = validation_dice
                    torch.save(
                        _checkpoint(
                            evaluation_model,
                            args.seed,
                            epoch,
                            best_validation_dice,
                            args.validation_mode,
                        ),
                        best_checkpoint_path,
                    )
        if distributed:
            dist.barrier()

    if rank == 0:
        evaluation_model = model.module if isinstance(model, DistributedDataParallel) else model
        torch.save(
            _checkpoint(
                evaluation_model,
                args.seed,
                settings.epochs - 1,
                best_validation_dice if validation_loader is not None else None,
                args.validation_mode if validation_loader is not None else None,
            ),
            checkpoint_path,
        )


def _gpu_indices(value: str) -> list[int]:
    try:
        indices = [int(item.strip()) for item in value.split(",") if item.strip()]
    except ValueError as error:
        raise ValueError("--gpus must be a comma-separated list of non-negative indices") from error
    if not indices or any(index < 0 for index in indices) or len(indices) != len(set(indices)):
        raise ValueError("--gpus must contain one or more distinct non-negative indices")
    return indices


def _run(local_rank: int, world_size: int, args: argparse.Namespace) -> None:
    os.environ["RANK"] = str(local_rank)
    os.environ["LOCAL_RANK"] = str(local_rank)
    os.environ["WORLD_SIZE"] = str(world_size)
    try:
        _train(local_rank, world_size, args)
    finally:
        if dist.is_available() and dist.is_initialized():
            dist.destroy_process_group()


def _parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser()
    parser.add_argument("--experiment", required=True)
    parser.add_argument("--seed", required=True, type=int)
    parser.add_argument("--gpus", required=True)
    parser.add_argument("--adaptation", choices=("ssda", "uda"), default="ssda")
    parser.add_argument("--epochs", type=int, default=500)
    parser.add_argument("--validation-every", type=int, default=25)
    parser.add_argument("--validation-mode", choices=("diffusion", "head"), default="diffusion")
    parser.add_argument("--output", default="checkpoint.pt")
    parser.add_argument("--master-address", default="127.0.0.1")
    parser.add_argument("--master-port", type=int, default=29500)
    args = parser.parse_args()
    if args.epochs < 1 or args.validation_every < 1:
        parser.error("--epochs and --validation-every must be positive")
    return args


def main() -> None:
    args = _parse_args()
    gpu_indices = _gpu_indices(args.gpus)
    os.environ["CUDA_VISIBLE_DEVICES"] = ",".join(str(index) for index in gpu_indices)
    external_world_size = int(os.environ.get("WORLD_SIZE", "1"))
    if external_world_size > 1:
        local_rank = int(os.environ["LOCAL_RANK"])
        try:
            _train(local_rank, external_world_size, args)
        finally:
            if dist.is_available() and dist.is_initialized():
                dist.destroy_process_group()
        return

    world_size = len(gpu_indices)
    if world_size == 1:
        _run(0, 1, args)
        return
    os.environ["MASTER_ADDR"] = args.master_address
    os.environ["MASTER_PORT"] = str(args.master_port)
    mp.spawn(_run, args=(world_size, args), nprocs=world_size, join=True)


if __name__ == "__main__":
    main()
