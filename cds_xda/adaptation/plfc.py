import math
from collections import OrderedDict
from dataclasses import dataclass

import torch
import torch.distributed as dist
from torch import Tensor


@dataclass
class PseudoLabelRecord:
    image: Tensor
    label: Tensor
    confidence: float


def _pixel_certainty(probabilities: Tensor, eps: float = 1e-8) -> Tensor:
    classes = probabilities.shape[1]
    stable = probabilities.clamp_min(eps)
    entropy = -(stable * stable.log()).sum(dim=1) / math.log(classes)
    return 1.0 - entropy


def pseudo_label_confidence(probabilities: Tensor, eps: float = 1e-8) -> Tensor:
    """PLFC global confidence is one minus normalized pixel entropy."""
    return _pixel_certainty(probabilities, eps).mean(dim=(1, 2))


def pseudo_label_qualification(
    probabilities: Tensor,
    threshold: float = 0.5,
    eps: float = 1e-8,
) -> tuple[Tensor, Tensor, Tensor]:
    certainty = _pixel_certainty(probabilities, eps)
    pseudo_labels = probabilities.argmax(dim=1)
    foreground = pseudo_labels > 0
    foreground_count = foreground.flatten(1).sum(dim=1)
    foreground_confidence = (certainty * foreground).flatten(1).sum(dim=1) / foreground_count.clamp_min(1)
    global_confidence = certainty.mean(dim=(1, 2))
    qualified = (
        (foreground_count > 0)
        & (global_confidence >= threshold)
        & (foreground_confidence >= threshold)
    )
    return global_confidence, foreground_confidence, qualified


class PseudoLabelCache:
    """Global FIFO cache with capacity floor(N_TU/2)."""

    def __init__(self, target_size: int, threshold: float = 0.5) -> None:
        if target_size < 1:
            raise ValueError("target_size must be positive")
        self.capacity = max(1, target_size // 2)
        self.threshold = threshold
        self._records: OrderedDict[str, PseudoLabelRecord] = OrderedDict()

    def __len__(self) -> int:
        return len(self._records)

    def _insert(self, sample_id: str, record: PseudoLabelRecord) -> None:
        if sample_id in self._records:
            del self._records[sample_id]
        self._records[sample_id] = record
        while len(self._records) > self.capacity:
            self._records.popitem(last=False)

    @torch.no_grad()
    def mix_variable_batch(
        self,
        images: Tensor,
        labels: Tensor,
        base_population: int,
    ) -> tuple[Tensor, Tensor, Tensor]:
        if base_population < 1:
            raise ValueError("base_population must be positive")
        if images.shape[0] != labels.shape[0]:
            raise ValueError("variable images and labels must share the batch dimension")
        selector = torch.zeros(images.shape[0], device=images.device, dtype=torch.bool)
        if not self._records or images.shape[0] == 0:
            return images, labels, selector
        cache_probability = len(self._records) / (base_population + len(self._records))
        selector = torch.rand(images.shape[0], device=images.device) < cache_probability
        sample_count = int(selector.sum().item())
        if sample_count == 0:
            return images, labels, selector
        records = list(self._records.values())
        indices = torch.randint(len(records), (sample_count,)).tolist()
        cached_images = torch.stack([records[index].image for index in indices]).to(
            device=images.device,
            dtype=images.dtype,
        )
        cached_labels = torch.stack([records[index].label for index in indices]).to(
            device=labels.device,
            dtype=labels.dtype,
        )
        if cached_images.shape[1:] != images.shape[1:] or cached_labels.shape[1:] != labels.shape[1:]:
            raise ValueError("cached and variable samples must have equal spatial shapes")
        mixed_images = images.clone()
        mixed_labels = labels.clone()
        mixed_images[selector] = cached_images
        mixed_labels[selector] = cached_labels
        return mixed_images, mixed_labels, selector

    @torch.no_grad()
    def _resolve(
        self,
        sample_ids: list[str] | tuple[str, ...],
        images: Tensor,
        labels: Tensor,
        confidence: Tensor,
        qualified: Tensor,
    ) -> tuple[Tensor, Tensor, Tensor]:
        resolved: list[Tensor] = []
        valid: list[bool] = []
        for index, sample_id in enumerate(sample_ids):
            key = str(sample_id)
            score = float(confidence[index].item())
            if bool(qualified[index].item()):
                label = labels[index].detach().cpu()
                self._insert(key, PseudoLabelRecord(images[index].detach().cpu(), label, score))
                resolved.append(label)
                valid.append(True)
            elif key in self._records:
                resolved.append(self._records[key].label)
                valid.append(True)
            else:
                resolved.append(labels[index].detach().cpu())
                valid.append(False)
        output = torch.stack(resolved).to(images.device)
        mask = torch.tensor(valid, device=images.device, dtype=torch.bool)
        return output, mask, confidence

    @staticmethod
    def _distributed() -> bool:
        return dist.is_available() and dist.is_initialized() and dist.get_world_size() > 1

    @staticmethod
    def _gather_tensor(value: Tensor) -> Tensor:
        gathered = [torch.empty_like(value) for _ in range(dist.get_world_size())]
        dist.all_gather(gathered, value.contiguous())
        return torch.cat(gathered, dim=0)

    @torch.no_grad()
    def resolve_and_update(
        self,
        sample_ids: list[str] | tuple[str, ...],
        images: Tensor,
        specified_probabilities: Tensor,
        imitation_probabilities: Tensor,
    ) -> tuple[Tensor, Tensor, Tensor]:
        if not self._distributed():
            average = 0.5 * (specified_probabilities + imitation_probabilities)
            confidence, _, qualified = pseudo_label_qualification(average, self.threshold)
            labels = average.argmax(dim=1)
            return self._resolve(
                sample_ids,
                images,
                labels,
                confidence,
                qualified,
            )

        local_batch = len(sample_ids)
        if not (
            images.shape[0]
            == specified_probabilities.shape[0]
            == imitation_probabilities.shape[0]
            == local_batch
        ):
            raise ValueError("PLFC inputs must share the batch dimension")
        size = torch.tensor([local_batch], device=images.device, dtype=torch.long)
        sizes = [torch.zeros_like(size) for _ in range(dist.get_world_size())]
        dist.all_gather(sizes, size)
        if any(int(value.item()) != local_batch for value in sizes):
            raise RuntimeError("PLFC requires equal per-rank batches")

        gathered_ids: list[list[str] | None] = [None for _ in range(dist.get_world_size())]
        dist.all_gather_object(gathered_ids, [str(value) for value in sample_ids])
        global_ids = [item for rank_ids in gathered_ids for item in (rank_ids or [])]
        global_images = self._gather_tensor(images.detach())
        global_specified = self._gather_tensor(specified_probabilities.detach())
        global_imitation = self._gather_tensor(imitation_probabilities.detach())
        global_batch = global_images.shape[0]

        if dist.get_rank() == 0:
            average = 0.5 * (global_specified + global_imitation)
            confidence, _, qualified = pseudo_label_qualification(average, self.threshold)
            labels = average.argmax(dim=1)
        else:
            labels = torch.empty(
                (global_batch, *global_images.shape[-2:]),
                device=images.device,
                dtype=torch.long,
            )
            confidence = torch.empty(global_batch, device=images.device, dtype=images.dtype)
            qualified = torch.empty(global_batch, device=images.device, dtype=torch.bool)

        dist.broadcast(labels, src=0)
        dist.broadcast(confidence, src=0)
        dist.broadcast(qualified, src=0)
        global_labels, global_valid, global_confidence = self._resolve(
            global_ids,
            global_images,
            labels,
            confidence,
            qualified,
        )
        start = dist.get_rank() * local_batch
        stop = start + local_batch
        return global_labels[start:stop], global_valid[start:stop], global_confidence[start:stop]
