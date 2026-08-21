import torch
import torch.nn.functional as F
from torch import Tensor


def labels_to_one_hot(labels: Tensor, num_classes: int) -> Tensor:
    if labels.ndim == 4 and labels.shape[1] == 1:
        labels = labels[:, 0]
    return F.one_hot(labels.long(), num_classes).permute(0, 3, 1, 2).float()


def dice_loss(probabilities: Tensor, targets: Tensor, eps: float = 1e-6) -> Tensor:
    dimensions = (0, 2, 3)
    intersection = (probabilities * targets).sum(dim=dimensions)
    denominator = probabilities.sum(dim=dimensions) + targets.sum(dim=dimensions)
    return 1.0 - ((2.0 * intersection + eps) / (denominator + eps)).mean()


def segmentation_loss(logits: Tensor, labels: Tensor) -> Tensor:
    """Eq. (2): equally weighted Dice and BCE."""
    with torch.autocast(device_type=logits.device.type, enabled=False):
        targets = labels_to_one_hot(labels, logits.shape[1]).float()
        probabilities = logits.float().softmax(dim=1)
        bce = F.binary_cross_entropy(probabilities.clamp(1e-7, 1.0 - 1e-7), targets)
        return 0.5 * dice_loss(probabilities, targets) + 0.5 * bce


def ciica_imitation_loss(imitation_logits: Tensor, specified_logits: Tensor) -> Tensor:
    """Eq. (4): cross-path imitation from detached hard predictions."""
    pseudo_label = specified_logits.detach().argmax(dim=1)
    return segmentation_loss(imitation_logits, pseudo_label)


def ciica_consistency_loss(
    specified_logits: Tensor,
    imitation_logits: Tensor,
    mu: float = 0.1,
) -> Tensor:
    """Eq. (6): Frobenius and smoothed L2,1 consistency."""
    specified = specified_logits.softmax(dim=1)
    imitation = imitation_logits.softmax(dim=1)
    difference = specified - imitation
    classes = difference.shape[1]
    frobenius = difference.square().sum(dim=(1, 2, 3)) / classes
    row_norm = torch.sqrt(difference.square().sum(dim=3) + mu * mu) - mu
    l21 = row_norm.sum(dim=(1, 2)) / classes
    return 0.5 * frobenius.mean() + 0.5 * l21.mean()
