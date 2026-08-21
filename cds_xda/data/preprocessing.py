import torch
import torch.nn.functional as F
from torch import Tensor


def preprocess_image(
    image: Tensor,
    size: int = 192,
) -> Tensor:
    if image.ndim == 3:
        image = image[:, None]
    input_dtype = image.dtype
    image = image.float()
    if input_dtype != torch.bool and not input_dtype.is_floating_point:
        image = image / float(torch.iinfo(input_dtype).max)
    if image.shape[1] not in (1, 3, 4) and image.shape[-1] in (1, 3, 4):
        image = image.permute(0, 3, 1, 2)
    if image.shape[1] in (3, 4):
        weights = image.new_tensor((0.299, 0.587, 0.114)).view(1, 3, 1, 1)
        image = (image[:, :3] * weights).sum(dim=1, keepdim=True)
    elif image.shape[1] != 1:
        raise ValueError("images must contain one grayscale channel or three RGB channels")
    return F.interpolate(image, size=(size, size), mode="bilinear", align_corners=False)


def preprocess_label(label: Tensor, size: int = 192) -> Tensor:
    if label.ndim == 3:
        label = label[:, None]
    resized = F.interpolate(label.float(), size=(size, size), mode="nearest")
    return resized[:, 0].long()
