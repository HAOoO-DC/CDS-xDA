import argparse
import importlib
from collections.abc import Callable, Mapping
from typing import Any

import torch
from torch import Tensor
from tqdm.auto import tqdm

from cds_xda.data.preprocessing import preprocess_image
from cds_xda.method import CDSXDA
from cds_xda.settings import MethodSettings


def _load_experiment_setup(specification: str) -> Callable[..., Mapping[str, Any]]:
    module_name, function_name = specification.split(":", maxsplit=1)
    module = importlib.import_module(module_name)
    return getattr(module, function_name)


def _identifiers(batch: Mapping[str, Any]) -> list[str]:
    identifiers = batch["id"]
    if isinstance(identifiers, Tensor):
        return [str(value.item()) for value in identifiers]
    return [str(value) for value in identifiers]


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--experiment", required=True)
    parser.add_argument("--checkpoint", required=True)
    parser.add_argument("--device", default="cuda")
    args = parser.parse_args()

    device = torch.device(args.device)
    settings = MethodSettings()
    experiment = _load_experiment_setup(args.experiment)(device=device)
    model = CDSXDA(experiment["network"], settings).to(device)
    checkpoint_state = torch.load(args.checkpoint, map_location=device, weights_only=True)
    model.load_state_dict(checkpoint_state["model"], strict=True)
    model.eval()

    with torch.inference_mode():
        for batch in tqdm(
            experiment["loader"],
            desc="Inference",
            dynamic_ncols=True,
        ):
            image = preprocess_image(batch["image"].to(device), settings.image_size)
            prediction = model.sample(image, show_progress=True)
            prediction = (prediction >= 0.5).long()
            experiment["write_prediction"](_identifiers(batch), prediction.cpu())


if __name__ == "__main__":
    main()
