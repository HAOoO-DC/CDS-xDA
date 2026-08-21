import math


def cosine_learning_rate(
    completed_epochs: int,
    total_epochs: int,
    initial: float = 2e-4,
    minimum: float = 1e-6,
) -> float:
    progress = min(1.0, max(0.0, completed_epochs / total_epochs))
    return minimum + 0.5 * (initial - minimum) * (1.0 + math.cos(math.pi * progress))


def epoch_adaptive_weight(
    epoch: int,
    maximum: float,
    start: int = 25,
    saturation: int = 75,
    mu: float = 75.0,
    sigma: float = 15.0,
) -> float:
    if epoch < start:
        return 0.0
    if epoch < saturation:
        return maximum * math.exp(-((epoch - mu) ** 2) / (2.0 * sigma * sigma))
    return maximum
