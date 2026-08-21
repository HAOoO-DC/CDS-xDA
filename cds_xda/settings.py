from dataclasses import dataclass


@dataclass(frozen=True)
class MethodSettings:
    num_classes: int = 2
    mask_channels: int = 1
    filters: tuple[int, ...] = (32, 64, 128, 256, 512)
    time_dim: int = 256
    timesteps: int = 1000
    beta_schedule: str = "cosine"
    cosine_s: float = 0.008
    pdmg_start_epoch: int = 25
    pdmg_end_epoch: int = 275
    pdmg_p_max: float = 0.5
    pdmg_overlap_threshold: int = 400
    pdmg_neighborhood: int = 5
    pdmg_block_size: int = 7
    pseudo_confidence_threshold: float = 0.5
    consistency_mu: float = 0.1
    lambda_imitation_max: float = 0.4
    lambda_consistency_max: float = 0.02
    lambda_feature_max: float = 1.0
    weight_mu: float = 75.0
    weight_sigma: float = 15.0
    feature_max_samples: int = 256
    feature_temperature: float = 1.0
    image_size: int = 192
    epochs: int = 500
    learning_rate: float = 2e-4
    minimum_learning_rate: float = 1e-6
    weight_decay: float = 1e-4
    gradient_accumulation_steps: int = 4
    uda_optional_probability: float = 0.5
    uda_noise_std: float = 0.03
    uda_elastic_base_amplitude: float = 0.04
