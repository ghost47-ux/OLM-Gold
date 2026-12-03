"""Configuration for the independent M5/M15 multi-task experiment."""

from __future__ import annotations

from dataclasses import asdict, dataclass, fields


@dataclass
class MultiTaskConfig:
    data_root: str = "data"
    source: str = "twelvedata"
    m5_window: int = 32
    m15_window: int = 16
    h1_context: int = 32
    h4_context: int = 16
    train_fraction: float = 0.70
    val_fraction: float = 0.15
    weekday_only: bool = True
    # Kept for checkpoint compatibility; dense blocks ignore these strides.
    train_stride: int = 8
    val_stride: int = 0
    d_model: int = 128
    n_layers: int = 4
    n_heads: int = 4
    d_ff: int = 384
    dropout: float = 0.0
    # "gaussian" preserves the reference joint mixture; "structured" selects
    # the signed-GMM + conditional hurdle-Gamma factorization.
    head_type: str = "gaussian"
    n_components: int = 4
    signed_components: int = 4
    wick_components: int = 2
    signed_init_g: float = 2.5e-4
    signed_init_b: float = 8.0e-4
    signed_min_scale: float = 1e-4
    wick_mean_init: float = 2.0e-4
    wick_min_shape: float = 0.05
    wick_zero_prob_init: float = 0.12
    # Optional component ladder for the conditional Gamma mixture.  It gives
    # the mixture a near-zero, sharply peaked component and a broad tail
    # component at initialization instead of starting every component at the
    # same shape and mean.  Off by default so older checkpoints retain their
    # exact parameterization.
    wick_ladder: bool = False
    family: str = "gaussian"
    min_scale: float = 0.05
    init_scale: float = 0.80
    covariance: str = "full"
    init_df: float = 6.0
    # Auxiliary proper score.  NLL remains the dominant density objective;
    # CRPS=0.1 nudges interval shape without overwhelming the likelihood.
    crps_weight: float = 0.10
    # Directional three-class Brier auxiliary (olm/multitask/directional_loss.py).
    # 0.0 disables it: the objective is then identical to the original
    # corrected joint OHLC NLL. Chosen from measured gradient norms so the
    # auxiliary contributes ~5-10% of the signed distribution's signal.
    direction_weight: float = 0.0
    lambda_m5: float = 0.5
    lambda_m15: float = 0.5
    seed: int = 7
    batch_size: int = 32
    m15_batch_size: int = 21
    eval_batch_size: int = 128
    epochs: int = 8
    max_steps: int = 0
    lr: float = 1e-4
    weight_decay: float = 0.01
    # A high safety threshold, not a routine gradient-normalization step.
    # Set to 0 to disable clipping entirely.
    grad_clip: float = 50.0
    warmup_steps: int = 300
    min_lr_ratio: float = 0.05
    patience: int = 3
    min_delta: float = 1e-4
    eval_samples: int = 128
    diag_every: int = 50
    log_every: int = 20
    checkpoint_every_steps: int = 50
    threads: int = 2
    out_root: str = "artifacts/multitask_dense"
    run_name: str = "independent_m5_m15"

    def __post_init__(self) -> None:
        if self.m5_window < 4 or self.m15_window < 4:
            raise ValueError("window must be at least 4 candles")
        if self.head_type not in ("gaussian", "structured"):
            raise ValueError("head_type must be gaussian or structured")
        if self.family not in ("gaussian", "student_t"):
            raise ValueError("family must be gaussian or student_t")
        if self.covariance not in ("full", "diagonal"):
            raise ValueError("covariance must be full or diagonal")
        if self.d_model % self.n_heads:
            raise ValueError("d_model must be divisible by n_heads")
        self.data_root = str(self.data_root)

    def validate(self) -> None:
        if self.m5_window < 4 or self.m15_window < 4:
            raise ValueError("windows must be at least 4 candles")
        if self.h1_context < 1 or self.h4_context < 1:
            raise ValueError("H1/H4 context must be non-empty")
        if self.head_type not in ("gaussian", "structured"):
            raise ValueError("head_type must be gaussian or structured")
        if self.family not in ("gaussian", "student_t"):
            raise ValueError("family must be gaussian or student_t")
        if self.covariance not in ("full", "diagonal"):
            raise ValueError("covariance must be full or diagonal")
        if self.init_scale <= self.min_scale:
            raise ValueError("init_scale must exceed min_scale")
        if self.crps_weight < 0:
            raise ValueError("crps_weight must be non-negative")
        if self.crps_weight > 0 and self.family != "gaussian":
            raise ValueError("closed-form CRPS auxiliary requires Gaussian family")
        if self.head_type == "structured" and self.crps_weight > 0:
            raise ValueError("structured head currently trains on NLL; set crps_weight=0")
        if self.signed_components < 1 or self.wick_components < 1:
            raise ValueError("structured component counts must be positive")
        if self.wick_min_shape <= 0:
            raise ValueError("wick_min_shape must be positive")
        if self.d_model % self.n_heads:
            raise ValueError("d_model must be divisible by n_heads")
        if self.init_df <= 2.05:
            raise ValueError("Student-t init_df must exceed 2.05")
        if self.grad_clip < 0:
            raise ValueError("grad_clip must be non-negative")
        if self.batch_size < 1 or self.m15_batch_size < 1 or self.eval_batch_size < 1:
            raise ValueError("batch sizes must be positive")

    def to_dict(self) -> dict:
        return asdict(self)

def config_from_checkpoint(payload: dict, base: MultiTaskConfig | None = None, **overrides) -> MultiTaskConfig:
    """Build a config whose architecture matches a checkpoint payload.

    The stored ``model_config`` wins over the caller defaults, while explicit
    data/evaluation overrides are applied last. This prevents loading a
    Gaussian checkpoint with a Student-t default and getting a head size
    mismatch.
    """
    valid = {field.name for field in fields(MultiTaskConfig)}
    params = base.to_dict() if base is not None else {}
    stored = payload.get("model_config") or {}
    params.update({key: value for key, value in stored.items() if key in valid})
    params.update(overrides)
    config = MultiTaskConfig(**params)
    config.validate()
    return config