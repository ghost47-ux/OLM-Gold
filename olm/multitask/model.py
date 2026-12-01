"""One shared causal backbone with independent M5 and M15 mixture heads."""

from __future__ import annotations

from dataclasses import asdict

import torch
from torch import nn

from olm.models.candle_encoder import CandleEncoder
from olm.models.probability_head import MixtureDensityHead, MixtureOutput
from olm.models.structured_head import StructuredCandleHead, StructuredMixtureOutput
from olm.models.temporal_encoder import TemporalEncoder
from olm.models.transformer import CausalTransformer, sinusoidal_positions


class MultiTaskOLM(nn.Module):
    """Shared representation engine; independent task-specific output heads.

    Task batches contain only their own timeframe sequence.  H1/H4 are a frozen
    prefix captured at the first input candle; they contain no future M5/M15
    target or parent information.  There is deliberately no parent-child path.
    """

    def __init__(self, config, temporal_dim: int) -> None:
        super().__init__()
        self.config = config
        self.temporal_dim = int(temporal_dim)
        d = int(config.d_model)
        self.candle_encoder = CandleEncoder(d, config.dropout)
        self.temporal_encoder = TemporalEncoder(self.temporal_dim, d, config.dropout)
        self.timeframe_embedding = nn.Embedding(4, d)
        self.trunk = CausalTransformer(d, config.n_heads, config.d_ff, config.n_layers, config.dropout)
        self.m5_adapter = nn.LayerNorm(d)
        self.m15_adapter = nn.LayerNorm(d)
        if config.head_type == "structured":
            head_factory = lambda: StructuredCandleHead(
                d, config.signed_components, config.wick_components,
                config.signed_init_g, config.signed_init_b, config.signed_min_scale,
                config.wick_mean_init, config.wick_min_shape, config.dropout,
                config.wick_zero_prob_init, wick_ladder=config.wick_ladder,
            )
        else:
            head_factory = lambda: MixtureDensityHead(
                d, config.n_components, config.min_scale, config.dropout, config.family,
                config.init_df, config.covariance, config.init_scale,
            )
        self.m5_head = head_factory()
        self.m15_head = head_factory()

    def _tokens(self, candles: torch.Tensor, temporal: torch.Tensor, timeframe_id: int, start: int) -> torch.Tensor:
        # start offsets the sinusoidal positions so H4 -> H1 -> sequence remains
        # a single chronological token stream.
        length = candles.shape[1]
        x = self.candle_encoder(candles)
        x = x + self.temporal_encoder(temporal)
        tf = self.timeframe_embedding(torch.full((length,), int(timeframe_id), dtype=torch.long, device=candles.device))
        x = x + tf.unsqueeze(0)
        positions = sinusoidal_positions(start + length, x.shape[-1], device=x.device)[start:]
        x = x + positions.unsqueeze(0)
        return x

    def forward_task(self, batch: dict[str, torch.Tensor], task: str) -> MixtureOutput | StructuredMixtureOutput:
        if task not in ("m5", "m15"):
            raise ValueError("task must be m5 or m15")
        x = batch["x"]
        h1 = batch["h1"]
        h4 = batch["h4"]
        h4_tokens = self._tokens(h4, batch["h4_temporal"], 3, 0)
        h1_tokens = self._tokens(h1, batch["h1_temporal"], 2, h4.shape[1])
        x_tokens = self._tokens(x, batch["x_temporal"], 0 if task == "m5" else 1, h4.shape[1] + h1.shape[1])
        x_tokens = (self.m5_adapter if task == "m5" else self.m15_adapter)(x_tokens)
        tokens = torch.cat([h4_tokens, h1_tokens, x_tokens], dim=1)
        hidden = self.trunk(tokens)[:, h4.shape[1] + h1.shape[1]:]
        head = self.m5_head if task == "m5" else self.m15_head
        return head(hidden)

    def forward(self, batch: dict[str, torch.Tensor]) -> dict[str, MixtureOutput]:
        return {"m5": self.forward_task(batch, "m5"), "m15": self.forward_task(batch, "m15")}

    def task_parameters(self, task: str) -> list[nn.Parameter]:
        return list((self.m5_head if task == "m5" else self.m15_head).parameters())

    def shared_parameters(self) -> list[nn.Parameter]:
        head_ids = {id(p) for p in self.m5_head.parameters()} | {id(p) for p in self.m15_head.parameters()}
        return [p for p in self.parameters() if id(p) not in head_ids]

    def parameter_count(self) -> int:
        return sum(p.numel() for p in self.parameters() if p.requires_grad)

    def config_dict(self) -> dict:
        payload = asdict(self.config)
        payload["temporal_dim"] = self.temporal_dim
        return payload


def build_multitask_model(config, temporal_dim: int) -> MultiTaskOLM:
    model = MultiTaskOLM(config, temporal_dim)
    if not any(True for _ in model.parameters()):
        raise RuntimeError("model has no trainable parameters")
    return model


def sequence_log_prob(output, target: torch.Tensor) -> torch.Tensor:
    """Target (B,T,4), output leading (B,T,K,...) -> (B,T)."""
    if hasattr(output, "log_prob_candle"):
        return output.log_prob_candle(target)
    b, t = target.shape[:2]
    flat = MixtureOutput(
        logits=output.logits.reshape(b * t, -1),
        loc=output.loc.reshape(b * t, output.loc.shape[-2], 4),
        scale_tril=output.scale_tril.reshape(b * t, output.scale_tril.shape[-3], 4, 4),
        family=output.family,
        df=output.df.reshape(b * t, -1) if output.df is not None else None,
    )
    return flat.log_prob(target.reshape(b * t, 4)).reshape(b, t)


def sequence_mean(output) -> torch.Tensor:
    return output.mean()