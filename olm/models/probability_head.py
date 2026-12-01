"""Joint four-dimensional Gaussian mixture over encoded candle coordinates."""

from __future__ import annotations

from dataclasses import dataclass
import math

import torch
from torch import nn
from torch.nn import functional as F

DIM = 4
N_TRIL = DIM * (DIM + 1) // 2


@dataclass
class MixtureOutput:
    logits: torch.Tensor          # (B, K)
    loc: torch.Tensor             # (B, K, 4)
    scale_tril: torch.Tensor      # (B, K, 4, 4)
    family: str = "gaussian"
    df: torch.Tensor | None = None  # (B, K), Student-t degrees of freedom

    def component_probs(self) -> torch.Tensor:
        return torch.softmax(self.logits, dim=-1)

    def _flattened(self) -> "MixtureOutput":
        """Collapse arbitrary leading (batch, time) dimensions to one batch axis."""
        leading = self.loc.shape[:-2]
        return MixtureOutput(
            logits=self.logits.reshape(-1, self.logits.shape[-1]),
            loc=self.loc.reshape(-1, self.loc.shape[-2], DIM),
            scale_tril=self.scale_tril.reshape(-1, self.scale_tril.shape[-3], DIM, DIM),
            family=self.family,
            df=self.df.reshape(-1, self.df.shape[-1]) if self.df is not None else None,
        )

    def _student_t_log_prob(self, x: torch.Tensor) -> torch.Tensor:
        if self.df is None:
            raise ValueError("Student-t mixture requires df")
        diff = x.unsqueeze(1) - self.loc
        solved = torch.linalg.solve_triangular(self.scale_tril, diff.unsqueeze(-1), upper=False).squeeze(-1)
        maha = (solved * solved).sum(dim=-1)
        logdet = torch.log(torch.diagonal(self.scale_tril, dim1=-2, dim2=-1)).sum(dim=-1)
        df = self.df.clamp_min(2.05)
        log_norm = (
            torch.lgamma((df + DIM) / 2.0)
            - torch.lgamma(df / 2.0)
            - 0.5 * DIM * torch.log(df * torch.pi)
            - logdet
        )
        return log_norm - 0.5 * (df + DIM) * torch.log1p(maha / df)

    def log_prob(self, x: torch.Tensor) -> torch.Tensor:
        """Joint log p(x); leading dimensions are preserved."""
        if x.shape[-1] != DIM:
            raise ValueError(f'expected last dimension {DIM}, got {tuple(x.shape)}')
        leading = tuple(self.loc.shape[:-2])
        if tuple(x.shape[:-1]) != leading:
            raise ValueError(f'expected leading shape {leading}, got {tuple(x.shape[:-1])}')
        if self.loc.ndim > 3:
            return self._flattened().log_prob(x.reshape(-1, DIM)).reshape(leading)
        if self.family == "student_t":
            log_component = self._student_t_log_prob(x)
        else:
            component = torch.distributions.MultivariateNormal(
                loc=self.loc, scale_tril=self.scale_tril, validate_args=False
            )
            log_component = component.log_prob(x.unsqueeze(1))
        log_weights = torch.log_softmax(self.logits, dim=-1)
        return torch.logsumexp(log_weights + log_component, dim=-1)

    def mean(self) -> torch.Tensor:
        leading = self.loc.shape[:-2]
        flat = self._flattened() if self.loc.ndim > 3 else self
        weights = flat.component_probs().unsqueeze(-1)
        value = (weights * flat.loc).sum(dim=1)
        return value.reshape(*leading, DIM)

    def dominant_index(self) -> torch.Tensor:
        """Index of the highest-weight mixture component."""
        return self.component_probs().argmax(dim=-1)

    def dominant_mean(self) -> torch.Tensor:
        """Mean of the highest-weight component; leading dimensions preserved.

        This is a robust point estimate, not the mixture expectation: a tiny
        far-away component can otherwise dominate the mixture mean in price space.
        """
        leading = self.loc.shape[:-2]
        flat = self._flattened() if self.loc.ndim > 3 else self
        index = flat.dominant_index()
        value = flat.loc[torch.arange(flat.loc.shape[0], device=flat.loc.device), index]
        return value.reshape(*leading, DIM)

    def sample(self, generator: torch.Generator | None = None) -> torch.Tensor:
        """Draw one sample per leading row; leading dimensions preserved."""
        leading = self.loc.shape[:-2]
        flat = self._flattened() if self.loc.ndim > 3 else self
        probs = flat.component_probs()
        index = torch.multinomial(probs, 1, generator=generator).squeeze(-1)
        loc = flat.loc[torch.arange(len(index)), index]
        tril = flat.scale_tril[torch.arange(len(index)), index]
        noise = torch.randn(loc.shape, generator=generator, dtype=loc.dtype, device=loc.device)
        value = loc + torch.einsum('bij,bj->bi', tril, noise)
        if flat.family == "student_t" and flat.df is not None:
            df = flat.df[torch.arange(len(index)), index].clamp_min(2.05)
            chi2 = torch.distributions.Gamma(df / 2.0, 0.5).sample()
            # Numerical tail guard: a single chi-square draw extremely close to
            # zero can otherwise create a 1e11-wide diagnostic interval.  The
            # cap is applied to sampling only, never to the likelihood.
            scale = torch.sqrt(df / chi2.clamp_min(1e-12)).clamp_max(2.5).unsqueeze(-1)
            # Student-t is loc + scale * L z; scaling the whole vector would
            # incorrectly move the component mean toward the origin.
            value = loc + (value - loc) * scale
        return value.reshape(*leading, DIM)

    def sample_many(self, n: int, generator: torch.Generator | None = None) -> torch.Tensor:
        """Draw n samples per row; shape leading + (n, 4)."""
        return torch.stack([self.sample(generator) for _ in range(n)], dim=-2)


class MixtureDensityHead(nn.Module):
    def __init__(self, d_model: int, n_components: int = 4, min_scale: float = 1e-4,
                 dropout: float = 0.0, family: str = "gaussian", init_df: float = 6.0,
                 covariance: str = "full", init_scale: float = 0.8) -> None:
        super().__init__()
        if family not in ("gaussian", "student_t"):
            raise ValueError("family must be gaussian or student_t")
        if covariance not in ("full", "diagonal"):
            raise ValueError("covariance must be full or diagonal")
        if init_scale <= min_scale:
            raise ValueError("init_scale must exceed min_scale")
        self.n_components = n_components
        self.min_scale = float(min_scale)
        self.family = family
        self.covariance = covariance
        self.init_scale = float(init_scale)
        self.init_df = float(init_df)
        self._df_offset = 2.05
        extra = 1 if family == "student_t" else 0
        self.net = nn.Sequential(
            nn.LayerNorm(d_model),
            nn.Linear(d_model, d_model),
            nn.GELU(),
            nn.Dropout(dropout),
            nn.Linear(d_model, n_components * (1 + DIM + N_TRIL + extra)),
        )
        # A neutral output head prevents the random initial covariance from
        # producing enormous negative log-likelihoods at step zero.
        final = self.net[-1]
        nn.init.normal_(final.weight, mean=0.0, std=0.02)
        nn.init.zeros_(final.bias)
        tril = torch.tril_indices(DIM, DIM)
        self.register_buffer('tril_index', tril, persistent=False)
        diagonal = torch.tensor([0, 2, 5, 9], dtype=torch.long)
        self.register_buffer('diagonal_positions', diagonal, persistent=False)
        self.register_buffer('diagonal_index', torch.arange(DIM), persistent=False)

    def forward(self, hidden: torch.Tensor) -> MixtureOutput:
        leading = hidden.shape[:-1]
        extra = 1 if self.family == "student_t" else 0
        raw = self.net(hidden).view(*leading, self.n_components, 1 + DIM + N_TRIL + extra)
        logits = raw[..., 0]
        loc = raw[..., 1 : 1 + DIM]
        tril_raw = raw[..., 1 + DIM : 1 + DIM + N_TRIL]
        tril = torch.zeros(
            *leading, self.n_components, DIM, DIM, dtype=hidden.dtype, device=hidden.device
        )
        rows, cols = self.tril_index
        tril[..., rows, cols] = tril_raw
        if self.covariance == "diagonal":
            tril = tril * torch.eye(DIM, dtype=hidden.dtype, device=hidden.device)
        diag_raw = tril_raw[..., self.diagonal_positions]
        offset = math.log(math.expm1(self.init_scale - self.min_scale))
        tril[..., self.diagonal_index, self.diagonal_index] = (
            F.softplus(diag_raw + offset) + self.min_scale
        )
        df = None
        if self.family == "student_t":
            raw_df = raw[..., 1 + DIM + N_TRIL]
            offset = math.log(math.expm1(self.init_df - self._df_offset))
            df = self._df_offset + F.softplus(raw_df + offset)
        return MixtureOutput(logits=logits, loc=loc, scale_tril=tril, family=self.family, df=df)

    @staticmethod
    def candle_space_log_prob(model_log_prob: torch.Tensor, model_coords: torch.Tensor) -> torch.Tensor:
        """Convert log p(a_u, a_d) to log p(u, d) with the Jacobian correction.

        u = softplus(a_u) - eps, so du/da_u = sigmoid(a_u) and
        p(u) = p(a_u) / sigmoid(a_u), hence
        log p(u) = log p(a_u) - log sigmoid(a_u).  The normalizer and the full
        price-space Jacobian are handled by olm.multitask.scoring.
        """
        log_scale = F.logsigmoid(model_coords[..., 2:4])
        return model_log_prob - log_scale.sum(dim=-1)
