"""1D Spectral Transformer Foundation Model (Masked Spectral Autoencoder)."""

import math
from typing import Tuple

import torch
import torch.nn as nn


def sample_spectral_mask(
    valid_mask: torch.Tensor,
    min_ratio: float = 0.15,
    max_ratio: float = 0.30,
    span_frac: float = 0.65,
    max_span_len: int = 5,
) -> torch.Tensor:
    """Sample a hybrid span + point binary mask over valid channels only.

    Args:
        valid_mask: Boolean tensor of shape (B, L) where True marks usable channels.
        min_ratio: Minimum fraction of valid channels to mask per spectrum.
        max_ratio: Maximum fraction of valid channels to mask per spectrum.
        span_frac: Fraction of the mask budget allocated to contiguous spans (2..max_span_len).
        max_span_len: Maximum span width in channels.

    Returns:
        Boolean tensor mae_mask of shape (B, L), strictly a subset of valid_mask.
    """
    bsz, seq_len = valid_mask.shape
    device = valid_mask.device

    # Per-sample target mask ratio in [min_ratio, max_ratio]
    ratios = torch.empty((bsz, 1), device=device).uniform_(min_ratio, max_ratio)

    # 1) Contiguous span masking to prevent trivial local linear interpolation
    span_mask = torch.zeros((bsz, seq_len), dtype=torch.bool, device=device)
    n_spans = max(1, int(round((seq_len * 0.22 * span_frac) / 3.5)))
    for _ in range(n_spans):
        starts = torch.randint(0, seq_len, (bsz, 1), device=device)
        widths = torch.randint(2, max_span_len + 1, (bsz, 1), device=device)
        pos = torch.arange(seq_len, device=device).unsqueeze(0)
        span_mask |= (pos >= starts) & (pos < starts + widths)

    # 2) Independent channel masking for the remaining budget
    point_prob = ratios * (1.0 - span_frac)
    point_mask = torch.rand((bsz, seq_len), device=device) < point_prob

    mae_mask = (span_mask | point_mask) & valid_mask

    # Guard: ensure at least 1 valid channel stays unmasked and at least 1 is masked
    n_valid = valid_mask.sum(dim=1)
    n_masked = mae_mask.sum(dim=1)
    too_many = (n_masked >= n_valid) & (n_valid > 1)
    if too_many.any():
        # Unmask the first valid channel for rows that accidentally masked everything
        first_valid = valid_mask[too_many].float().argmax(dim=1)
        mae_mask[too_many, first_valid] = False

    too_few = (n_masked == 0) & (n_valid > 1)
    if too_few.any():
        first_valid = valid_mask[too_few].float().argmax(dim=1)
        mae_mask[too_few, first_valid] = True

    return mae_mask


class WavenumberPositionalEncoding(nn.Module):
    """Continuous Fourier positional encoding anchored to physical wavenumbers (cm^-1)."""

    def __init__(self, d_model: int, wavenumbers: torch.Tensor):
        super().__init__()
        assert d_model % 2 == 0, "d_model must be even for sinusoidal encoding."
        wn_min = float(wavenumbers.min())
        wn_max = float(wavenumbers.max())
        wn_norm = (wavenumbers.float() - wn_min) / max(wn_max - wn_min, 1e-6)  # [0, 1]

        half = d_model // 2
        freqs = torch.exp(torch.linspace(0.0, math.log(64.0), half)) * math.pi
        angles = wn_norm.unsqueeze(1) * freqs.unsqueeze(0)  # (L, d_model/2)
        pe = torch.cat([torch.sin(angles), torch.cos(angles)], dim=-1)  # (L, d_model)

        self.register_buffer("pe", pe.unsqueeze(0))  # (1, L, d_model)
        self.proj = nn.Linear(d_model, d_model)

    def forward(self) -> torch.Tensor:
        return self.proj(self.pe)


class SpectralFoundationModel(nn.Module):
    """1D Transformer Masked Spectral Autoencoder for broadband FTIR spectra."""

    def __init__(
        self,
        wavenumbers: torch.Tensor,
        d_model: int = 128,
        nhead: int = 4,
        num_layers: int = 4,
        dim_feedforward: int = 384,
        dropout: float = 0.1,
        abs_mean: float = 0.027,
        abs_std: float = 0.085,
    ):
        super().__init__()
        self.n_channels = int(wavenumbers.numel())
        self.d_model = d_model
        self.embed_dim = d_model * 3  # [CLS] + masked_mean + masked_max

        # Normalization buffers for absorption fraction A = 1 - T
        self.register_buffer("wavenumbers", wavenumbers.float())
        self.register_buffer("abs_mean", torch.tensor(float(abs_mean), dtype=torch.float32))
        self.register_buffer("abs_std", torch.tensor(float(abs_std), dtype=torch.float32))

        # Per-channel input projection (strictly channel-local before masking)
        self.value_embed = nn.Sequential(
            nn.Linear(1, d_model),
            nn.GELU(),
            nn.Linear(d_model, d_model),
        )
        self.mask_token = nn.Parameter(torch.zeros(1, 1, d_model))
        self.cls_token = nn.Parameter(torch.zeros(1, 1, d_model))
        self.pos_enc = WavenumberPositionalEncoding(d_model, wavenumbers)

        encoder_layer = nn.TransformerEncoderLayer(
            d_model=d_model,
            nhead=nhead,
            dim_feedforward=dim_feedforward,
            dropout=dropout,
            activation="gelu",
            batch_first=True,
            norm_first=True,
        )
        self.encoder = nn.TransformerEncoder(
            encoder_layer,
            num_layers=num_layers,
            norm=nn.LayerNorm(d_model),
            enable_nested_tensor=False,
        )

        # Lightweight spectral reconstruction head (predicts normalized absorption)
        self.recon_head = nn.Sequential(
            nn.Linear(d_model, d_model),
            nn.GELU(),
            nn.Linear(d_model, 1),
        )

        nn.init.normal_(self.mask_token, std=0.02)
        nn.init.normal_(self.cls_token, std=0.02)

    def normalize_spectra(self, spectra: torch.Tensor) -> torch.Tensor:
        """Convert transmittance T to standardized absorption fraction."""
        absorption = 1.0 - spectra
        return (absorption - self.abs_mean) / (self.abs_std + 1e-6)

    def denormalize_to_transmittance(self, norm_abs: torch.Tensor) -> torch.Tensor:
        """Invert standardized absorption back to raw transmittance T."""
        absorption = norm_abs * (self.abs_std + 1e-6) + self.abs_mean
        return 1.0 - absorption

    def encode_tokens(
        self,
        spectra: torch.Tensor,
        valid_mask: torch.Tensor,
        mae_mask: torch.Tensor = None,
    ) -> Tuple[torch.Tensor, torch.Tensor]:
        """Run Transformer encoder over valid spectral channels.

        Returns:
            cls_out: (B, d_model) global spectrum token.
            chan_out: (B, L, d_model) per-channel contextual embeddings.
        """
        bsz, seq_len = spectra.shape
        x_norm = self.normalize_spectra(spectra)

        # Zero out unusable channels so placeholder value 1.0 never leaks
        x_clean = torch.where(valid_mask, x_norm, torch.zeros_like(x_norm))
        tokens = self.value_embed(x_clean.unsqueeze(-1))  # (B, L, d_model)

        if mae_mask is not None:
            m_token = self.mask_token.expand(bsz, seq_len, -1)
            tokens = torch.where(mae_mask.unsqueeze(-1), m_token, tokens)

        tokens = tokens + self.pos_enc()

        # Prepend [CLS] token (always valid)
        cls = self.cls_token.expand(bsz, 1, -1)
        seq = torch.cat([cls, tokens], dim=1)  # (B, 1 + L, d_model)

        # key_padding_mask: True means IGNORE token (invalid channels)
        cls_pad = torch.zeros((bsz, 1), dtype=torch.bool, device=spectra.device)
        chan_pad = ~valid_mask
        pad_mask = torch.cat([cls_pad, chan_pad], dim=1)

        encoded = self.encoder(seq, src_key_padding_mask=pad_mask)
        return encoded[:, 0, :], encoded[:, 1:, :]

    def extract_embedding(self, spectra: torch.Tensor, valid_mask: torch.Tensor) -> torch.Tensor:
        """Extract frozen 384-d pooled spectral representation (no masking)."""
        cls_out, chan_out = self.encode_tokens(spectra, valid_mask, mae_mask=None)

        # Cast to float32 before masked pooling for numerical stability under AMP
        cls_f = cls_out.float()
        chan_f = chan_out.float()
        v_float = valid_mask.unsqueeze(-1).float()
        denom = v_float.sum(dim=1).clamp(min=1.0)

        mean_pool = (chan_f * v_float).sum(dim=1) / denom
        max_input = chan_f.masked_fill(~valid_mask.unsqueeze(-1), -1e4)
        max_pool = max_input.max(dim=1).values
        return torch.cat([cls_f, mean_pool, max_pool], dim=-1)

    def forward_mae(
        self,
        spectra: torch.Tensor,
        valid_mask: torch.Tensor,
        mae_mask: torch.Tensor,
    ) -> Tuple[torch.Tensor, torch.Tensor]:
        """Masked spectral reconstruction forward pass.

        Returns:
            loss: Scalar MSE loss computed strictly on masked & valid channels.
            pred_norm_abs: (B, L) predicted normalized absorption for all channels.
        """
        target_norm = self.normalize_spectra(spectra)
        _, chan_out = self.encode_tokens(spectra, valid_mask, mae_mask=mae_mask)
        pred_norm = self.recon_head(chan_out).squeeze(-1)

        active = mae_mask & valid_mask
        diff = (pred_norm - target_norm)[active]
        loss = (diff * diff).mean()
        return loss, pred_norm
