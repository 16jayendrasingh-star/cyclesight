"""Self-Supervised Masked-Cycle Pretraining wrapper for EarlyCycleNet (Colab GPU).

Pretrains strictly on UNLABELED early-cycle discharge curves across all chemistries
(zero target labels leaked!) by masking random cycles and reconstructing their summary
embedding / normalized curve vector.
"""

from __future__ import annotations

import torch
import torch.nn as nn
import torch.nn.functional as F

from src.models.hybrid_transformer import EarlyCycleNet


class MaskedCyclePretrainer(nn.Module):
    """Lightweight masked-cycle autoencoder built around EarlyCycleNet's encoder."""

    def __init__(
        self,
        backbone: EarlyCycleNet,
        curve_len: int = 200,
        out_channels: int = 1,
        mask_ratio: float = 0.25,
    ) -> None:
        super().__init__()
        self.backbone = backbone
        self.mask_ratio = mask_ratio
        self.mask_token = nn.Parameter(torch.zeros(1, 1, backbone.d_model))
        self.decoder = nn.Sequential(
            nn.Linear(backbone.d_model, backbone.d_model * 2),
            nn.GELU(),
            nn.Linear(backbone.d_model * 2, curve_len * out_channels),
        )
        self.curve_len = curve_len
        self.out_channels = out_channels
        nn.init.trunc_normal_(self.mask_token, std=0.02)

    def forward(
        self,
        curves: torch.Tensor,
        cycle_mask: torch.Tensor | None = None,
        chem_id: torch.Tensor | None = None,
    ) -> tuple[torch.Tensor, dict[str, float]]:
        """Compute masked-cycle reconstruction MSE strictly on masked valid cycles."""
        bsz, seq_k, ch, length = curves.shape
        device = curves.device
        valid = (
            cycle_mask.bool()
            if cycle_mask is not None
            else torch.ones((bsz, seq_k), dtype=torch.bool, device=device)
        )

        # Randomly select masked positions among valid cycles
        rand = torch.rand((bsz, seq_k), device=device)
        to_mask = (rand < self.mask_ratio) & valid
        if not to_mask.any():
            to_mask[:, 0] = valid[:, 0]

        flat = curves.reshape(bsz * seq_k, ch, length)
        tokens = self.backbone.cycle_encoder(flat).reshape(bsz, seq_k, self.backbone.d_model)
        tokens = torch.where(to_mask.unsqueeze(-1), self.mask_token.expand(bsz, seq_k, -1), tokens)
        tokens = self.backbone.pos_enc(tokens)

        cls = self.backbone.cls_token.expand(bsz, -1, -1).clone()
        if chem_id is not None:
            cls = cls + self.backbone.chem_emb(chem_id).unsqueeze(1)
        seq = torch.cat([cls, tokens], dim=1)
        pad_mask = ~torch.cat([torch.ones((bsz, 1), dtype=torch.bool, device=device), valid], dim=1)

        encoded = self.backbone.transformer(seq, src_key_padding_mask=pad_mask)[:, 1:]  # [B, K, d]
        recon = self.decoder(encoded).reshape(bsz, seq_k, self.out_channels, self.curve_len)

        # Target is the first `out_channels` channels downsampled to curve_len
        tgt = curves[:, :, : self.out_channels, :]
        if length != self.curve_len:
            tgt = F.interpolate(
                tgt.reshape(bsz * seq_k, self.out_channels, length),
                size=self.curve_len,
                mode="linear",
                align_corners=False,
            ).reshape(bsz, seq_k, self.out_channels, self.curve_len)

        loss = F.mse_loss(recon[to_mask], tgt[to_mask])
        return loss, {
            "ssl_mse": float(loss.detach().cpu()),
            "mask_frac": float(to_mask.float().mean().cpu()),
        }
