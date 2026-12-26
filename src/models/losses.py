"""Physics-informed multi-task loss functions for Tier 2 deep models (runs on Google Colab GPU)."""

from __future__ import annotations

import torch
import torch.nn as nn
import torch.nn.functional as F


def gaussian_nll_loss(
    mu: torch.Tensor, log_var: torch.Tensor, target: torch.Tensor
) -> torch.Tensor:
    """Heteroscedastic Gaussian negative log-likelihood in log10(N_EOL) space."""
    log_var = torch.clamp(log_var, min=-8.0, max=4.0)
    var = torch.exp(log_var)
    return 0.5 * torch.mean(log_var + (target - mu) ** 2 / var)


def pinball_loss(
    preds_q: torch.Tensor, target: torch.Tensor, quantiles: tuple[float, ...] = (0.05, 0.5, 0.95)
) -> torch.Tensor:
    """Multi-quantile pinball loss for direct predictive interval heads."""
    losses = []
    for i, q in enumerate(quantiles):
        err = target - preds_q[:, i]
        losses.append(torch.maximum(q * err, (q - 1.0) * err))
    return torch.mean(torch.stack(losses, dim=-1))


def monotonicity_penalty(soh_curve: torch.Tensor) -> torch.Tensor:
    """Penalize non-physical capacity rebounds: E[max(0, SOH(t+1) - SOH(t))]."""
    diff = soh_curve[:, 1:] - soh_curve[:, :-1]
    return torch.mean(F.relu(diff))


def smoothness_penalty(soh_curve: torch.Tensor) -> torch.Tensor:
    """Second-order curvature smoothness regularizer: E[(Δ² SOH)²]."""
    d2 = soh_curve[:, 2:] - 2.0 * soh_curve[:, 1:-1] + soh_curve[:, :-2]
    return torch.mean(d2**2)


class PhysicsInformedBatteryLoss(nn.Module):
    """Joint EOL + SOH trajectory + knee-point + monotonicity + smoothness objective."""

    def __init__(
        self,
        w_soh: float = 1.0,
        w_knee: float = 0.25,
        w_mono: float = 2.0,
        w_smooth: float = 0.5,
        w_huber: float = 1.0,
    ) -> None:
        super().__init__()
        self.w_soh = w_soh
        self.w_knee = w_knee
        self.w_mono = w_mono
        self.w_smooth = w_smooth
        self.w_huber = w_huber

    def forward(
        self,
        outputs: dict[str, torch.Tensor],
        target_log_eol: torch.Tensor,
        target_soh: torch.Tensor | None = None,
        target_knee_frac: torch.Tensor | None = None,
    ) -> dict[str, torch.Tensor]:
        l_nll = gaussian_nll_loss(outputs["eol_mu"], outputs["eol_log_var"], target_log_eol)
        l_huber = F.smooth_l1_loss(outputs["eol_mu"], target_log_eol, beta=0.05)
        total = l_nll + self.w_huber * l_huber

        terms = {"nll": l_nll, "huber": l_huber}

        soh_pred = outputs["soh_curve"]
        l_mono = monotonicity_penalty(soh_pred)
        l_smooth = smoothness_penalty(soh_pred)
        total = total + self.w_mono * l_mono + self.w_smooth * l_smooth
        terms["mono"] = l_mono
        terms["smooth"] = l_smooth

        if target_soh is not None:
            mask = torch.isfinite(target_soh)
            if mask.any():
                l_soh = F.mse_loss(soh_pred[mask], target_soh[mask])
                total = total + self.w_soh * l_soh
                terms["soh"] = l_soh

        if target_knee_frac is not None:
            km = torch.isfinite(target_knee_frac)
            if km.any():
                l_knee = F.smooth_l1_loss(outputs["knee_frac"][km], target_knee_frac[km], beta=0.05)
                total = total + self.w_knee * l_knee
                terms["knee"] = l_knee

        terms["total"] = total
        return terms
