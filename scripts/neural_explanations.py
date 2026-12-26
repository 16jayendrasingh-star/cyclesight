"""Compute cycle attention and voltage sensitivity on primary test examples in Colab."""

import json
from pathlib import Path

import numpy as np
import torch

from src.models.hybrid_transformer import EarlyCycleNet


def explain(root):
    root = Path(root)
    if not Path("/content/drive").is_dir() or not torch.cuda.is_available():
        raise RuntimeError("This analysis uses the Colab GPU.")
    out = root / "artifacts"
    splits = json.loads((out / "splits.json").read_text())
    checkpoint = root / "checkpoints" / f"hybrid-42-{len(splits['matr_cv'])}.pt"
    state = torch.load(checkpoint, weights_only=True, map_location="cpu")
    model = EarlyCycleNet(in_channels=2, n_physics_features=3).cuda()
    model.load_state_dict(state["model"])
    model.eval()
    names = splits["severson"]["primary_test"][:6]
    if not set(names) <= set(state["split"]["val"]):
        raise ValueError("Not a held-out checkpoint")
    results = {}
    with np.load(root / "processed/early_curves.npz") as data:
        for cell in names:
            curves = data["q_d_" + cell]
            q = torch.tensor(np.nan_to_num(curves), device="cuda", dtype=torch.float32)[None]
            results[cell] = {}
            for k in (10, 20, 30, 50, 75, 100):
                observed = q[:, :k].clone().requires_grad_()
                z = torch.stack([observed, observed - observed[:, :1]], 2)
                cap = observed.amax(-1)
                physics = torch.stack([cap[:, 0], cap[:, -1], cap.std(1)], 1)
                cutoff = observed.new_full((1,), k)
                captures = []

                def capture(_module, inputs, captures=captures):
                    captures.append(inputs[0].detach())

                # Fused inference skips layer hooks. Gradients also supply a cycle sensitivity map.
                layer = model.transformer.layers[-1]
                hook = layer.register_forward_pre_hook(capture)
                try:
                    pred = model(z, physics_feats=physics, cutoff_k=cutoff)
                finally:
                    hook.remove()
                grad = torch.autograd.grad(pred["eol_mu"].sum(), observed)[0]
                with torch.no_grad():
                    seq = captures[0]
                    if layer.norm_first:
                        seq = layer.norm1(seq)
                    _, weight = layer.self_attn(
                        seq[:, :1], seq, seq, need_weights=True, average_attn_weights=False
                    )
                    # Average in voltage bins for a compact cycle-by-voltage heatmap.
                    intensities = torch.nn.functional.adaptive_avg_pool1d(grad.abs(), 40)[0]
                    intensities = intensities / intensities.max().clamp_min(1e-10)
                    relevance = grad.abs().mean(-1)[0]
                    relevance = relevance / relevance.sum().clamp_min(1e-10)
                    fan = pred["soh_curve"][0]
                    eol = float(10 ** pred["eol_mu"][0])
                    output = dict(
                        model="hybrid",
                        seed=42,
                        attention=weight[0, :, 0, 1:].tolist(),
                        sensitivity=relevance.tolist(),
                        voltage_sensitivity=(255 * intensities).round().byte().tolist(),
                        soh=fan.tolist(),
                        eol=eol,
                        knee=float(pred["knee_frac"][0]) * eol,
                    )
                    if k > 10:
                        delta = curves[k - 1] - curves[9]
                        output["delta_q"] = [
                            [round(float(v), 4), round(float(d), 7)]
                            for v, d in zip(np.linspace(2, 3.6, len(delta)), delta, strict=True)
                            if np.isfinite(d)
                        ][::5]
                    results[cell][str(k)] = output
    (out / "explanations.json").write_text(json.dumps(results, allow_nan=False))
    return len(results)
