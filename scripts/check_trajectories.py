"""Score held-out battery trajectories from completed Colab checkpoints."""

import json
from pathlib import Path

import numpy as np
import pandas as pd
import torch

from src.models.hybrid_transformer import EarlyCycleNet


@torch.inference_mode()
def check(root):
    if not Path("/content/drive").is_dir():
        raise RuntimeError("Mount the Colab run before scoring checkpoints")
    root = Path(root)
    proc = root / "processed"
    out = root / "artifacts"
    splits = json.loads((out / "splits.json").read_text())
    batches = splits["severson"]
    ids = batches["primary_test"] + batches["secondary_test"]
    fold = len(splits["matr_cv"])
    meta = pd.read_parquet(proc / "cells.parquet").set_index("cell_id").loc[ids]
    groups = pd.read_parquet(proc / "cycles.parquet").groupby("cell_id")
    with np.load(proc / "early_curves.npz") as data:
        q = torch.tensor(np.stack([data["q_d_" + c][:100] for c in ids]), dtype=torch.float32)
    q = q.nan_to_num(nan=0, posinf=0, neginf=0)
    x = torch.stack([q, q - q[:, :1]], dim=2)
    observed = []
    for cell in ids:
        frame = groups.get_group(cell).sort_values("cycle_index")
        observed.append(
            np.interp(np.linspace(1, meta.at[cell, "cycle_life"], 64), frame.cycle_index, frame.soh)
        )
    observed = np.array(observed)
    scores = []
    for variant in ("hybrid", "ssl", "no_fusion", "no_physics"):
        model = EarlyCycleNet(
            in_channels=2, n_physics_features=3, use_physics_fusion=variant != "no_fusion"
        )
        for seed in range(42, 47):
            path = root / "checkpoints" / f"{variant}-{seed}-{fold}.pt"
            saved = torch.load(path, map_location="cpu", weights_only=True)
            if saved["split"]["val"] != ids or saved["split"]["train"] != batches["train"]:
                raise ValueError(f"Stale partition in {path.name}")
            model.load_state_dict(saved["model"])
            model.eval()
            outputs = []
            for batch in x.split(8):
                cap = batch[:, :, 0].amax(-1)
                physical = torch.stack([cap[:, 0], cap[:, -1], cap.std(1)], 1)
                outputs.append(
                    model(
                        batch, physics_feats=physical, cutoff_k=batch.new_full((len(batch),), 100)
                    )
                )
            curve = torch.cat([p["soh_curve"] for p in outputs]).numpy()
            life = 10 ** torch.cat([p["eol_mu"] for p in outputs]).numpy()
            knee = life * torch.cat([p["knee_frac"] for p in outputs]).numpy()
            if not np.isfinite(curve).all() or not np.isfinite(knee).all():
                raise ValueError(f"Invalid model output: {path.name}")
            for split in ("primary_test", "secondary_test"):
                mask = meta.index.isin(batches[split])
                error = curve[mask] - observed[mask]
                delta = np.diff(curve[mask], axis=1)
                knee_error = knee[mask] - meta.knee_cycle.to_numpy()[mask]
                scores.append(
                    dict(
                        model=variant,
                        seed=seed,
                        split=split,
                        n=int(mask.sum()),
                        soh_rmse=float(np.sqrt(np.mean(error**2))),
                        knee_n=int(np.isfinite(knee_error).sum()),
                        knee_mae=float(np.nanmean(np.abs(knee_error))),
                        increases=int((delta > 0).sum()),
                        transitions=int(delta.size),
                    )
                )
            print(path.name, flush=True)
    result = json.dumps({"results": scores}, allow_nan=False, indent=2)
    (out / "trajectory_audit.json").write_text(result)
    return scores
