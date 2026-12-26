"""Run on Colab. Resume at completed fold boundaries."""

import json
from pathlib import Path

import numpy as np
import pandas as pd
import torch

from src.models.cnn import EarlyCycleResNetCNN
from src.models.hybrid_transformer import EarlyCycleNet
from src.models.losses import PhysicsInformedBatteryLoss
from src.models.ssl import MaskedCyclePretrainer


def train(root, epochs=40):
    if not Path("/content/drive").is_dir() or not torch.cuda.is_available():
        raise RuntimeError("Select a Colab GPU runtime and mount Drive.")
    root = Path(root)
    proc = root / "processed"
    out = root / "checkpoints"
    out.mkdir(exist_ok=True)
    splits = json.loads((root / "artifacts/splits.json").read_text())
    meta = pd.read_parquet(proc / "cells.parquet").set_index("cell_id")
    cycles = pd.read_parquet(proc / "cycles.parquet")
    groups = cycles.groupby("cell_id")
    ids = (
        splits["severson"]["train"]
        + splits["severson"]["primary_test"]
        + splits["severson"]["secondary_test"]
    )
    meta = meta.loc[ids]
    with np.load(proc / "early_curves.npz") as data:
        curves = np.stack([data["q_d_" + c][:100] for c in ids])
    if curves.shape[1] != 100 or not np.isfinite(curves).any(axis=(1, 2)).all():
        raise ValueError("Incomplete early curves. Inspect MATR QC before training.")

    def tensor(a):
        return torch.as_tensor(np.asarray(a), dtype=torch.float32, device="cuda")

    q = tensor(np.nan_to_num(curves, nan=0.0, posinf=0.0, neginf=0.0))
    x = torch.stack([q, q - q[:, :1]], dim=2)
    y = tensor(np.log10(meta.cycle_life))
    knee = tensor(meta.knee_cycle / meta.cycle_life)
    trajectories = []
    for c in ids:
        frame = groups.get_group(c).sort_values("cycle_index")
        trajectories.append(
            np.interp(np.linspace(1, meta.at[c, "cycle_life"], 64), frame.cycle_index, frame.soh)
        )
    soh = tensor(trajectories)

    def indices(names):
        return torch.tensor([ids.index(c) for c in names], device="cuda")

    folds = splits["matr_cv"] + [
        {"train": splits["severson"]["train"], "val": ids[len(splits["severson"]["train"]) :]}
    ]
    results = []
    for seed in range(42, 47):
        for fold, split in enumerate(folds):
            train_idx = indices(split["train"])
            valid = indices(split["val"])
            assert not set(split["train"]).intersection(split["val"])
            for variant in ["cnn", "hybrid", "ssl", "no_physics", "no_fusion"]:
                path = out / f"{variant}-{seed}-{fold}.pt"
                if path.exists():
                    saved = torch.load(path, map_location="cpu", weights_only=True)
                    if saved["split"] != split or saved["epochs"] != epochs:
                        raise ValueError(f"Stale checkpoint {path}")
                    results.extend(saved["rows"])
                    continue
                torch.manual_seed(seed)
                cnn = variant == "cnn"
                model = (
                    EarlyCycleResNetCNN(in_channels=2)
                    if cnn
                    else EarlyCycleNet(
                        in_channels=2,
                        n_physics_features=3,
                        use_physics_fusion=variant != "no_fusion",
                    )
                ).cuda()
                if variant == "ssl":
                    pre = MaskedCyclePretrainer(model, curve_len=x.shape[-1]).cuda()
                    opt = torch.optim.AdamW(pre.parameters(), lr=0.001)
                    for _ in range(10):
                        opt.zero_grad()
                        loss, _ = pre(x[train_idx])
                        loss.backward()
                        opt.step()
                opt = torch.optim.AdamW(model.parameters(), lr=0.001)
                objective = PhysicsInformedBatteryLoss()

                def predict(batch, k, cnn=cnn, model=model):
                    z = x[batch, :k]
                    if cnn:
                        return model(z.transpose(1, 2))
                    capacity = z[:, :, 0].amax(-1)
                    features = torch.stack([capacity[:, 0], capacity[:, -1], capacity.std(1)], 1)
                    return model(z, physics_feats=features, cutoff_k=y.new_full((len(batch),), k))

                for _epoch in range(epochs):
                    model.train()
                    for batch in train_idx[torch.randperm(len(train_idx))].split(8):
                        k = int(torch.randint(10, 101, ()).item())
                        opt.zero_grad()
                        pred = predict(batch, k)
                        loss = torch.nn.functional.mse_loss(pred["eol_mu"], y[batch])
                        if variant not in ("cnn", "no_physics"):
                            loss = objective(pred, y[batch], soh[batch], knee[batch])["total"]
                        if not torch.isfinite(loss):
                            raise ArithmeticError("Nonfinite training loss")
                        loss.backward()
                        torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
                        opt.step()
                rows = []
                model.eval()
                with torch.no_grad():
                    for k in (10, 20, 30, 50, 75, 100):
                        for batch in valid.split(8):
                            pred = predict(batch, k)
                            if not torch.isfinite(pred["eol_mu"]).all():
                                raise ArithmeticError("Nonfinite prediction")
                            if not cnn and (pred["soh_curve"].diff(dim=1) > 0).any():
                                raise ValueError("SOH rebound")
                            for i, value in zip(
                                batch.tolist(), pred["eol_mu"].tolist(), strict=True
                            ):
                                rows.append(
                                    dict(
                                        cell_id=ids[i],
                                        seed=seed,
                                        fold=fold,
                                        model=variant,
                                        cutoff=k,
                                        eol=10**value,
                                        actual=float(meta.iloc[i].cycle_life),
                                    )
                                )
                tmp = path.with_suffix(".tmp")
                torch.save(
                    dict(model=model.state_dict(), rows=rows, split=split, epochs=epochs), tmp
                )
                tmp.replace(path)
                results.extend(rows)
                print(path.name, flush=True)
    pd.DataFrame(results).to_csv(root / "artifacts/neural_predictions.csv", index=False)
