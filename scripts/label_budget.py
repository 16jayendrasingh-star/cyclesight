"""Paired masked-cycle pretraining and scratch controls on a Colab GPU."""

import json
from copy import deepcopy
from pathlib import Path

import numpy as np
import pandas as pd
import torch

from scripts.training_progress import SEEDS
from src.models.hybrid_transformer import EarlyCycleNet
from src.models.losses import PhysicsInformedBatteryLoss
from src.models.ssl import MaskedCyclePretrainer


def fit_subset(model, curves, labels, count, seed, epochs=40):
    """Only the first count cells have labels available for supervised updates."""
    torch.manual_seed(seed)
    objective = PhysicsInformedBatteryLoss()
    optimizer = torch.optim.AdamW(model.parameters(), lr=0.001)
    model.train()
    for _ in range(epochs):
        for idx in torch.randperm(count).split(8):
            k = int(torch.randint(10, 101, ()).item())
            optimizer.zero_grad()
            output = forward(model, curves[idx, :k])
            loss = objective(output, *(target[idx] for target in labels))["total"]
            if not torch.isfinite(loss):
                raise ArithmeticError("Nonfinite supervised objective")
            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
            optimizer.step()


def forward(model, x):
    capacity = x[:, :, 0].amax(-1)
    features = torch.stack([capacity[:, 0], capacity[:, -1], capacity.std(1)], 1)
    return model(x, physics_feats=features, cutoff_k=x.new_full((len(x),), x.shape[1]))


def run(root):
    if not Path("/content/drive").is_dir() or not torch.cuda.is_available():
        raise RuntimeError("Use the mounted Colab GPU runtime")
    root = Path(root)
    out = root / "artifacts"
    proc = root / "processed"
    split = json.loads((out / "splits.json").read_text())["severson"]
    source = split["train"]
    test = split["primary_test"] + split["secondary_test"]
    ids = source + test
    if len(set(ids)) != len(ids):
        raise ValueError("Overlapping cells")
    metadata = pd.read_parquet(proc / "cells.parquet").set_index("cell_id")
    groups = pd.read_parquet(proc / "cycles.parquet").groupby("cell_id")
    with np.load(proc / "early_curves.npz") as f:
        q = np.stack([f["q_d_" + cid][:100] for cid in ids])
    if q.shape[1] != 100 or not np.isfinite(q).any(axis=(1, 2)).all():
        raise ValueError("Incomplete discharge curves")
    q = torch.tensor(q, dtype=torch.float32, device="cuda").nan_to_num(nan=0, posinf=0, neginf=0)
    curves = torch.stack([q, q - q[:, :1]], dim=2)
    folder = out / "label_budget"
    folder.mkdir(exist_ok=True)
    for seed in SEEDS:
        output = folder / f"paired_{seed}.json"
        order = np.random.default_rng(seed).permutation(len(source))
        support = {
            fraction: [source[i] for i in order[: int(fraction * len(source))]]
            for fraction in (0.1, 0.2)
        }
        plan = {
            "seed": seed,
            "train": source,
            "test": test,
            "labeled": {str(k): v for k, v in support.items()},
            "epochs": 40,
            "pretrain": 10,
        }
        if output.exists():
            if json.loads(output.read_text())["plan"] != plan:
                raise ValueError(f"Stale run: {output}")
            continue
        torch.manual_seed(seed)
        base = EarlyCycleNet(in_channels=2, n_physics_features=3).cuda()
        pre = MaskedCyclePretrainer(deepcopy(base), curve_len=q.shape[-1]).cuda()
        opt = torch.optim.AdamW(pre.parameters(), lr=0.001)
        for _ in range(plan["pretrain"]):
            opt.zero_grad()
            loss, _ = pre(curves[: len(source)])
            if not torch.isfinite(loss):
                raise ArithmeticError("Nonfinite reconstruction loss")
            loss.backward()
            opt.step()
        rows = []
        for fraction, names in support.items():
            meta = metadata.loc[names]
            trajectories = []
            for c in names:
                frame = groups.get_group(c).sort_values("cycle_index")
                trajectories.append(
                    np.interp(
                        np.linspace(1, meta.at[c, "cycle_life"], 64), frame.cycle_index, frame.soh
                    )
                )
            labels = [
                torch.as_tensor(np.asarray(v), dtype=torch.float32, device="cuda")
                for v in (
                    np.log10(meta.cycle_life),
                    trajectories,
                    meta.knee_cycle / meta.cycle_life,
                )
            ]
            labeled = curves[order[: len(names)]]
            for name, init in (("scratch", base), ("ssl", pre.backbone)):
                model = deepcopy(init)
                fit_subset(model, labeled, labels, len(names), seed)
                model.eval()
                with torch.inference_mode():
                    predicted = torch.cat(
                        [forward(model, b)["eol_mu"] for b in curves[len(source) :].split(8)]
                    )
                if not torch.isfinite(predicted).all():
                    raise ArithmeticError("Invalid lifetime estimate")
                for cid, estimate in zip(test, predicted.tolist(), strict=True):
                    rows.append(
                        dict(
                            cell_id=cid,
                            seed=seed,
                            model=name,
                            fraction=fraction,
                            labels=len(names),
                            eol=10**estimate,
                            actual=float(metadata.at[cid, "cycle_life"]),
                        )
                    )
        temp = output.with_suffix(".tmp")
        temp.write_text(json.dumps({"plan": plan, "rows": rows}, allow_nan=False))
        temp.replace(output)
        print(output.name, flush=True)
    predictions = [
        row
        for seed in SEEDS
        for row in json.loads((folder / f"paired_{seed}.json").read_text())["rows"]
    ]
    pd.DataFrame(predictions).to_csv(out / "label_budget.csv", index=False)
