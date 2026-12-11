"""LoRA adaptation entry for the pi0.5 policy.

Only the adapter factors, the action expert and the action projections are
optimised; the PaliGemma backbone stays frozen. The dataset is a JSONL manifest
whose records contain an image list, an instruction and a normalised action
chunk. The objective combines flow matching with sparse trajectory anchors and
the corridor penalty described in the method document.
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path
from typing import Any

import numpy as np
import torch
from PIL import Image
from torch.utils.data import DataLoader, Dataset

from .config import Pi05Config
from .lora import trainable_parameters
from .policy import Pi05Policy


class ManifestDataset(Dataset):
    def __init__(self, path: str | Path, horizon: int) -> None:
        self.root = Path(path).resolve().parent
        self.records = [json.loads(line) for line in Path(path).read_text(encoding="utf-8").splitlines() if line.strip()]
        self.horizon = horizon

    def __len__(self) -> int:
        return len(self.records)

    def __getitem__(self, index: int) -> dict[str, Any]:
        record = self.records[index]
        images = [Image.open(self.root / name).convert("RGB") for name in record["images"]]
        actions = np.asarray(record["actions"], dtype=np.float32)[: self.horizon]
        item = {"image": images, "lang": record["instruction"], "action": actions}
        if "state" in record:
            item["state"] = np.asarray(record["state"], dtype=np.float32)
        return item


def collate(batch: list[dict[str, Any]]) -> list[dict[str, Any]]:
    return batch


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--config", default=Path(__file__).with_name("configs") / "pi05_lora.yaml")
    parser.add_argument("--manifest", required=True)
    parser.add_argument("--output", required=True)
    parser.add_argument("--epochs", type=int, default=1)
    parser.add_argument("--batch-size", type=int, default=2)
    parser.add_argument("--learning-rate", type=float, default=1e-4)
    parser.add_argument("--device", default="cuda")
    args = parser.parse_args()

    config = Pi05Config.from_yaml(args.config)
    policy = Pi05Policy(config).to(args.device)
    policy.train()
    dataset = ManifestDataset(args.manifest, config.action_horizon)
    loader = DataLoader(dataset, batch_size=args.batch_size, shuffle=True, collate_fn=collate)
    optimizer = torch.optim.AdamW(trainable_parameters(policy), lr=args.learning_rate)

    for epoch in range(args.epochs):
        for step, batch in enumerate(loader):
            loss = policy(batch)["action_loss"]
            optimizer.zero_grad(set_to_none=True)
            loss.backward()
            optimizer.step()
            print(f"epoch={epoch} step={step} loss={loss.item():.6f}")

    Path(args.output).parent.mkdir(parents=True, exist_ok=True)
    policy.save_checkpoint(args.output)
    policy.save_lora(Path(args.output).with_suffix(".lora.pt"))


if __name__ == "__main__":
    main()
