"""Quick check: can a small CNN tell whether the center of a patch is road?

Balanced patches (half road centers, half not) cut from the tiles built by build_dataset.py.
Train split for training, val split (other source images) for measuring. CPU is fine.
  python tools/probe_patch_classifier.py --data data/roads-60 --patch 32 --epochs 5
"""
import argparse
import csv
import time
from pathlib import Path

import numpy as np
import torch
from PIL import Image
from torch import nn
from torch.utils.data import DataLoader, Dataset


class Patches(Dataset):
    def __init__(self, root, split, patch, per_tile, seed):
        rows = [r for r in csv.DictReader(open(Path(root) / "labels.csv")) if r["split"] == split]
        rng = np.random.default_rng(seed)
        self.items, self.images, self.patch = [], {}, patch
        h = patch // 2
        for r in rows:
            img = np.array(Image.open(Path(root) / "images" / f"{r['tile']}.jpg").convert("RGB"))
            mask = np.array(Image.open(Path(root) / "masks" / f"{r['tile']}.png")) > 0
            self.images[r["tile"]] = img
            inner = np.zeros_like(mask)
            inner[h:-h, h:-h] = True
            for label in (1, 0):
                ys, xs = np.nonzero(inner & (mask == bool(label)))
                if len(ys) == 0:
                    continue
                pick = rng.choice(len(ys), size=min(per_tile, len(ys)), replace=False)
                self.items += [(r["tile"], ys[k], xs[k], label) for k in pick]

    def __len__(self):
        return len(self.items)

    def __getitem__(self, i):
        tile, y, x, label = self.items[i]
        h = self.patch // 2
        crop = self.images[tile][y - h:y + h, x - h:x + h]
        return torch.from_numpy(crop).permute(2, 0, 1).float() / 255, torch.tensor(label, dtype=torch.float32)


def small_cnn():
    return nn.Sequential(
        nn.Conv2d(3, 16, 3, padding=1), nn.ReLU(), nn.MaxPool2d(2),
        nn.Conv2d(16, 32, 3, padding=1), nn.ReLU(), nn.MaxPool2d(2),
        nn.Conv2d(32, 64, 3, padding=1), nn.ReLU(), nn.AdaptiveAvgPool2d(1),
        nn.Flatten(), nn.Linear(64, 1),
    )


def accuracy(model, loader):
    model.eval()
    hit = n = 0
    with torch.no_grad():
        for x, y in loader:
            hit += ((model(x).squeeze(1) > 0).float() == y).sum().item()
            n += len(y)
    return hit / n


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--data", default="data/roads-60")
    ap.add_argument("--patch", type=int, default=32)
    ap.add_argument("--per-tile", type=int, default=20, help="patches per class per tile")
    ap.add_argument("--epochs", type=int, default=5)
    args = ap.parse_args()
    torch.manual_seed(0)
    train = Patches(args.data, "train", args.patch, args.per_tile, 0)
    val = Patches(args.data, "val", args.patch, args.per_tile, 1)
    print(f"patches: train {len(train)}, val {len(val)}")
    tl = DataLoader(train, batch_size=64, shuffle=True)
    vl = DataLoader(val, batch_size=256)
    model = small_cnn()
    print("parameters:", sum(p.numel() for p in model.parameters()))
    opt = torch.optim.Adam(model.parameters(), lr=1e-3)
    loss_fn = nn.BCEWithLogitsLoss()
    t0 = time.time()
    for ep in range(1, args.epochs + 1):
        model.train()
        for x, y in tl:
            opt.zero_grad()
            loss = loss_fn(model(x).squeeze(1), y)
            loss.backward()
            opt.step()
        print(f"epoch {ep}: train acc {accuracy(model, tl):.3f}  val acc {accuracy(model, vl):.3f}  ({time.time() - t0:.0f}s)")


if __name__ == "__main__":
    main()
