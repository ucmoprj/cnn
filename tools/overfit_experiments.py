"""Overfitting experiments for Ch3 Step 5, on roads-200 patches (CPU is fine).

A: patches from only N training source images, no augmentation
B: the same, with random flips and 90-degree rotations
C: all training patches (reference)
D: the same N images, but validated on other tiles OF THOSE SAME IMAGES (a wrong split)
Validation for A, B, C is the normal val split: 40 other source images.

  python tools/overfit_experiments.py --data data/roads-200 --images 5 --epochs 30 --runs A,B,D
"""
import argparse
import csv
import json
import time
from pathlib import Path

import numpy as np
import torch
from PIL import Image
from torch import nn
from torch.utils.data import DataLoader, Dataset


class Patches(Dataset):
    def __init__(self, root, rows, images, augment=False):
        self.rows, self.images, self.augment = rows, images, augment

    def __len__(self):
        return len(self.rows)

    def __getitem__(self, i):
        r = self.rows[i]
        y, x = int(r["y"]), int(r["x"])
        p = torch.from_numpy(self.images[r["tile"]][y - 16:y + 16, x - 16:x + 16]).permute(2, 0, 1).float() / 255
        if self.augment:
            if torch.rand(1) < 0.5:
                p = p.flip(2)
            p = torch.rot90(p, int(torch.randint(4, (1,))), dims=(1, 2))
        return p, float(r["label"])


def model_small():
    return nn.Sequential(
        nn.Conv2d(3, 16, 3, padding=1), nn.ReLU(), nn.MaxPool2d(2),
        nn.Conv2d(16, 32, 3, padding=1), nn.ReLU(), nn.MaxPool2d(2),
        nn.Conv2d(32, 64, 3, padding=1), nn.ReLU(),
        nn.AdaptiveAvgPool2d(1), nn.Flatten(), nn.Linear(64, 1))


def model_big():
    return nn.Sequential(
        nn.Conv2d(3, 32, 3, padding=1), nn.ReLU(), nn.MaxPool2d(2),
        nn.Conv2d(32, 64, 3, padding=1), nn.ReLU(), nn.MaxPool2d(2),
        nn.Conv2d(64, 128, 3, padding=1), nn.ReLU(),
        nn.Flatten(), nn.Linear(128 * 8 * 8, 64), nn.ReLU(), nn.Linear(64, 1))


def run(name, train_ds, val_ds, make, epochs, log):
    torch.manual_seed(0)
    model = make()
    opt = torch.optim.Adam(model.parameters(), lr=1e-3)
    loss_fn = nn.BCEWithLogitsLoss()
    tl = DataLoader(train_ds, batch_size=64, shuffle=True)
    vl = DataLoader(val_ds, batch_size=512)

    def evaluate(loader):
        model.eval()
        hit = n = 0
        tot = 0.0
        with torch.no_grad():
            for x, y in loader:
                y = y.float()
                s = model(x).squeeze(1)
                tot += loss_fn(s, y).item() * len(y)
                hit += ((s > 0).float() == y).sum().item()
                n += len(y)
        return tot / n, hit / n

    hist = []
    t0 = time.time()
    for ep in range(1, epochs + 1):
        model.train()
        for x, y in tl:
            opt.zero_grad()
            loss_fn(model(x).squeeze(1), y.float()).backward()
            opt.step()
        tr_loss, tr_acc = evaluate(DataLoader(Patches(None, train_ds.rows, train_ds.images, False), batch_size=512))
        va_loss, va_acc = evaluate(vl)
        hist.append([ep, round(tr_loss, 4), round(tr_acc, 4), round(va_loss, 4), round(va_acc, 4)])
        print(f"{name} epoch {ep:2d}: train loss {tr_loss:.3f} acc {tr_acc:.3f} | val loss {va_loss:.3f} acc {va_acc:.3f} ({time.time() - t0:.0f}s)", flush=True)
    log[name] = {"train_patches": len(train_ds), "val_patches": len(val_ds), "params": sum(p.numel() for p in model.parameters()), "history": hist}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--data", default="data/roads-200")
    ap.add_argument("--images", type=int, default=5)
    ap.add_argument("--epochs", type=int, default=30)
    ap.add_argument("--epochs-c", type=int, default=10)
    ap.add_argument("--runs", default="A,B,C,D")
    ap.add_argument("--model", default="small", choices=["small", "big"])
    ap.add_argument("--out", default="data/overfit_results.json")
    args = ap.parse_args()
    root = Path(args.data)
    rows = list(csv.DictReader(open(root / "patches.csv")))
    tiles = {r["tile"] for r in rows}
    images = {t: np.array(Image.open(root / "images" / f"{t}.jpg").convert("RGB")) for t in tiles}
    image_of = lambda t: int(t.split("_")[0][3:])

    train_rows = [r for r in rows if r["split"] == "train"]
    val_rows = [r for r in rows if r["split"] == "val"]
    src = sorted({image_of(r["tile"]) for r in train_rows})
    rng = np.random.default_rng(0)
    few = set(rng.choice(src, size=args.images, replace=False).tolist())
    few_rows = [r for r in train_rows if image_of(r["tile"]) in few]
    # D: split the few images' TILES at random, so val tiles come from the same images (and overlap)
    few_tiles = sorted({r["tile"] for r in few_rows})
    val_tiles = set(rng.choice(few_tiles, size=max(1, len(few_tiles) // 5), replace=False).tolist())
    d_train = [r for r in few_rows if r["tile"] not in val_tiles]
    d_val = [r for r in few_rows if r["tile"] in val_tiles]
    print(f"few images {sorted(few)}: {len(few_rows)} patches; D: {len(d_train)} train / {len(d_val)} val (same images)")

    make = model_small if args.model == "small" else model_big
    out = Path(args.out)
    log = json.loads(out.read_text()) if out.exists() else {}
    val_ds = Patches(root, val_rows, images)
    for name in args.runs.split(","):
        key = f"{name}-{args.model}"
        if name == "A":
            run(key, Patches(root, few_rows, images), val_ds, make, args.epochs, log)
        elif name == "B":
            run(key, Patches(root, few_rows, images, augment=True), val_ds, make, args.epochs, log)
        elif name == "C":
            run(key, Patches(root, train_rows, images), val_ds, make, args.epochs_c, log)
        elif name == "D":
            run(key, Patches(root, d_train, images), Patches(root, d_val, images), make, args.epochs, log)
        out.write_text(json.dumps(log))


if __name__ == "__main__":
    main()
