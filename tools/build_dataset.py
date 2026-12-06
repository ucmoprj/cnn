"""Build the small road-tile dataset used by the vgd-101 notebooks.

Source: SpaceNet 3 (roads), Las Vegas training images, public S3 bucket `spacenet-dataset`.
License of the source and of this derived dataset: CC BY-SA 4.0
(https://creativecommons.org/licenses/by-sa/4.0/). SpaceNet was accessed from
https://registry.opendata.aws/spacenet.

What it does, per source image (1300 x 1300, 16-bit RGB GeoTIFF, about 0.3 m per pixel):
  1. stretch 16-bit values to 8-bit with fixed per-channel limits (same for every image)
  2. halve the size to 650 x 650 (about 0.6 m per pixel), so a tile shows more of the street
  3. draw the road center lines from the GeoJSON as a mask (white = road), width by lane count
  4. cut 9 overlapping tiles of 256 x 256 (stride 197)
Tiles from one source image all go to the same split (train or val), so the two never share pixels.

  5. pick balanced patch centers for the patch classifier (Ch3): patches.csv lists, per tile,
     8 pixels on a road and 8 not on a road, at least 16 px from the tile edge (a 32 x 32 patch fits)

Usage (needs rasterio, shapely, pillow, numpy):
  python tools/build_dataset.py --images 200 --out data/roads-200
  python tools/build_dataset.py --out data/roads-200 --patches-only   # redo patches.csv only
"""
import argparse
import csv
import json
import re
import urllib.request
import xml.etree.ElementTree as ET
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

import numpy as np
import rasterio
from PIL import Image, ImageDraw

BUCKET = "https://spacenet-dataset.s3.amazonaws.com"
PREFIX = "spacenet/SN3_roads/train/AOI_2_Vegas"
TILE, STRIDE, SCALE = 256, 197, 2
LANE_M, M_PER_PX = 3.5, 0.6          # lane width in meters; meters per pixel after halving
ROAD_FRACTION = 0.02                  # a tile "has a road" if at least 2% of its pixels are road
PATCH, PER_CLASS = 32, 8              # patch size and centers per class per tile for patches.csv


def list_keys(prefix):
    keys, token = [], None
    while True:
        url = f"{BUCKET}/?list-type=2&prefix={prefix}/"
        if token:
            url += "&continuation-token=" + urllib.request.quote(token)
        root = ET.fromstring(urllib.request.urlopen(url).read())
        ns = {"s3": root.tag.split("}")[0].strip("{")}
        keys += [k.text for k in root.findall("s3:Contents/s3:Key", ns)]
        nxt = root.find("s3:NextContinuationToken", ns)
        if nxt is None:
            return keys
        token = nxt.text


def image_id(key):
    return int(re.search(r"img(\d+)\.", key).group(1))


def fetch(key, dest):
    if not dest.exists():
        urllib.request.urlretrieve(f"{BUCKET}/{key}", dest)
    return dest


def stretch(band, lo, hi):
    return (np.clip((band.astype(np.float32) - lo) / (hi - lo), 0, 1) * 255).astype(np.uint8)


def road_mask(geojson_path, src, size):
    mask = Image.new("L", (size, size), 0)
    draw = ImageDraw.Draw(mask)
    feats = json.loads(Path(geojson_path).read_text()).get("features", [])
    for f in feats:
        g = f.get("geometry") or {}
        lines = [g["coordinates"]] if g.get("type") == "LineString" else g.get("coordinates", []) if g.get("type") == "MultiLineString" else []
        lanes = f.get("properties", {}).get("lane_number") or 2
        try:
            lanes = max(1, int(lanes))
        except (TypeError, ValueError):
            lanes = 2
        width = max(4, round(lanes * LANE_M / M_PER_PX))
        for line in lines:
            pts = []
            for lon, lat, *_ in line:
                row, col = src.index(lon, lat)
                pts.append((col / SCALE, row / SCALE))
            if len(pts) >= 2:
                draw.line(pts, fill=255, width=width, joint="curve")
    return mask


def write_patches(out, seed=0):
    """Balanced patch centers: PER_CLASS road and PER_CLASS non-road pixels per tile."""
    out = Path(out)
    rows = list(csv.DictReader(open(out / "labels.csv")))
    rng = np.random.default_rng(seed)
    h = PATCH // 2
    patches = []
    for r in rows:
        mask = np.array(Image.open(out / "masks" / f"{r['tile']}.png")) > 0
        inner = np.zeros_like(mask)
        inner[h:-h, h:-h] = True
        for label in (1, 0):
            ys, xs = np.nonzero(inner & (mask == bool(label)))
            if len(ys) == 0:
                continue
            for k in rng.choice(len(ys), size=min(PER_CLASS, len(ys)), replace=False):
                patches.append({"tile": r["tile"], "y": int(ys[k]), "x": int(xs[k]), "label": label, "split": r["split"]})
    with open(out / "patches.csv", "w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=list(patches[0]))
        w.writeheader()
        w.writerows(patches)
    by = lambda sp, lb: sum(p["split"] == sp and p["label"] == lb for p in patches)
    print(f"patches {len(patches)}: train road {by('train', 1)}, train not {by('train', 0)}, val road {by('val', 1)}, val not {by('val', 0)}")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--images", type=int, default=60, help="how many source images to use (spread evenly)")
    ap.add_argument("--out", default="data/roads")
    ap.add_argument("--raw", default="data/raw")
    ap.add_argument("--val", type=float, default=0.2, help="share of source images for validation")
    ap.add_argument("--patches-only", action="store_true", help="only (re)write patches.csv for an existing --out")
    args = ap.parse_args()
    if args.patches_only:
        write_patches(args.out)
        return

    raw, out = Path(args.raw), Path(args.out)
    (raw / "PS-RGB").mkdir(parents=True, exist_ok=True)
    (raw / "geojson_roads").mkdir(parents=True, exist_ok=True)
    (out / "images").mkdir(parents=True, exist_ok=True)
    (out / "masks").mkdir(parents=True, exist_ok=True)

    keys = sorted((k for k in list_keys(f"{PREFIX}/PS-RGB") if k.endswith(".tif")), key=image_id)
    step = max(1, len(keys) // args.images)
    chosen = keys[::step][: args.images]
    print(f"{len(keys)} source images, using {len(chosen)}")

    def download(key):
        i = image_id(key)
        tif = fetch(key, raw / "PS-RGB" / Path(key).name)
        gj_key = f"{PREFIX}/geojson_roads/SN3_roads_train_AOI_2_Vegas_geojson_roads_img{i}.geojson"
        gj = fetch(gj_key, raw / "geojson_roads" / Path(gj_key).name)
        return i, tif, gj

    with ThreadPoolExecutor(8) as pool:
        files = list(pool.map(download, chosen))
    print("downloaded")

    # Fixed stretch limits from the first images (2nd and 98th percentile per channel)
    sample = []
    for _, tif, _ in files[:20]:
        with rasterio.open(tif) as src:
            a = src.read([1, 2, 3])
            sample.append(a[:, ::8, ::8].reshape(3, -1))
    sample = np.concatenate(sample, axis=1)
    sample = sample[:, sample.min(axis=0) > 0]
    lo, hi = np.percentile(sample, 2, axis=1), np.percentile(sample, 98, axis=1)
    print("stretch limits", lo.round(), hi.round())

    rng = np.random.default_rng(0)
    ids = [i for i, _, _ in files]
    val_ids = set(rng.choice(ids, size=max(1, round(len(ids) * args.val)), replace=False).tolist())

    rows = []
    for i, tif, gj in files:
        with rasterio.open(tif) as src:
            a = src.read([1, 2, 3])
            rgb = np.stack([stretch(a[c], lo[c], hi[c]) for c in range(3)], axis=-1)
            size = a.shape[1] // SCALE
            img = Image.fromarray(rgb).resize((size, size), Image.LANCZOS)
            mask = road_mask(gj, src, size)
            nodata = Image.fromarray(((a.min(axis=0) == 0) * 255).astype(np.uint8)).resize((size, size))
        img_a, mask_a, nd_a = np.array(img), np.array(mask), np.array(nodata)
        for ty in range(0, size - TILE + 1, STRIDE):
            for tx in range(0, size - TILE + 1, STRIDE):
                if (nd_a[ty:ty + TILE, tx:tx + TILE] > 0).mean() > 0.1:
                    continue  # mostly outside the satellite image
                name = f"img{i}_{ty:03d}_{tx:03d}"
                Image.fromarray(img_a[ty:ty + TILE, tx:tx + TILE]).save(out / "images" / f"{name}.jpg", quality=90)
                m = mask_a[ty:ty + TILE, tx:tx + TILE]
                Image.fromarray(m).save(out / "masks" / f"{name}.png", optimize=True)
                frac = float((m > 0).mean())
                rows.append({"tile": name, "image_id": i, "road_fraction": round(frac, 4),
                             "has_road": int(frac >= ROAD_FRACTION), "split": "val" if i in val_ids else "train"})

    with open(out / "labels.csv", "w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=list(rows[0]))
        w.writeheader()
        w.writerows(rows)
    (out / "LICENSE.txt").write_text(
        "Derived from SpaceNet 3 (roads), Las Vegas, https://registry.opendata.aws/spacenet\n"
        "Licensed under CC BY-SA 4.0: https://creativecommons.org/licenses/by-sa/4.0/\n"
        "Changes: 16-bit to 8-bit stretch, resized to half, road masks drawn from GeoJSON center lines, cut into 256 x 256 tiles.\n")
    pos = sum(r["has_road"] for r in rows)
    print(f"tiles {len(rows)} (road {pos}, no road {len(rows) - pos}); train {sum(r['split'] == 'train' for r in rows)}, val {sum(r['split'] == 'val' for r in rows)}")
    write_patches(out)


if __name__ == "__main__":
    main()
