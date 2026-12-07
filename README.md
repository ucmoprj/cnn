# CNN · U-Net · GNN labs

Colab notebooks for the SnapCode course **Deep Learning for Visual and Graph Data** (vgd-101).
One satellite road image runs through the course: CNN → U-Net road mask → skeleton → graph → GNN.

| Notebook | Course step | Open |
|---|---|---|
| `notebooks/ch3_step1_tensors.ipynb` | Ch3 Step 1 · Images as Tensors | [![Open in Colab](https://colab.research.google.com/assets/colab-badge.svg)](https://colab.research.google.com/github/ucmoprj/cnn/blob/main/notebooks/ch3_step1_tensors.ipynb) |
| `notebooks/ch3_step2_dataloader.ipynb` | Ch3 Step 2 · Dataset and DataLoader | [![Open in Colab](https://colab.research.google.com/assets/colab-badge.svg)](https://colab.research.google.com/github/ucmoprj/cnn/blob/main/notebooks/ch3_step2_dataloader.ipynb) |
| `notebooks/ch3_step3_classifier.ipynb` | Ch3 Step 3 · A Small Road Classifier (GPU) | [![Open in Colab](https://colab.research.google.com/assets/colab-badge.svg)](https://colab.research.google.com/github/ucmoprj/cnn/blob/main/notebooks/ch3_step3_classifier.ipynb) |
| `notebooks/ch3_step4_filters.ipynb` | Ch3 Step 4 · What the Filters Learned | [![Open in Colab](https://colab.research.google.com/assets/colab-badge.svg)](https://colab.research.google.com/github/ucmoprj/cnn/blob/main/notebooks/ch3_step4_filters.ipynb) |
| `notebooks/ch3_step5_overfitting.ipynb` | Ch3 Step 5 · Overfitting | [![Open in Colab](https://colab.research.google.com/assets/colab-badge.svg)](https://colab.research.google.com/github/ucmoprj/cnn/blob/main/notebooks/ch3_step5_overfitting.ipynb) |
| `notebooks/ch4_step1_pixels.ipynb` | Ch4 Step 1 · One Label per Pixel | [![Open in Colab](https://colab.research.google.com/assets/colab-badge.svg)](https://colab.research.google.com/github/ucmoprj/cnn/blob/main/notebooks/ch4_step1_pixels.ipynb) |

Each notebook runs top to bottom with **Runtime → Run all**. Steps that train a network say when to switch to a GPU runtime.

## Data

The notebooks download **roads-200** (50 MB): 1,724 tiles of 256 × 256 px with road masks, cut from 200 Las Vegas images of
[SpaceNet 3 (roads)](https://registry.opendata.aws/spacenet), plus `patches.csv` with balanced 32 × 32 patch centers.

- Source license: SpaceNet is licensed under [CC BY-SA 4.0](https://creativecommons.org/licenses/by-sa/4.0/). SpaceNet was accessed in December 2026 from https://registry.opendata.aws/spacenet.
- This derived dataset is shared under the same license. Changes: 16-bit to 8-bit stretch, resized to half, road masks drawn from the GeoJSON center lines (width by lane count), cut into tiles.
- Rebuild it yourself: `python tools/build_dataset.py --images 200 --out data/roads-200` (needs rasterio, shapely, pillow, numpy; downloads about 2 GB of source images over public HTTPS, no AWS account).
- `tools/probe_patch_classifier.py` is the quick check used to size the dataset: a small CNN reaches about 87–90 % on held-out images.
- `tools/overfit_experiments.py` ran the experiments behind Ch3 Step 5 (few source images, augmentation, wrong split).
