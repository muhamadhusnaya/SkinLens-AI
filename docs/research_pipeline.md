# Research Pipeline

## 1. Dataset Preparation
- **HAM10000 (Quantitative Train / Validation / Test):**
  - Uses `10,015` RGB dermoscopic images (`HAM10000_images_combined_600x450/`) paired with binary ground-truth lesion segmentation masks (`HAM10000_segmentations_lesion_tschandl/`).
  - Split ratio: **80% Train / 10% Validation / 10% Test** using fixed random seeds (`Seed 29` and `Seed 64`).
  - **v1 (`notebooks/v1/`, executed):** Image-level random split (`8,012` train / `1,001` val / `1,002` test).
  - **v2 (`notebooks/v2/`, draft / not yet executed):** Lesion-level split grouped by unique `lesion_id` from `HAM10000_metadata` to prevent data leakage across splits.
- **ISIC 2018 Task 3 Test (Qualitative Generalization Only):**
  - Uses `1,511` dermoscopic test images (`ISIC2018_Task3_Test_Images/`).
  - Because this Task 3 test split does not include segmentation masks, it is used strictly for qualitative segmentation inspection and Grad-CAM visualization.

## 2. Preprocessing and Augmentation (`Albumentations`)
- Resize all images and masks to `256 x 256`.
- Normalize RGB images using ImageNet statistics (`mean=[0.485, 0.456, 0.406]`, `std=[0.229, 0.224, 0.225]`) and convert to PyTorch tensors (`ToTensorV2`).
- Apply synchronized spatial augmentations on **training data only** (`p=0.5`):
  - `HorizontalFlip`
  - `VerticalFlip`
  - `RandomRotate90`
  - `ShiftScaleRotate` (`shift_limit=0.05`, `scale_limit=0.1`, `rotate_limit=15`)
- Keep validation and test transforms deterministic (resize + ImageNet normalize + tensor conversion only).

## 3. Model Architectures (`app/models/architectures.py`)
- **Baseline — `ResUNet`:**
  - Pretrained `resnet34` encoder (`timm`, `features_only=True`, 5 feature stages).
  - Four decoder stages (`DecoderBlock`: `ConvTranspose2d` upsampling + skip concatenation + two `3x3 Conv-BatchNorm-ReLU` layers with channels `256 -> 128 -> 64 -> 32`), followed by `2x` bilinear upsampling, `1x1 Conv`, and `Sigmoid`.
- **Attention Model — `CBAM-ResUNet`:**
  - Identical `resnet34` encoder and decoder backbone, extended with sequential **Convolutional Block Attention Modules (CBAM)** (Channel Attention via GAP/GMP + Shared MLP with `reduction_ratio=16`, followed by `7x7` Spatial Attention).
  - CBAM blocks are placed at the **bottleneck (`features[4]`)** and at the **end of each decoder block (`CBAMDecoderBlock`, after `conv_block`)**.
- Both models share the same input resolution, loss function, optimizer, and data splits for fair comparison.

## 4. Training Protocol (Actual Notebook Configuration)
- **Batch Size:** `8` (`num_workers=0` for Windows Jupyter stability).
- **Loss Function:** `DiceBCELoss` (`BCELoss + Dice Loss`).
- **Optimizer:** `AdamW` (`lr=1e-5`, `weight_decay=1e-4`).
- **Learning Rate Scheduler:** Disabled (`scheduler=None`; `ReduceLROnPlateau` is commented out in `v1` and `v2` notebooks).
- **Epochs & Early Stopping:** Up to `100` epochs with Early Stopping (`patience=50`) monitoring validation loss; best checkpoints are saved dynamically per seed (`best_resunet_seed{SEED}.pth`, `best_cbam_resunet_seed{SEED}.pth`).

## 5. Evaluation & Result Analysis
- Evaluate best checkpoints on the HAM10000 independent test split (`threshold=0.5`).
- Quantitative metrics: **Dice Score (DSC)**, **IoU / Jaccard**, **Precision**, and **Recall**.
- Visual & diagnostic outputs (`outputs/v1/`):
  - Training and validation convergence curves (loss and Dice).
  - Pixel-level confusion matrices.
  - Qualitative segmentation comparisons against ground truth.
  - Grad-CAM activation heatmaps hooked on `decoder1` (on both HAM10000 test samples and ISIC 2018 Task 3 test images).
