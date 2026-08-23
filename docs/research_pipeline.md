# Research Pipeline

## 1. Dataset preparation
- Use HAM10000 and ISIC2018 dermoscopic images.
- Pair each image with its corresponding segmentation mask.
- Split data into train, validation and test subsets using fixed random seeds.

## 2. Preprocessing and augmentation
- Resize images and masks to `256 x 256`.
- Normalize RGB images using ImageNet statistics.
- Apply lightweight augmentations on training data only: flip, rotation and shift-scale-rotate.
- Keep validation and test transforms deterministic.

## 3. Model architecture
- Baseline: ResUNet with ResNet encoder.
- Attention model: CBAM-ResUNet with channel and spatial attention in skip connections.
- Both models use the same input resolution and training configuration for fair comparison.

## 4. Training protocol
- Optimizer: AdamW.
- Loss: BCE Loss + Dice Loss.
- Scheduler: ReduceLROnPlateau.
- Early stopping based on validation loss.
- Run experiments with multiple seeds to evaluate robustness.

## 5. Evaluation
- Evaluate on an independent test split.
- Metrics: Dice Score, IoU/Jaccard, Precision and Recall.
- Compare quantitative metrics across models and seeds.

## 6. Result analysis
- Plot convergence curves for training and validation.
- Generate confusion matrices.
- Visualize qualitative segmentation examples.
- Use Grad-CAM-style visualization to inspect model attention behavior.
