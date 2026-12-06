# SkinLens-AI

![SkinLens-AI interface](app/static/gambar-asset.jpeg)

## Overview
Academic research project for binary skin lesion segmentation on dermoscopic images, comparing a baseline **ResUNet** against an attention-enhanced **CBAM-ResUNet** across multiple random seeds (`Seed 29` and `Seed 64`), paired with a local FastAPI inference web interface and Grad-CAM visualization.

## Links
- Dataset: https://www.kaggle.com/datasets/nightfury007/ham10000-isic2018-raw
- Live demo (Hugging Face Spaces): https://huggingface.co/spaces/muhamadhusnaya/SkinLens-AI

## Experiment Versions (`notebooks/`)
Both experiment notebook versions are kept in this repository for transparency and traceability:

| Version | Path | Split Strategy (80 / 10 / 10) | Seeds | Status | Outputs |
| :--- | :--- | :--- | :---: | :--- | :--- |
| **v1** | `notebooks/v1/` | Image-level random split on HAM10000 (`8,012 / 1,001 / 1,002`) + qualitative ISIC 2018 Task 3 test (`1,511` images) | `29`, `64` | **Executed** (current baseline results) | `outputs/v1/` |
| **v2** | `notebooks/v2/` | Lesion-level split grouped by unique `lesion_id` (`HAM10000_metadata`) to prevent data leakage | `29`, `64` | **Draft (not yet executed)** | — |

## Quantitative Results (`v1` — HAM10000 Test Set, 1,002 Images)
Evaluated using `ResNet-34` pretrained encoder (`timm`), `256 x 256` input resolution, `DiceBCELoss`, and `AdamW (lr=1e-5, weight_decay=1e-4)`:

| Seed | Model | Dice Score | IoU (Jaccard) | Precision | Recall |
| :--- | :--- | :---: | :---: | :---: | :---: |
| **Seed 29** | ResUNet | `0.9440` | `0.9023` | `0.9461` | `0.9533` |
| **Seed 29** | CBAM-ResUNet | `0.9438` | `0.9017` | `0.9470` | `0.9521` |
| **Seed 64** | ResUNet | `0.9385 ± 0.0858` | `0.8937 ± 0.1198` | `0.9459 ± 0.0945` | `0.9444 ± 0.0931` |
| **Seed 64** | CBAM-ResUNet | `0.9377 ± 0.0848` | `0.8922 ± 0.1207` | `0.9502 ± 0.0979` | `0.9387 ± 0.0920` |

## Repository Structure
- `app/` — FastAPI inference web application, model definitions, frontend static assets, Dockerfile, and app dependencies.
- `app/models/architectures.py` — `ResUNet` and `CBAMResUNet` definitions (matching `notebooks/v1/` and `notebooks/v2/`).
- `app/main.py` — Local FastAPI server (`POST /predict`) returning segmentation mask and Grad-CAM overlay.
- `notebooks/v1/` — Executed experiment notebooks for Seed 29 and Seed 64 (image-level split).
- `notebooks/v2/` — Draft experiment notebooks for Seed 29 and Seed 64 (lesion-level split via `lesion_id`, not yet executed).
- `outputs/v1/` — Evaluation figures and training log from `v1` experiments (model `*.pth` weights are excluded).
- `data/dataset_info.txt` — Dataset download source, expected local folder layout (`dataverse_files/`), and dataset roles.
- `docs/research_pipeline.md` — Technical summary of the dataset, architecture, training protocol, and evaluation pipeline.
- `requirements-experiments.txt` — Python dependencies for running the Jupyter experiment notebooks.

## Setup

### 1. Clone repository
```bash
git clone https://github.com/muhamadhusnaya/SkinLens-AI.git
cd SkinLens-AI
```

### 2. Install dependencies
For running the **experiment notebooks**:
```bash
pip install -r requirements-experiments.txt
```

For running the **local FastAPI web app**:
```bash
pip install -r app/requirements.txt
```

*(Local `v1` notebooks were executed with `PyTorch 2.4.0+cu121`, `timm 1.0.27`, and `Albumentations 1.4.7` on an NVIDIA GeForce RTX 3050 6GB Laptop GPU.)*

### 3. Prepare dataset (for running notebooks)
Download the dataset from the Kaggle link above (see `data/dataset_info.txt` for details) and place the extracted folders inside `dataverse_files/` at the repository root. Update `BASE_DIR` in Cell 2 of the notebook if your local path differs.

### 4. Prepare model weights (for running local web app)
Because `*.pth` checkpoints are excluded from GitHub, place your trained checkpoints in `app/models/weights/` before starting the app:
- `app/models/weights/best_resunet.pth`
- `app/models/weights/best_cbam_resunet.pth`

## Run Local Web App
```bash
cd app
uvicorn main:app --reload
```

## Run Experiments
```bash
jupyter notebook notebooks/v1/
```
To inspect the lesion-grouped split draft (`v2`), open `notebooks/v2/`.

## Notes
- Raw datasets (`dataverse_files/`), virtual environments, and `*.pth` model weights are not tracked on GitHub.
- `outputs/v1/log.txt` contains the Seed 64 Kaggle Tesla T4 training log (captured up to CBAM-ResUNet Epoch 91/100); full final metrics are recorded inside `notebooks/v1/`.

## Credits
Tim Peneliti:
- Muhamad Husnaya
- Elisabet Cynthia A
- Tyas Imandri P
- Adit Ulil A

## License
This codebase is licensed under the [MIT License](LICENSE). Dataset usage follows the original HAM10000 and ISIC 2018 dataset provider terms.
