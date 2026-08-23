# SkinLesion‑AI (private research repo)

## Overview
Research project for skin lesion segmentation using raw dermoscopic images. Implements two attention‑based UNet variants (SA‑ResUNet, CBAM‑ResUNet) and evaluates them on multi‑seed splits of HAM10000 and ISIC‑2018 datasets.

## Repository structure
- `data/dataset_info.txt` – description of external datasets (not included).
- `src/` – model definitions (`src/models/architectures.py`) and training/inference scripts.
- `notebooks/` – reproducible Jupyter notebooks (`integrated_segmentation_*.ipynb`).
- `results/` – generated figures, logs and CSV metrics (weights excluded). 
- `docs/research_pipeline.md` – concise pipeline description (adapted from `Rencana_Eksperimen_Segmentasi.md`).
- `requirements.txt` – Python dependencies.
- `.gitignore` – excludes virtualenvs, raw data, model weights (`*.pth`) and deployment code.

## Setup
```bash
# clone (private) repository
git clone https://github.com/muhamadhusnaya/SkinLens-AI.git
cd SkinLens-AI
# create data folder and place downloaded datasets as described in data/dataset_info.txt
mkdir data
# install dependencies
pip install -r requirements.txt
```

## Run experiments
```bash
# launch notebook server
jupyter notebook notebooks/v1/
# or run training script (example)
python src/train.py --seed 29
```

## Results
Figures and metrics are stored in `results/`. Model weight files (`*.pth`) are tracked with Git‑LFS and are **not** pushed by default.

## License
MIT (see LICENSE file).
