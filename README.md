# SkinLens-AI

![SkinLens-AI interface](app/static/gambar-asset.jpeg)

## Overview
Private research project for skin lesion segmentation using dermoscopic images. The local structure is kept as-is so the repository follows the working project layout.

## Links
- Dataset: https://www.kaggle.com/datasets/nightfury007/ham10000-isic2018-raw
- Experiment website: https://huggingface.co/spaces/muhamadhusnaya/SkinLens-AI

## Repository structure
- `app/` – working application code, model architecture, static files, and app requirements.
- `app/models/architectures.py` – ResUNet and CBAM-ResUNet definitions.
- `app/main.py` – local FastAPI inference interface.
- `notebooks/` – experiment notebooks for seed 29 and seed 64.
- `outputs/` – experiment figures and logs; model weights are excluded.
- `data/dataset_info.txt` – dataset description only; raw datasets are not included.
- `docs/research_pipeline.md` – research pipeline summary.

## Setup
```bash
git clone https://github.com/muhamadhusnaya/SkinLens-AI.git
cd SkinLens-AI
pip install -r app/requirements.txt
```

## Run local app
```bash
cd app
uvicorn main:app --reload
```

## Run experiments
```bash
jupyter notebook notebooks/v1/
```

## Notes
Raw datasets, virtual environments, and `*.pth` model weights are not uploaded to GitHub.

## Credits
Tim Peneliti:
- Muhamad Husnaya — [LinkedIn](https://www.linkedin.com/in/username)
- Elisabet Cynthia A — [LinkedIn](https://www.linkedin.com/in/username)
- Tyas Imandri P — [LinkedIn](https://www.linkedin.com/in/username)
- Adit Ulil A — [LinkedIn](https://www.linkedin.com/in/username)

## Research license
This repository is intended for private academic research and experiment documentation. Dataset usage follows the original dataset provider terms.
