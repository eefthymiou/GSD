# GSD — Gaussian Splat Diffusion

**A Gaussian Splat Diffusion Framework for 3D Object Generation**

GSD is a research framework for generating 3D objects as Gaussian splats from random noise. The thesis explores unconditional chair generation using the ShapeSplats dataset. A shared latent embedding guides both the placement of splat centroids and the prediction of their attributes.

![scene](scene.png)

## Overview

A splat is represented by 14 values describing its position, opacity, scale, rotation and color. GSD separates generation into two stages.

1. **Centroid generation** uses [Sparse Point–Voxel Diffusion (SPVD)](https://github.com/JohnRomanelis/SPVD_Lightning) to generate the 3D positions of the splats, conditioned on a global latent vector.
2. **Attribute generation** uses a variational autoencoder (VAE) to decode the same latent vector into three plane feature maps. Lightweight multilayer perceptrons sample these maps at the generated centroids to predict scale, rotation and color. Opacity is fixed during preprocessing.

A latent diffusion model (LDM) samples the shared vector from noise. The resulting centroids and attributes are combined into a Gaussian splat model that can be exported to PLY for viewing.

```mermaid
flowchart TD
    N[Random noise] --> L[Latent diffusion model]
    L --> Z[Shared latent vector]
    Z --> C[SPVD centroid generation]
    Z --> V[VAE plane decoder]
    C --> A[Sample plane features and decode attributes]
    V --> A
    C --> O[Gaussian splats]
    A --> O
```

## Thesis experiment

The thesis uses the chair category (`03001627`) of ShapeSplats, with 10,000 splats per object. The reported split contains 5,420 training and 1,355 validation models. Preprocessing centers and scales positions, transforms scales, normalizes quaternions, fixes opacity and rescales the DC color coefficients.

Qualitative samples show variation in chair geometry and color. Thin structures such as legs and armrests can appear thicker or less defined, and some samples show abrupt color transitions. Evaluation in the thesis focuses on chairs.

## Repository guide

| Path | Purpose |
| --- | --- |
| `train.py` | Train the attribute/VAE model or latent diffusion model using an experiment specification. |
| `train_diffusion.py` | Train the point–voxel diffusion model. |
| `test.py` | Evaluate the modulation model on validation data. |
| `models/` | Gaussian attribute model, VAE, latent diffusion and sparse point–voxel network. |
| `dataloader/` | Load Gaussian PLY files, embeddings and point clouds. |
| `diff_utils/` | Diffusion and model helpers. |
| `config/` | Example `specs.json` files and saved code snapshots for each training phase. |
| `scripts/` | Dataset download, extraction, splitting and centroid preparation utilities. |
| `notebooks/` | Data inspection, embedding preparation, evaluation and inference notebooks. |
| `utils/` | Conversion, visualization and experiment utilities. |

## Getting started

### Environment

The implementation uses PyTorch and PyTorch Lightning. Sparse point–voxel operations use TorchSparse. The thesis experiments ran on NVIDIA A100 GPUs. A CUDA-capable GPU is recommended for training.

Clone the repository and create a Python environment.

```bash
git clone https://github.com/eefthymiou/GSD.git
cd GSD
python3 -m venv .venv
source .venv/bin/activate
```

Install a PyTorch build compatible with your CUDA setup using the [PyTorch installation guide](https://pytorch.org/get-started/locally/). Then install the common Python dependencies.

```bash
python -m pip install pytorch-lightning numpy pandas einops tqdm wandb plyfile scikit-learn fastcore huggingface_hub
```

Install [TorchSparse](https://torchsparse-docs.github.io/getting_started/installation.html) for the installed PyTorch and CUDA versions. The repository does not include a pinned environment file, so package compatibility may need adjustment for your platform. Some notebooks may require additional packages.

### Data preparation

1. Request access to [ShapeSplatsV1](https://huggingface.co/datasets/ShapeNet/ShapeSplatsV1) and review its access conditions. The dataset is distributed under ShapeNet terms for non-commercial research and education.
2. Download the chair archives `03001627_0.zip` and `03001627_1.zip` into a local directory.
3. Extract, downsample and split the files. Replace the paths below with your own.

```bash
python scripts/unzip_split_data.py \
  --zip_dir /path/to/archives \
  --extract_root /path/to/extracted \
  --output_dir /path/to/data/gaussian_splats/03001627 \
  --target_samples 10000 --val_size 0.2 --seed 42
```

The script writes `train/` and `val/` PLY files and skips files with fewer than the requested number of splats. The data loader applies parameter normalization when reading each model.

## Training

Training is organized into four phases. The table follows the thesis phase numbering. The `stage2_1` and `stage2_2` directory names in the repository are in the opposite order. Copy each example `specs.json` into a separate experiment directory and update its paths to match your machine. Set `num_epochs`, learning rates and other settings as needed. Keep each output directory available to later phases.

For example, prepare the directories before editing the specifications.

```bash
mkdir -p experiments/phase1_1 experiments/phase1_2 experiments/phase2_1 experiments/phase2_2
cp config/stage1_1/all/v1/specs.json experiments/phase1_1/
cp config/stage1_2/v1/specs.json experiments/phase1_2/
cp config/stage2_2/v1/specs.json experiments/phase2_1/
cp config/stage2_1/v1/specs.json experiments/phase2_2/
```

| Phase | Component | Example configuration |
| --- | --- | --- |
| 1.1 | PointNet and attribute decoders | `config/stage1_1/all/v1/specs.json` |
| 1.2 | VAE and attribute reconstruction | `config/stage1_2/v1/specs.json` |
| 2.1 | Conditional centroid diffusion | `config/stage2_2/v1/specs.json` |
| 2.2 | Latent diffusion | `config/stage2_1/v1/specs.json` |

### Phase 1.1 — Attribute reconstruction

Train the PointNet-based feature encoder and the scale, rotation and color decoders on the PLY files. The root `train.py` currently imports the VAE version of `CombinedModel`. For this baseline phase, change that import to `from models.combined_model import CombinedModel`. Restore `from models.combined_model_vae import CombinedModel` for the next phase. For both modulation phases, change the `best_ckpt` monitor in `train.py` from `val-diff_1000_loss` to `val-loss`. Restore the diffusion monitor for phase 2.2.

Set `training_task` to `modulation`, set `train_data_path` and `val_data_path` to the prepared splits, and set `gs_model_pth_path` and `save_path` to the phase 1.1 output directory. The baseline model saves `gs_model.pth` in `gs_model_pth_path`.

```bash
python train.py --exp_dir experiments/phase1_1 --batch_size 4 --workers 4 --wan 0
```

### Phase 1.2 — VAE

With the VAE import restored, set `gs_model_pth_path` to the directory containing the phase 1.1 `gs_model.pth`. Set `save_path` to the phase 1.2 output directory and keep the train and validation paths configured. This phase learns a regularized latent representation of the plane features.

```bash
python train.py --exp_dir experiments/phase1_2 --batch_size 4 --workers 4 --wan 0
```

### Phase 2.1 — Centroid diffusion

Use the VAE embeddings as conditioning for SPVD. The [embedding notebooks](notebooks/) including `embeddings_generation.ipynb` and `generate_latent.ipynb` contain preparation examples. Set `dataset_args.path` to the root containing the category and its PLY splits, `dataset_args.emb_path` to the embedding root, and `train_args.categories` to the desired categories. The example uses `chair` and `global_emb` conditioning. Check that the embeddings correspond to the same objects as the PLY files. Standardize the embeddings using statistics from the training split and retain those statistics for inference.

```bash
python train_diffusion.py --exp_dir experiments/phase2_1 --batch_size 32 --workers 4
```

### Phase 2.2 — Latent diffusion

Train the LDM on the exported embeddings. The `EmbeddingLoader` expects this layout.

```text
embeddings/
  03001627/
    latent_mu_stats.pt
    train/
      03001627-<uid>/pooled_emb_0.pt
    val/
      03001627-<uid>/pooled_emb_0.pt
```

Set `training_task` to `diffusion` and set `embeddings_data_path` to the `embeddings/` root. The example phase 2.2 specification uses `latent_data_path`, while the current `train.py` reads `embeddings_data_path`. Set the latter in your experiment copy. Restore the VAE model import and the `val-diff_1000_loss` checkpoint monitor in `train.py`.

```bash
python train.py --exp_dir experiments/phase2_2 --batch_size 4 --workers 4 --wan 0
```

`train_diffusion.py` configures a Weights & Biases logger. Configure W&B before running it, or use its offline mode if appropriate. In `train.py`, `--wan 0` selects CSV logging.


## Inference and visualization

The [final inference notebook](notebooks/final_inference.ipynb) is the starting point for sampling. Update the paths to the trained LDM, SPVD and VAE/attribute checkpoints and the training-set latent statistics used for standardization. The sampling sequence is

1. Sample a latent vector with the LDM.
2. Generate centroids with SPVD conditioned on that vector.
3. Decode the latent vector into plane features and predict attributes at the centroids.
4. Export the combined splats to a PLY file for visualization.

Open an exported PLY in [SuperSplat](https://playcanvas.com/products/supersplat) to inspect the result. The root `test.py` supports modulation evaluation. Its `combined` branch calls `test_generation`, which is not defined in that script. Use the inference notebook for the full sampling workflow.

### View the sample PLY files

1. Open the [Google Drive folder](https://drive.google.com/drive/folders/1eV9JmOxrn0JBwqFZ8EeRvO6b-UyPJ7j5?usp=sharing) and download a `.ply` file.
2. Open the [SuperSplat Editor](https://superspl.at/editor).
3. Drag the downloaded file into the editor to view and explore the Gaussian splats.

## Demo video

[![Watch the GSD demo on YouTube](https://img.youtube.com/vi/SPxIia8AtEo/hqdefault.jpg)](https://www.youtube.com/watch?v=SPxIia8AtEo)

## Thesis affiliation

This project is part of the thesis by **Ioannis Efthymiou** at the **University of Patras, Department of Electrical and Computer Engineering**, under the supervision of **Professor Konstantinos Moustakas**.

## References

- *GSD: A Gaussian Splat Diffusion Framework for 3D Object Generation*, Ioannis Efthymiou and Konstantinos Moustakas.
- [Efficient and Scalable Point Cloud Generation with Sparse Point-Voxel Diffusion Models](https://arxiv.org/abs/2408.06145)
- [ShapeSplat: A Large-scale Dataset of Gaussian Splats and Their Self-Supervised Pretraining](https://arxiv.org/abs/2408.10906).
- [TorchSparse documentation](https://torchsparse-docs.github.io/).
