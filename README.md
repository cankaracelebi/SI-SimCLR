# Evaluating and Extending SI-SimCLR for ALS Astrocyte Microscopy

[**Models & embeddings (v1.0)**](https://github.com/cankaracelebi/SI-SimCLR/releases/tag/v1.0) ·
[**Dataset (Zenodo)**](https://doi.org/10.5281/zenodo.19553134) ·
[**Lab preprint**](https://doi.org/10.64898/2026.05.30.728966) ·
[**Lab repository**](https://github.com/AI-for-RNA-Biology/SI-SimCLR)

Ziyad Staehelin, Can Karaçelebi, Victor Loshkarev
EPFL CS-433 Machine Learning (ML4Science), with the Department for BioMedical Research (DBMR), University of Bern

SI-SimCLR learns embeddings of iPSC-derived astrocyte images with spatially adjacent crops as positive pairs, and the lab builds a morphological atlas of cell substates from them. This fork evaluates and extends it:

- **Label-free model selection.** RankMe picks the temperature and graph modularity picks the number of substates. Both recover the lab's choices (τ = 0.1, K close to 12).
- **Held-out evaluation.** We test on unseen wells, cell lines, patients and batches. ALS ROC-AUC falls from 0.90 on new wells of training donors to 0.76 on unseen patients.
- **New encoders and pairings.** ConvNeXt-Pico, ViT-S/8, ImageNet initialization, and plate- or donor-aware pairing. Retraining improves transfer to unseen batches more than the backbone does.
- **Atlas transfer.** We rebuild the atlas in every batch and test whether the E1 atlas transfers to the other batches.

![pipeline](docs/pipeline.png)

## Main results

ALS ROC-AUC on unseen patients (E1+E4) and unseen batches (leave-one-batch-out, mean of four), and adjusted Rand index (ARI) of a fixed UMAP clustering with the condition and batch labels. ConvNeXt and ViT rows are means of 3 training seeds.

| Encoder | Cond. ARI ↑ | Unseen patients ↑ | Unseen batch ↑ | Batch ARI ↓ |
|---|:-:|:-:|:-:|:-:|
| ImageNet ResNet-50 | 0.100 | 0.712 | 0.692 | 0.153 |
| Standard SimCLR | 0.083 | 0.654 | 0.570 | 0.101 |
| DINO ViT-S/16 (ImageNet) | 0.135 | **0.778** | 0.648 | 0.182 |
| SI-SimCLR ResNet-18 (lab) | **0.282** | 0.763 | 0.711 | 0.309 |
| SI-SimCLR ViT-S/8 (ours) | 0.215 | 0.740 | 0.655 | 0.335 |
| SI-SimCLR ConvNeXt-Pico (ours) | 0.247 | 0.709 | **0.776** | 0.331 |
| + same-plate negatives | 0.204 | 0.702 | 0.686 | **0.098** |
| + cross-plate NNCLR | 0.263 | 0.728 | 0.755 | 0.329 |
| + cross-donor NNCLR | 0.259 | 0.715 | 0.742 | 0.331 |
| + same-well positives | 0.284 | 0.736 | 0.765 | 0.250 |

## Installation

```bash
git clone https://github.com/cankaracelebi/SI-SimCLR.git && cd SI-SimCLR
conda create -n si-simclr python=3.11 && conda activate si-simclr
pip install torch==2.5.1 torchvision==0.20.1 --index-url https://download.pytorch.org/whl/cu121
pip install -r ml-project/requirements.txt
pip install jupyter   # only for the notebooks
cp configs/env_template.yml configs/env.yml   # set image_root_dir: data/processed_crops/images
```

Use `ml-project/requirements.txt`, not `environment.yml` (the lab's original environment, which lacks timm, umap-learn and POT). A CUDA GPU is preferred for training. Training also runs on CPU with `--cpu --batch-size 64`. It needs about 8 GB of RAM (batch 128 needs more than 11 GB), and one epoch takes about 35 minutes on 6 cores. The evaluation and atlas scripts run on CPU.

## Data

```bash
bash download_data.sh
```

This downloads the 19,326 crops and their annotations from [Zenodo](https://doi.org/10.5281/zenodo.19553134) into `data/processed_crops/images/` and `data/annotations_processed_crops.csv`. It also writes `data/crop16_EF_2405.csv`, the same annotations in the lab's format (batch-prefixed plates and the lab's cell-line names), which most scripts read.

## Pretrained models

All checkpoints are seed 42, τ = 0.1, 200 epochs, 112×112 crops. Each comes with the embeddings of all 19,326 crops. The release also has the seed 43 and 44 embeddings of the ConvNeXt-Pico and ViT-S/8 models (`embeddings_<model>_s43.csv.gz`, `_s44`), which the tables average. The released ResNet-18 is the τ = 0.1 run of our temperature sweep. It is not one of the five ResNet-18 runs in Table IV.

| Encoder | Pairing | Checkpoint | Embeddings |
|---|---|---|---|
| ResNet-18 (CIFAR stem) | adjacent crops | [.pt](https://github.com/cankaracelebi/SI-SimCLR/releases/download/v1.0/si_simclr_resnet18_tau0p1_s42.pt) | [.csv.gz](https://github.com/cankaracelebi/SI-SimCLR/releases/download/v1.0/embeddings_resnet18_tau0p1_s42.csv.gz) |
| ConvNeXt-Pico | adjacent crops | [.pt](https://github.com/cankaracelebi/SI-SimCLR/releases/download/v1.0/si_simclr_convnext_pico_tau0p1_s42.pt) | [.csv.gz](https://github.com/cankaracelebi/SI-SimCLR/releases/download/v1.0/embeddings_convnext_pico_tau0p1_s42.csv.gz) |
| ViT-S/8 | adjacent crops | [.pt](https://github.com/cankaracelebi/SI-SimCLR/releases/download/v1.0/si_simclr_vits8_tau0p1_s42.pt) | [.csv.gz](https://github.com/cankaracelebi/SI-SimCLR/releases/download/v1.0/embeddings_vits8_tau0p1_s42.csv.gz) |
| ConvNeXt-Pico | same-plate negatives | [.pt](https://github.com/cankaracelebi/SI-SimCLR/releases/download/v1.0/si_simclr_convnext_pico_same_plate_s42.pt) | [.csv.gz](https://github.com/cankaracelebi/SI-SimCLR/releases/download/v1.0/embeddings_convnext_pico_same_plate_s42.csv.gz) |
| ConvNeXt-Pico | same-well positives | [.pt](https://github.com/cankaracelebi/SI-SimCLR/releases/download/v1.0/si_simclr_convnext_pico_same_well_s42.pt) | [.csv.gz](https://github.com/cankaracelebi/SI-SimCLR/releases/download/v1.0/embeddings_convnext_pico_same_well_s42.csv.gz) |
| ConvNeXt-Pico | + cross-plate NNCLR | [.pt](https://github.com/cankaracelebi/SI-SimCLR/releases/download/v1.0/si_simclr_convnext_pico_nnclr_cross_plate_s42.pt) | [.csv.gz](https://github.com/cankaracelebi/SI-SimCLR/releases/download/v1.0/embeddings_convnext_pico_nnclr_cross_plate_s42.csv.gz) |
| ConvNeXt-Pico | + cross-donor NNCLR | [.pt](https://github.com/cankaracelebi/SI-SimCLR/releases/download/v1.0/si_simclr_convnext_pico_nnclr_cross_donor_s42.pt) | [.csv.gz](https://github.com/cankaracelebi/SI-SimCLR/releases/download/v1.0/embeddings_convnext_pico_nnclr_cross_donor_s42.csv.gz) |

Load an encoder and embed a crop (run from the repository root):

```python
import sys; sys.path.insert(0, "ml-project/training")
import torch
import torchvision.transforms as T
from PIL import Image
from train_si_simclr import SISimCLRModel

c = torch.load("si_simclr_convnext_pico_tau0p1_s42.pt", map_location="cpu", weights_only=False)
a = c["args"]
model = SISimCLRModel(a["backbone"], img_size=a["img_size"], small_stem=a["small_stem"],
                      freeze_patch_proj=a["freeze_patch_proj"])
model.backbone.load_state_dict(c["encoder"])
model.eval()

tf = T.Compose([T.Resize((112, 112)), T.ToTensor()])
x = tf(Image.open("data/processed_crops/images/E1-P1-RW2-CW11-F1-CR11_16.tif").convert("RGB")).unsqueeze(0)
with torch.no_grad():
    emb = model.encode(x)  # (1, 512), 384 for ViT-S/8
```

Call `model.eval()` before embedding, otherwise drop-path and BatchNorm change the output. Inputs are RGB crops resized to 112×112 and scaled to [0, 1], without ImageNet normalization. The released embeddings were computed on GPU with bf16 autocast and match the checkpoints (cosine similarity above 0.9999).

The baseline embeddings (handcrafted features, ImageNet ResNets, Standard SimCLR, uniDINO, CellPaint-SSL, the lab's SI-SimCLR ResNet-18) are not public. They are available from the lab on request. They go into `embeddings/` under the names in `configs/embeddings_registry.yml`. Our own rows need only the release files above.

## Reproducing the report

Paths in this section are relative to `ml-project/` unless they start with `ml-project/`.

**Training.** ConvNeXt-Pico, seeds 42–44:

```bash
python ml-project/training/train_si_simclr.py --exp-name convnext_pico_tau0p1_s43 \
  --backbone convnext_pico --small-stem --img-size 112 --batch-size 128 --epochs 200 \
  --lr 1e-3 --warmup-epochs 15 --temperature 0.1 --seed 43 \
  --gpu-cache --channels-last --compile default --amp-dtype bf16
```

This needs more than 8 GB of GPU memory. On an 8 GB GPU, use `--batch-size 64` (about 35 s per epoch on an RTX 3060 Ti). For a quick check, add `--epochs 2 --max-steps 50` (for the NNCLR variants also `--nnclr-warmup 1`, since the NNCLR term only starts after the warm-up epochs). Checkpoints go to `results/si_simclr_backbones/<exp-name>/` and embeddings to `embeddings/SI_SimCLR_<exp-name>.csv`.

Pairing variants add `--negatives same_plate`, `--nnclr cross_plate|cross_donor --nnclr-weight 0.5 --nnclr-warmup 20`, or `--pairing same_well` (all in `training/run_pairing_queue.sh`). ViT-S/8 is in `training/run_queue.sh` (the released ViT-S/8 also used `--gpu-cache --compile default --amp-dtype bf16`). The 5-seed ResNet-18 runs (from scratch vs. ImageNet initialization) were trained on EPFL's Kuma cluster.

**Temperature selection (Fig. 4).** `training/run_tau_sweep.sh` and `run_convnext_tau_sweep.sh` train the sweeps. `analysis/select_tau_rankme.py` scores them with RankMe. The release has the 13 ConvNeXt-Pico sweep embeddings (`SI_SimCLR_tau_sweep_convnext_pico_tau*_s42.csv.gz`). Unzip them into `embeddings/` with `gunzip embeddings/SI_SimCLR_tau_sweep_*.gz` and run it with `--pattern "embeddings/SI_SimCLR_tau_sweep_convnext_pico_tau*_s42.csv"`. The ResNet-18 curve uses the lab's sweep (`analysis/run_repquali.py`), which is not public.

**Benchmark (Tables II and IV).** Put the release `embeddings_*.csv.gz` files in `embeddings/` (no need to unzip) and run, from the repository root:

```bash
OMP_NUM_THREADS=1 python ml-project/analysis/eval_pairing_variants.py --out-dir results/table2_s42 --models \
  "CNx=embeddings_convnext_pico_tau0p1_s42.csv.gz" \
  "CNx_same_plate=embeddings_convnext_pico_same_plate_s42.csv.gz" \
  "CNx_cross_plate=embeddings_convnext_pico_nnclr_cross_plate_s42.csv.gz" \
  "CNx_cross_donor=embeddings_convnext_pico_nnclr_cross_donor_s42.csv.gz" \
  "CNx_same_well=embeddings_convnext_pico_same_well_s42.csv.gz" \
  "ViT-S8=embeddings_vits8_tau0p1_s42.csv.gz"
```

The ConvNeXt and ViT rows of the tables are means of seeds 42, 43 and 44. Repeat the command with `_s43` and `_s44` and average. Seed 42 alone differs from the tables by up to 0.04. With all three seeds, our rerun from a fresh clone matched Tables II and IV within 0.01. The baseline rows use the lab's embeddings, passed as registry keys (for example `--models "DINO=dino_vits16_imagenet"`, keys in `configs/embeddings_registry.yml`). Each encoder takes 5–10 minutes on one CPU core. UMAP-based ARIs can differ by up to 0.02 on other hardware or library builds. AUCs agree within 0.01.

**Patient-disjoint CV (Figs. 10 and 11).** Run `analysis/run_convnext_3_1.py` before `analysis/run_patient_disjoint_cv.py`, with `OMP_NUM_THREADS=8` on a shared machine. `run_convnext_3_1.py` also needs the outputs of `analysis/run_repquali.py`, which uses the lab's embeddings. Figs. 10 and 11 use an earlier ViT-S/8 run that is not released, so the ViT-S/8 values there differ from the released seed 42 by up to 0.10.

**Atlas (Tables VI and VII).** Run the steps in this order:

1. `analysis/run_atlas.py` and `analysis/run_atlas_convnext.py`: E1 clustering methods for ResNet-18 and ConvNeXt-Pico (about 25 and 18 minutes on 8 cores, independent of each other).
2. `jupyter nbconvert --to notebook --execute ml-project/notebooks/replication_ot.ipynb`: per-batch atlases and OT graphs, Table VII (about 2 minutes).
3. `analysis/analyze_3_3_ot.py`, `run_advanced_ot_3_3.py` and `test_3_3_generalization.py`: OT analysis and atlas transfer. They read the notebook outputs in `results/atlas_per_batch/`.
4. `OMP_NUM_THREADS=1 NUMBA_NUM_THREADS=1 python ml-project/analysis/eval_pairing_atlas.py`: Table VI. Its results change with the number of threads.

2-D UMAP layouts depend on the CPU, so the UMAP plots and the UMAP-K-means scores can differ slightly on another machine. Spectral-A and the OT results do not change. Our rerun from a fresh clone matched Table VII and the OT numbers exactly.

**Figures.** The figure scripts read `results/`, which is not in the repository, so run the analysis steps first. Each script writes its figure under `results/` (`plot_pipeline_main.py` writes to `ml-project/figures/` unless you pass `--out`). On Linux, install the Liberation Sans font (`fonts-liberation`) to get the exact figure layout.

| Report item | Script (`ml-project/`) |
|---|---|
| Fig. 1 (pipeline) | `figures/plot_pipeline_main.py` |
| RankMe, splits, well ARI vs AUC, batch transfer, clustering, atlas transfer | `figures/make_report_figures.py` |
| Detailed pipeline | `figures/make_pipeline_figure.py` |
| Encoder architectures | `figures/arch3d/fig_arch3d.tex` |
| E1 atlases of the four clustering methods | `figures/plot_atlas_methods.py` |
| Well ARI per batch, E4 plate shift, plate entropy, fixed vs tuned UMAP | `figures/make_case_plots.py` |
| UMAP grid of all baselines | `figures/fig2a_umap.py` |
| UMAP grid of our backbones | `analysis/eval_backbones.py` |
| Patient pairs, TIC across donors | `analysis/run_patient_disjoint_cv.py` |
| Per-batch atlases, enrichment, montages, FGW couplings | `figures/replot_3_3_tic.py --montage-batches E1 E2 E3 E4` |
| OT transition graphs | `figures/plot_wide_ot_graphs.py` |
| OT node roles, condition flows, cosine OT graphs, OT methods | `figures/plot_ot_appendix.py` |
| Clustering methods, UMAP scale and eigenspectra (ResNet-18 and ConvNeXt-Pico) | `figures/plot_clustering_appendix.py` |
| Table VII (atlas per batch, transfer) | `notebooks/replication_ot.ipynb`, `analysis/test_3_3_generalization.py` |
| Table VI (atlas across pairing variants) | `analysis/eval_pairing_atlas.py` |

## Repository structure

```
ml-project/training/    SI-SimCLR training (backbones, pairing variants, seeds) and temperature sweeps
ml-project/analysis/    metrics from embeddings, written to results/
ml-project/figures/     report figures from results/
ml-project/notebooks/   per-batch atlas replication and exploration
SI-SimCLR/, utils/      the lab's trainer and helpers (unchanged)
configs/                paths and the embeddings registry
data/, embeddings/, results/   inputs and outputs (not versioned)
```

## Citation

This work builds on SI-SimCLR and its dataset. Please cite them:

```bibtex
@article{sisimclr2026,
  author  = {Messori, Elisa and Taha, Doaa and Fournier, Lisa and {Foix Romero}, Anna and Uhlmann, Virginie and Frossard, Pascal and Vincent-Cuaz, C{\'e}dric and Patani, Rickie and Luisier, Rapha{\"e}lle},
  title   = {Topology-aware reconstruction of cellular state landscapes from microscopy using self-supervised learning},
  journal = {bioRxiv},
  year    = {2026},
  doi     = {10.64898/2026.05.30.728966}
}

@misc{sisimclr_data,
  author       = {Messori, Elisa and Taha, Doaa and Patani, Rickie and Luisier, Rapha{\"e}lle},
  title        = {Cultures of healthy and {ALS} {iPSCs}-derived astrocytes immunolabeled for {DAPI} and {GFAP}},
  howpublished = {Zenodo},
  year         = {2026},
  doi          = {10.5281/zenodo.19553134}
}
```

## Acknowledgements and license

SI-SimCLR, its analysis code and the dataset are by the lab (Messori et al., 2026). Its SimCLR base comes from SCAN (Van Gansbeke et al.). The architecture figure uses PlotNeuralNet styles (MIT). Licence: CC BY-NC 4.0 (`LICENSE`).
