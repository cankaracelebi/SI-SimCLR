# Evaluating and Extending SI-SimCLR for ALS Astrocyte Microscopy

EPFL CS-433 Machine Learning, Project 2 (ML4Science), with the Department for BioMedical Research (DBMR), University of Bern.
Ziyad Staehelin, Can Karaçelebi, Victor Loshkarev.

This is a fork of the lab's [SI-SimCLR repository](https://github.com/AI-for-RNA-Biology/SI-SimCLR) ([preprint](https://doi.org/10.64898/2026.05.30.728966)). SI-SimCLR learns embeddings of iPSC-derived astrocyte images, with spatially adjacent crops as positive pairs, and builds a morphological atlas of cell substates. Our code in `ml-project/`:

1. selects the temperature and the number of substates without labels (RankMe, graph modularity);
2. evaluates on held-out wells, cell lines, patients and batches;
3. tests new backbones (ConvNeXt-Pico, ViT-S/8), ImageNet initialization and plate/donor-aware pairing;
4. rebuilds the atlas in every batch and tests whether the E1 atlas transfers.

![pipeline](docs/pipeline.png)

## Layout

```
ml-project/training/    SI-SimCLR training (backbones, pairing variants, seeds) and temperature sweeps
ml-project/analysis/    metrics from embeddings, written to results/
ml-project/figures/     report figures from results/
ml-project/notebooks/   per-batch atlas replication and exploration
SI-SimCLR/, utils/      the lab's trainer and helpers (unchanged)
data/, embeddings/, results/   inputs and outputs (not versioned)
```

## Setup

```bash
conda create -n si-simclr python=3.11 && conda activate si-simclr
pip install -r ml-project/requirements.txt
cp configs/env_template.yml configs/env.yml   # set image_root_dir: data/processed_crops/images
```

`bash download_data.sh` downloads the dataset from [Zenodo](https://doi.org/10.5281/zenodo.19553134) into `data/` (crops in `data/processed_crops/images/`, annotations in `data/annotations_processed_crops.csv`). Baseline embeddings from the lab go into `embeddings/` under the names in `configs/embeddings_registry.yml`. A CUDA GPU is preferred for training (it also runs on CPU, but slowly). The evaluation and atlas scripts run on CPU.

**Pretrained models.** Our encoders (ResNet-18, ConvNeXt-Pico, ViT-S/8 and the four ConvNeXt-Pico pairing variants, seed 42) and their embeddings are in the [release](https://github.com/cankaracelebi/SI-SimCLR/releases/latest). The release notes show how to load them.

## Reproducing the results

**Training.** ConvNeXt-Pico, seeds 42–44:

```bash
python ml-project/training/train_si_simclr.py --exp-name convnext_pico_tau0p1_s43 \
  --backbone convnext_pico --small-stem --img-size 112 --batch-size 128 --epochs 200 \
  --lr 1e-3 --warmup-epochs 15 --temperature 0.1 --seed 43 \
  --gpu-cache --channels-last --compile default --amp-dtype bf16
```

Pairing variants add `--negatives same_plate`, `--nnclr cross_plate|cross_donor --nnclr-weight 0.5 --nnclr-warmup 20`, or `--pairing same_well` (all in `training/run_pairing_queue.sh`); ViT-S/8 is in `training/run_queue.sh`. The 5-seed ResNet-18 runs (from scratch vs. ImageNet initialization) were trained on EPFL's Kuma cluster.

**Temperature selection.** `training/run_tau_sweep.sh` and `run_convnext_tau_sweep.sh` train the sweeps; `analysis/select_tau_rankme.py` scores them with RankMe.

**Benchmark (Tables II and IV).** All rows come from one script:

```bash
python ml-project/analysis/eval_pairing_variants.py --out-dir results/<dir> --models "NAME=SOURCE" ...
```

`SOURCE` is a file in `embeddings/` or a key of `configs/embeddings_registry.yml`; without `--models` it evaluates ConvNeXt-Pico, its pairing variants and ViT-S/8. Set `OMP_NUM_THREADS=1` for identical UMAP scores.

**Atlas.** `analysis/run_atlas.py` (E1 clustering methods), `notebooks/replication_ot.ipynb` (per-batch atlases, OT graphs), then `analysis/analyze_3_3_ot.py`, `run_advanced_ot_3_3.py`, `test_3_3_generalization.py` and `eval_pairing_atlas.py`.

**Figures.**

| Report item | Script (`ml-project/`) |
|---|---|
| Fig. 1 (pipeline) | `figures/plot_pipeline_main.py` |
| RankMe, splits, well ARI vs AUC, batch transfer, clustering, atlas transfer | `figures/make_report_figures.py` |
| Detailed pipeline | `figures/make_pipeline_figure.py` |
| Encoder architectures | `figures/arch3d/fig_arch3d.tex` |
| Clustering methods, UMAP scale, eigenspectra | `figures/regenerate_figures.py --only atlas` |
| E1 atlases of the four clustering methods | `figures/plot_atlas_methods.py` |
| Well ARI per batch, E4 plate shift, fixed vs tuned UMAP | `figures/make_case_plots.py` |
| Patient pairs, TIC across donors | `analysis/run_patient_disjoint_cv.py` |
| Per-batch atlases, enrichment, montage, FGW couplings | `figures/replot_3_3_tic.py` |
| OT transition graphs | `figures/plot_wide_ot_graphs.py` |
| OT node roles, condition flows, cosine OT graphs, OT methods | `figures/plot_ot_appendix.py` |
| UMAP-scale clustering, ConvNeXt clustering and eigenspectra | `figures/plot_clustering_appendix.py` |
| Table VII (atlas per batch, transfer) | `notebooks/replication_ot.ipynb`, `analysis/test_3_3_generalization.py` |
| Table VI (atlas across pairing variants) | `analysis/eval_pairing_atlas.py` |

## Credits

SI-SimCLR, its analysis code and the dataset are by the lab (Messori et al., 2026); its SimCLR base comes from SCAN (Van Gansbeke et al.). Licence: CC BY-NC 4.0 (`LICENSE`). The architecture figure uses PlotNeuralNet styles (MIT).
