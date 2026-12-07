# QuadGeo: Entropy-Guided Spatial Quadtrees for Zero-Training Visual Geolocalization

Code and reproducible experiment pipeline for our **Fall 2026 International Machine Learning Olympiad (IMLO)** submission.

> **Tagline:** *Density-balanced quadtrees that know when to stop zooming in—fixing probability fragmentation in visual geolocalization without fine-tuning.*

## Overview

**QuadGeo** combines a density-balanced adaptive spatial Quadtree ($O(\log N)$ lookup depth) with bottom-up subtree probability aggregation and entropy-guided top-down decoding over frozen vision representations (`ResNet-50`, `ConvNeXt-Tiny`, `EfficientNet-B0`, and `CLIP ViT-B/32`).

### Headline Results (10,000 Street View Images, 56 Countries, $L=176$ Leaves)

| Backbone | Method | Median km ↓ | @25 km ↑ | @200 km ↑ | @750 km ↑ | @2,500 km ↑ |
| :--- | :--- | ---: | ---: | ---: | ---: | ---: |
| **ResNet-50** | FixedGrid | 1,278.6 | 1.0% | 9.0% | 34.2% | 63.6% |
| **ResNet-50** | **QuadGeo (Ours)** | **1,220.5** | 3.3% | 12.3% | **38.0%** | **63.9%** |
| **ConvNeXt-Tiny** | FixedGrid | 1,064.8 | 0.6% | 10.2% | 38.7% | 69.0% |
| **ConvNeXt-Tiny** | **QuadGeo (Ours)** | **900.1** | 4.1% | 18.6% | **45.0%** | **69.7%** |
| **EfficientNet-B0** | FixedGrid | 1,200.3 | 0.9% | 9.0% | 35.8% | 64.5% |
| **EfficientNet-B0** | **QuadGeo (Ours)** | **1,138.2** | 3.5% | 14.2% | **39.7%** | **65.6%** |
| **CLIP ViT-B/32** | FixedGrid | 785.3 | 1.1% | 12.4% | 48.8% | 76.4% |
| **CLIP ViT-B/32** | FlatQuadtree | **548.9** | **6.5%** | **31.3%** | 56.0% | 73.2% |
| **CLIP ViT-B/32** | **QuadGeo (Ours)** | 616.6 | 5.3% | 26.4% | **56.4%** | **76.9%** |

*(With validation-tuned leaf capacity $M=200$, $L=106$ leaves, $d_{\min}=3$, $\tau=0.75$, CLIP ViT-B/32 reaches **573.6 km** median error and **59.0%** accuracy at 750 km.)*

## Repository Structure

```text
.
├── phase1_extract_embeddings.py    # Streams 10k Street View images & caches frozen backbone embeddings
├── phase2_quadtree_experiments.py  # Adaptive Quadtree, 4 baselines, QuadGeo decoding & ablations
├── phase3_generate_figures.py      # Generates 4 publication-grade 300-DPI figures (PDF & PNG)
├── quadgeo_imlo2026.tex            # Full LaTeX paper source
└── results/                        # Exported CSV tables (main_results, dense_vs_sparse, ablations)
```

## Quickstart (Reproduce All Results)

```bash
pip install datasets timm open_clip_torch scikit-learn tqdm pandas pillow matplotlib

# 1. Stream 10k geo-tagged images & cache frozen embeddings (~20 min on T4 GPU)
python phase1_extract_embeddings.py --num_samples 10000 --out_dir ./quadgeo_cache

# 2. Run all 4 backbones x 4 methods + dense/sparse breakdown + ablations (~4 min)
python phase2_quadtree_experiments.py --cache_dir ./quadgeo_cache --out_dir ./results

# 3. Generate all 4 publication figures (300-DPI PDF & PNG)
python phase3_generate_figures.py --cache_dir ./quadgeo_cache --results_dir ./results --fig_dir ./figures
```

## Dataset Attribution
Street-level imagery and GPS coordinates are streamed from [`stochastic/random_streetview_images_pano_v0.0.2`](https://huggingface.co/datasets/stochastic/random_streetview_images_pano_v0.0.2) on Hugging Face.
