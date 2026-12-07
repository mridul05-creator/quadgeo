"""
Phase 1: Stream Geo-Tagged Street View Subset & Cache Frozen Backbone Embeddings
Project: QuadGeo — Beyond Fixed Grids: Entropy-Guided Adaptive Quadtrees for Visual Geolocalization

Colab Quickstart:
    !pip install -q datasets timm open_clip_torch scikit-learn tqdm pandas pillow
    from google.colab import drive
    drive.mount('/content/drive')
    !python phase1_extract_embeddings.py --num_samples 10000 --out_dir /content/drive/MyDrive/quadgeo_cache
"""

import argparse
import os
from pathlib import Path
from typing import Dict, List, Tuple

import numpy as np
import pandas as pd
import torch
import torch.nn.functional as F
from PIL import Image
from sklearn.model_selection import train_test_split
from tqdm import tqdm


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Stream Street View dataset and extract frozen CNN + CLIP embeddings."
    )
    parser.add_argument(
        "--dataset",
        type=str,
        default="stochastic/random_streetview_images_pano_v0.0.2",
        help="Hugging Face dataset identifier.",
    )
    parser.add_argument(
        "--num_samples",
        type=int,
        default=10000,
        help="Number of valid geo-tagged images to collect.",
    )
    parser.add_argument(
        "--batch_size",
        type=int,
        default=64,
        help="Batch size for GPU feature extraction.",
    )
    parser.add_argument(
        "--seed",
        type=int,
        default=42,
        help="Random seed for reproducible train/val/test splits.",
    )
    parser.add_argument(
        "--out_dir",
        type=str,
        default="./quadgeo_cache",
        help="Output directory (point to Google Drive on Colab to avoid disconnects).",
    )
    parser.add_argument(
        "--backbones",
        nargs="+",
        default=["resnet50", "convnext_tiny", "efficientnet_b0", "clip_vit_b32"],
        help="Backbones to extract embeddings from.",
    )
    return parser.parse_args()


def load_backbone(name: str, device: torch.device):
    """Return (model, preprocess_fn, embed_dim) for a timm CNN or OpenCLIP ViT."""
    if name == "clip_vit_b32":
        import open_clip

        model, _, preprocess = open_clip.create_model_and_transforms(
            "ViT-B-32", pretrained="laion2b_s34b_b79k", device=device
        )
        model.eval()

        @torch.no_grad()
        def encode_fn(batch_tensor: torch.Tensor) -> torch.Tensor:
            feats = model.encode_image(batch_tensor.to(device))
            return F.normalize(feats.float(), dim=-1)

        return encode_fn, preprocess

    import timm
    from timm.data import resolve_model_data_config
    from timm.data.transforms_factory import create_transform

    model = timm.create_model(name, pretrained=True, num_classes=0).to(device)
    model.eval()
    data_cfg = resolve_model_data_config(model)
    preprocess = create_transform(**data_cfg, is_training=False)

    @torch.no_grad()
    def encode_fn(batch_tensor: torch.Tensor) -> torch.Tensor:
        feats = model(batch_tensor.to(device))
        return F.normalize(feats.float(), dim=-1)

    return encode_fn, preprocess


def assign_splits(df: pd.DataFrame, seed: int = 42) -> pd.DataFrame:
    """Create reproducible 80/10/10 train/val/test split, stratified by country where feasible."""
    counts = df["country"].value_counts()
    strat_labels = df["country"].where(df["country"].map(counts) >= 10, other="OTHER")

    idx = np.arange(len(df))
    train_idx, temp_idx = train_test_split(
        idx, test_size=0.20, random_state=seed, stratify=strat_labels
    )
    temp_strat = strat_labels.iloc[temp_idx]
    temp_counts = temp_strat.value_counts()
    temp_strat = temp_strat.where(temp_strat.map(temp_counts) >= 2, other="OTHER")

    val_idx, test_idx = train_test_split(
        temp_idx, test_size=0.50, random_state=seed, stratify=temp_strat
    )

    splits = np.full(len(df), "train", dtype=object)
    splits[val_idx] = "val"
    splits[test_idx] = "test"
    df = df.copy()
    df["split"] = splits
    return df


def extract_all(args: argparse.Namespace) -> None:
    from datasets import load_dataset

    out_dir = Path(args.out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print(f"[Phase 1] Device: {device} | Target samples: {args.num_samples}")

    # Load all requested backbones up front so we only stream the dataset ONCE.
    encoders: Dict[str, Tuple] = {}
    embedding_buffers: Dict[str, List[np.ndarray]] = {}
    for b in args.backbones:
        print(f"  Loading backbone: {b}")
        encoders[b] = load_backbone(b, device)
        embedding_buffers[b] = []

    ds = load_dataset(args.dataset, split="train", streaming=True)

    records = []
    batch_imgs: List[Image.Image] = []

    def flush_batch(imgs: List[Image.Image]) -> None:
        if not imgs:
            return
        for b, (encode_fn, preprocess) in encoders.items():
            tensors = torch.stack([preprocess(im) for im in imgs])
            feats = encode_fn(tensors).cpu().numpy().astype(np.float32)
            embedding_buffers[b].append(feats)

    pbar = tqdm(total=args.num_samples, desc="Streaming & Extracting")
    for row in ds:
        if len(records) >= args.num_samples:
            break
        try:
            lat = float(row.get("latitude", "nan"))
            lon = float(row.get("longitude", "nan"))
            if not (-90.0 <= lat <= 90.0 and -180.0 <= lon <= 180.0):
                continue
            if abs(lat) < 1e-6 and abs(lon) < 1e-6:
                continue
            img = row["image"]
            if not isinstance(img, Image.Image):
                continue
            img = img.convert("RGB")
            country = str(row.get("country_iso_alpha2", "UNK") or "UNK")
        except Exception:
            continue

        records.append(
            {
                "idx": len(records),
                "lat": lat,
                "lon": lon,
                "country": country,
            }
        )
        batch_imgs.append(img)
        pbar.update(1)

        if len(batch_imgs) >= args.batch_size:
            flush_batch(batch_imgs)
            batch_imgs.clear()

    flush_batch(batch_imgs)
    pbar.close()

    if len(records) == 0:
        raise RuntimeError("No valid geo-tagged images were extracted.")

    df = pd.DataFrame(records)
    df = assign_splits(df, seed=args.seed)
    meta_path = out_dir / "metadata.csv"
    df.to_csv(meta_path, index=False)
    print(f"[Saved] {meta_path} ({len(df)} rows across {df['country'].nunique()} countries)")

    for b, chunks in embedding_buffers.items():
        mat = np.concatenate(chunks, axis=0)
        assert mat.shape[0] == len(df), f"Row mismatch for {b}: {mat.shape[0]} vs {len(df)}"
        emb_path = out_dir / f"emb_{b}.npy"
        np.save(emb_path, mat)
        print(f"[Saved] {emb_path} | shape={mat.shape} | dtype={mat.dtype}")

    print("[Phase 1 Complete] All embeddings cached. Ready for Phase 2 experiments.")


if __name__ == "__main__":
    extract_all(parse_args())