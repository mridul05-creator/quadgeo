"""
Phase 3: Generate Publication-Grade 300-DPI Figures (PDF + PNG) for Overleaf
Project: QuadGeo — Entropy-Guided Spatial Quadtrees for Zero-Training Visual Geolocalization

Usage on Colab (after Phase 2 finishes):
    !python phase3_generate_figures.py \
        --cache_dir /content/drive/MyDrive/quadgeo_cache \
        --results_dir /content/drive/MyDrive/quadgeo_results \
        --fig_dir /content/drive/MyDrive/quadgeo_figures

Smoke test (synthetic data):
    !python phase3_generate_figures.py --smoke_test
"""

import argparse
import math
from pathlib import Path

import matplotlib.pyplot as plt
import matplotlib.patches as patches
import numpy as np
import pandas as pd


# Clean NeurIPS / ICML publication styling
plt.rcParams.update({
    "font.family": "DejaVu Sans",
    "font.size": 10,
    "axes.titlesize": 11,
    "axes.titleweight": "bold",
    "axes.labelsize": 10,
    "xtick.labelsize": 9,
    "ytick.labelsize": 9,
    "legend.fontsize": 8.5,
    "axes.spines.top": False,
    "axes.spines.right": False,
    "figure.dpi": 300,
    "savefig.dpi": 300,
    "savefig.bbox": "tight",
})

METHOD_ORDER = ["SphereRegression", "FixedGrid", "FlatQuadtree", "QuadGeo_Ours"]
METHOD_LABELS = {
    "SphereRegression": "3D Regression",
    "FixedGrid": "Fixed Grid",
    "FlatQuadtree": "Flat Quadtree",
    "QuadGeo_Ours": "QuadGeo (Ours)",
}
METHOD_COLORS = {
    "SphereRegression": "#8C96A5",
    "FixedGrid": "#D97757",
    "FlatQuadtree": "#5B8FB9",
    "QuadGeo_Ours": "#1B4965",
}
BACKBONE_LABELS = {
    "resnet50": "ResNet-50",
    "convnext_tiny": "ConvNeXt-Tiny",
    "efficientnet_b0": "EfficientNet-B0",
    "clip_vit_b32": "CLIP ViT-B/32",
}


def save_fig(fig: plt.Figure, out_dir: Path, stem: str) -> None:
    fig.savefig(out_dir / f"{stem}.png", dpi=300, bbox_inches="tight")
    fig.savefig(out_dir / f"{stem}.pdf", bbox_inches="tight")
    plt.close(fig)
    print(f"[Saved] {out_dir / (stem + '.png')} & .pdf")


def build_simple_quadtree_boxes(lats, lons, max_cap=100, min_pts=5, max_depth=8):
    """Lightweight box builder for Figure 1 visualization (mirrors Phase 2 splits)."""
    boxes = []

    def rec(idx, la0, la1, lo0, lo1, depth):
        if len(idx) > max_cap and depth < max_depth:
            la_m = 0.5 * (la0 + la1)
            lo_m = 0.5 * (lo0 + lo1)
            subs = [
                (la0, la_m, lo0, lo_m),
                (la0, la_m, lo_m, lo1),
                (la_m, la1, lo0, lo_m),
                (la_m, la1, lo_m, lo1),
            ]
            valid = []
            for a0, a1, o0, o1 in subs:
                m = (
                    (lats[idx] >= a0)
                    & (lats[idx] <= a1 if a1 == la1 else lats[idx] < a1)
                    & (lons[idx] >= o0)
                    & (lons[idx] <= o1 if o1 == lo1 else lons[idx] < o1)
                )
                sub_i = idx[m]
                if len(sub_i) >= min_pts:
                    valid.append((sub_i, a0, a1, o0, o1))
            if len(valid) >= 2:
                for sub_i, a0, a1, o0, o1 in valid:
                    rec(sub_i, a0, a1, o0, o1, depth + 1)
                return
        boxes.append((la0, la1, lo0, lo1, depth, len(idx)))

    rec(np.arange(len(lats)), -90.0, 90.0, -180.0, 180.0, 0)
    return boxes


def plot_fig1_partition(meta_df: pd.DataFrame, out_dir: Path, max_cap: int = 100) -> None:
    train_df = meta_df[meta_df["split"] == "train"]
    lats = train_df["lat"].values
    lons = train_df["lon"].values

    boxes = build_simple_quadtree_boxes(lats, lons, max_cap=max_cap)
    n_leaves = len(boxes)
    n_lat = max(2, int(round(math.sqrt(n_leaves / 2.0))))
    n_lon = max(2, int(round(n_leaves / n_lat)))

    fig, axes = plt.subplots(1, 2, figsize=(11.5, 4.2), sharex=True, sharey=True)

    # Panel A: Fixed Uniform Grid
    ax = axes[0]
    ax.scatter(lons, lats, s=2.5, alpha=0.35, color="#D97757", edgecolors="none", rasterized=True)
    for y in np.linspace(-90, 90, n_lat + 1):
        ax.axhline(y, color="#333333", lw=0.6, alpha=0.55)
    for x in np.linspace(-180, 180, n_lon + 1):
        ax.axvline(x, color="#333333", lw=0.6, alpha=0.55)
    ax.set_title(f"(a) Fixed Uniform Grid ({n_lat}×{n_lon} = {n_lat*n_lon} cells)")
    ax.set_xlabel("Longitude (°)")
    ax.set_ylabel("Latitude (°)")
    ax.set_xlim(-180, 180)
    ax.set_ylim(-65, 80)

    # Panel B: Adaptive Density-Balanced Quadtree
    ax = axes[1]
    ax.scatter(lons, lats, s=2.5, alpha=0.35, color="#1B4965", edgecolors="none", rasterized=True)
    for la0, la1, lo0, lo1, depth, cnt in boxes:
        rect = patches.Rectangle(
            (lo0, la0), lo1 - lo0, la1 - la0,
            linewidth=0.75, edgecolor="#0B2545", facecolor="none", alpha=0.75
        )
        ax.add_patch(rect)
    ax.set_title(f"(b) QuadGeo Adaptive Quadtree ({n_leaves} balanced leaves, M={max_cap})")
    ax.set_xlabel("Longitude (°)")
    ax.set_xlim(-180, 180)
    ax.set_ylim(-65, 80)

    fig.tight_layout()
    save_fig(fig, out_dir, "fig1_quadtree_partition")


def plot_fig2_main_comparison(main_df: pd.DataFrame, out_dir: Path) -> None:
    backbones = list(dict.fromkeys(main_df["backbone"].tolist()))
    x = np.arange(len(backbones))
    width = 0.19

    fig, axes = plt.subplots(1, 2, figsize=(11.5, 4.3))

    for ax, col, ylabel, title in [
        (axes[0], "median_km", "Median Haversine Error (km) ↓", "(a) Median Localization Error (Lower is Better)"),
        (axes[1], "acc_750km", "Accuracy within 750 km (%) ↑", "(b) Country-Scale Accuracy @ 750 km (Higher is Better)"),
    ]:
        for idx, m in enumerate(METHOD_ORDER):
            sub = main_df[main_df["method"] == m].set_index("backbone")
            vals = [sub.loc[b, col] if b in sub.index else np.nan for b in backbones]
            offset = (idx - 1.5) * width
            bars = ax.bar(
                x + offset, vals, width=width,
                label=METHOD_LABELS[m], color=METHOD_COLORS[m], edgecolor="white", linewidth=0.5
            )
            if m == "QuadGeo_Ours":
                for bar, v in zip(bars, vals):
                    if np.isfinite(v):
                        lbl = f"{v:.0f}" if col == "median_km" else f"{v:.1f}"
                        ax.text(
                            bar.get_x() + bar.get_width() / 2.0, bar.get_height() * 1.015,
                            lbl, ha="center", va="bottom", fontsize=7.5, fontweight="bold", color="#1B4965"
                        )
        ax.set_xticks(x)
        ax.set_xticklabels([BACKBONE_LABELS.get(b, b) for b in backbones])
        ax.set_ylabel(ylabel)
        ax.set_title(title)
        ax.grid(axis="y", linestyle="--", alpha=0.35)

    handles, labels = axes[0].get_legend_handles_labels()
    fig.legend(handles, labels, loc="upper center", ncol=4, frameon=False, bbox_to_anchor=(0.5, 1.05))
    fig.tight_layout()
    save_fig(fig, out_dir, "fig2_main_comparison")


def plot_fig3_dense_vs_sparse(density_df: pd.DataFrame, out_dir: Path) -> None:
    preferred = [b for b in ["convnext_tiny", "clip_vit_b32"] if b in density_df["backbone"].values]
    if not preferred:
        preferred = list(dict.fromkeys(density_df["backbone"].tolist()))[:2]

    fig, axes = plt.subplots(1, len(preferred), figsize=(5.6 * len(preferred), 4.2), squeeze=False)
    regimes = ["dense_top25", "sparse_bot25"]
    regime_labels = ["Dense Regions\n(Top 25% Support)", "Sparse Regions\n(Bottom 25% Support)"]
    x = np.arange(len(regimes))
    width = 0.19

    for col_idx, b in enumerate(preferred):
        ax = axes[0, col_idx]
        sub_b = density_df[density_df["backbone"] == b]
        for m_idx, m in enumerate(METHOD_ORDER):
            sub_m = sub_b[sub_b["method"] == m].set_index("regime")
            vals = [sub_m.loc[r, "median_km"] if r in sub_m.index else np.nan for r in regimes]
            offset = (m_idx - 1.5) * width
            ax.bar(
                x + offset, vals, width=width,
                label=METHOD_LABELS[m], color=METHOD_COLORS[m], edgecolor="white", linewidth=0.5
            )
        ax.set_xticks(x)
        ax.set_xticklabels(regime_labels)
        ax.set_ylabel("Median Error (km) ↓")
        ax.set_title(f"{BACKBONE_LABELS.get(b, b)}: Dense vs. Sparse Regions")
        ax.grid(axis="y", linestyle="--", alpha=0.35)

    handles, labels = axes[0, 0].get_legend_handles_labels()
    fig.legend(handles, labels, loc="upper center", ncol=4, frameon=False, bbox_to_anchor=(0.5, 1.06))
    fig.tight_layout()
    save_fig(fig, out_dir, "fig3_dense_vs_sparse")


def plot_fig4_ablations(abl_df: pd.DataFrame, out_dir: Path) -> None:
    # Pick primary backbone for clean ablation presentation (prefer clip_vit_b32, else first available)
    b = "clip_vit_b32" if "clip_vit_b32" in abl_df["backbone"].values else abl_df["backbone"].iloc[0]
    sub = abl_df[abl_df["backbone"] == b]

    fig, axes = plt.subplots(1, 2, figsize=(11.2, 4.1))

    # Left: Leaf Capacity M vs Median Error (at k=3, best/default tau=0.8)
    ax = axes[0]
    sub_m = sub[(sub["beam_width_k"] == 3) & (np.isclose(sub["entropy_tau"], 0.8))].sort_values("leaf_capacity_M")
    if sub_m.empty:
        sub_m = sub.groupby("leaf_capacity_M", as_index=False)["median_km"].min().sort_values("leaf_capacity_M")
    ax.plot(sub_m["leaf_capacity_M"], sub_m["median_km"], marker="o", lw=2.2, color="#1B4965")
    for _, row in sub_m.iterrows():
        n_l = f"\n({int(row['num_leaves'])} leaves)" if "num_leaves" in row else ""
        ax.annotate(
            f"{row['median_km']:.0f} km{n_l}",
            (row["leaf_capacity_M"], row["median_km"]),
            textcoords="offset points", xytext=(0, 8), ha="center", fontsize=8
        )
    ax.set_xlabel("Max Leaf Capacity M")
    ax.set_ylabel("Validation Median Error (km) ↓")
    ax.set_title(f"(a) Leaf Capacity M Sweep ({BACKBONE_LABELS.get(b, b)})")
    ax.grid(True, linestyle="--", alpha=0.35)

    # Right: Entropy Threshold tau across Beam Widths k (at M=100 or median M)
    ax = axes[1]
    target_M = 100 if 100 in sub["leaf_capacity_M"].values else sorted(sub["leaf_capacity_M"].unique())[len(sub["leaf_capacity_M"].unique()) // 2]
    sub_t = sub[sub["leaf_capacity_M"] == target_M]
    palette = {1: "#D97757", 3: "#1B4965", 5: "#5B8FB9"}
    for k in sorted(sub_t["beam_width_k"].unique()):
        sk = sub_t[sub_t["beam_width_k"] == k].sort_values("entropy_tau")
        ax.plot(
            sk["entropy_tau"], sk["median_km"],
            marker="s", lw=2.0, label=f"Beam k={k}", color=palette.get(k, "#333333")
        )
    ax.set_xlabel(r"Entropy Abstention Threshold $\tau$")
    ax.set_ylabel("Validation Median Error (km) ↓")
    ax.set_title(f"(b) Entropy Threshold & Beam Width (M={target_M})")
    ax.legend(frameon=False)
    ax.grid(True, linestyle="--", alpha=0.35)

    fig.tight_layout()
    save_fig(fig, out_dir, "fig4_ablations")


def run_smoke_test(out_dir: Path) -> None:
    rng = np.random.default_rng(42)
    meta = pd.DataFrame({
        "lat": rng.uniform(-45, 65, 1000),
        "lon": rng.uniform(-130, 145, 1000),
        "split": ["train"] * 800 + ["val"] * 100 + ["test"] * 100,
    })
    main_rows = []
    for b, base in [("resnet50", 1400), ("convnext_tiny", 1150), ("efficientnet_b0", 1500), ("clip_vit_b32", 620)]:
        for m, mult, acc in [("SphereRegression", 1.25, 34), ("FixedGrid", 1.15, 41), ("FlatQuadtree", 1.08, 45), ("QuadGeo_Ours", 0.92, 52)]:
            main_rows.append({"backbone": b, "method": m, "median_km": base * mult, "acc_750km": acc + (15 if b == "clip_vit_b32" else 0)})
    dens_rows = []
    for b, base in [("convnext_tiny", 1000), ("clip_vit_b32", 550)]:
        for reg, rmult in [("dense_top25", 0.6), ("sparse_bot25", 1.6)]:
            for m, mult in [("SphereRegression", 1.25), ("FixedGrid", 1.22), ("FlatQuadtree", 1.08), ("QuadGeo_Ours", 0.88)]:
                dens_rows.append({"backbone": b, "method": m, "regime": reg, "median_km": base * rmult * mult})
    abl_rows = []
    for M, nl in [(25, 140), (50, 72), (100, 38), (200, 19)]:
        for k in [1, 3, 5]:
            for tau in [0.4, 0.6, 0.8, 1.0]:
                abl_rows.append({
                    "backbone": "clip_vit_b32", "leaf_capacity_M": M, "num_leaves": nl,
                    "beam_width_k": k, "entropy_tau": tau,
                    "median_km": 580 + abs(M - 100) * 0.4 + abs(tau - 0.75) * 90 + (15 if k == 1 else 0),
                })

    out_dir.mkdir(parents=True, exist_ok=True)
    plot_fig1_partition(meta, out_dir, max_cap=50)
    plot_fig2_main_comparison(pd.DataFrame(main_rows), out_dir)
    plot_fig3_dense_vs_sparse(pd.DataFrame(dens_rows), out_dir)
    plot_fig4_ablations(pd.DataFrame(abl_rows), out_dir)
    print("=== Phase 3 Smoke Test Passed ===")


def main() -> None:
    parser = argparse.ArgumentParser(description="Generate QuadGeo publication figures.")
    parser.add_argument("--cache_dir", type=str, default="./quadgeo_cache")
    parser.add_argument("--results_dir", type=str, default="./quadgeo_results")
    parser.add_argument("--fig_dir", type=str, default="./quadgeo_figures")
    parser.add_argument("--max_cap", type=int, default=100)
    parser.add_argument("--smoke_test", action="store_true")
    args = parser.parse_args()

    out_dir = Path(args.fig_dir)
    if args.smoke_test:
        run_smoke_test(out_dir)
        return

    out_dir.mkdir(parents=True, exist_ok=True)
    meta_df = pd.read_csv(Path(args.cache_dir) / "metadata.csv")
    main_df = pd.read_csv(Path(args.results_dir) / "main_results.csv")
    density_df = pd.read_csv(Path(args.results_dir) / "dense_vs_sparse.csv")
    abl_df = pd.read_csv(Path(args.results_dir) / "ablations.csv")

    plot_fig1_partition(meta_df, out_dir, max_cap=args.max_cap)
    plot_fig2_main_comparison(main_df, out_dir)
    plot_fig3_dense_vs_sparse(density_df, out_dir)
    plot_fig4_ablations(abl_df, out_dir)
    print(f"[Phase 3 Complete] All 4 figures saved to {out_dir}")


if __name__ == "__main__":
    main()