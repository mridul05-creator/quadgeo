"""
Phase 2: Adaptive Quadtree Partitioning, Baselines, QuadGeo Hierarchical Decoding & Ablations
Project: QuadGeo — Entropy-Guided Spatial Quadtrees for Zero-Training Visual Geolocalization

Usage:
    # Run full experiment suite on cached embeddings from Phase 1:
    python phase2_quadtree_experiments.py --cache_dir /content/drive/MyDrive/quadgeo_cache --out_dir /content/drive/MyDrive/quadgeo_results

    # Run built-in synthetic smoke test:
    python phase2_quadtree_experiments.py --smoke_test
"""

import argparse
import math
from dataclasses import dataclass, field
from pathlib import Path
from typing import Dict, List, Optional, Tuple

import numpy as np
import pandas as pd
from sklearn.linear_model import LogisticRegression, Ridge
from sklearn.neighbors import NearestNeighbors


EARTH_RADIUS_KM = 6371.0088
THRESHOLDS_KM = [25, 200, 750, 2500]


# ---------------------------------------------------------------------------
# 1. Geographic & Spherical Geometry Utilities
# ---------------------------------------------------------------------------

def haversine_km(
    lat1: np.ndarray, lon1: np.ndarray, lat2: np.ndarray, lon2: np.ndarray
) -> np.ndarray:
    """Vectorized Haversine distance in kilometers."""
    lat1_r, lon1_r = np.radians(lat1), np.radians(lon1)
    lat2_r, lon2_r = np.radians(lat2), np.radians(lon2)
    dlat = lat2_r - lat1_r
    dlon = lon2_r - lon1_r
    a = np.sin(dlat / 2.0) ** 2 + np.cos(lat1_r) * np.cos(lat2_r) * np.sin(dlon / 2.0) ** 2
    return 2.0 * EARTH_RADIUS_KM * np.arcsin(np.clip(np.sqrt(a), 0.0, 1.0))


def latlon_to_xyz(lat: np.ndarray, lon: np.ndarray) -> np.ndarray:
    """Convert (lat, lon) in degrees to 3D unit-sphere vectors (N, 3)."""
    lat_r = np.radians(lat)
    lon_r = np.radians(lon)
    x = np.cos(lat_r) * np.cos(lon_r)
    y = np.cos(lat_r) * np.sin(lon_r)
    z = np.sin(lat_r)
    return np.stack([x, y, z], axis=-1)


def xyz_to_latlon(xyz: np.ndarray) -> Tuple[np.ndarray, np.ndarray]:
    """Project 3D vectors onto unit sphere and convert to (lat, lon) in degrees."""
    norms = np.linalg.norm(xyz, axis=-1, keepdims=True)
    unit = xyz / np.clip(norms, 1e-12, None)
    lat = np.degrees(np.arcsin(np.clip(unit[..., 2], -1.0, 1.0)))
    lon = np.degrees(np.arctan2(unit[..., 1], unit[..., 0]))
    return lat, lon


def spherical_centroid(
    lat: np.ndarray, lon: np.ndarray, weights: Optional[np.ndarray] = None
) -> Tuple[float, float]:
    """Compute weighted spherical centroid on Earth (avoids antimeridian wraparound bugs)."""
    xyz = latlon_to_xyz(lat, lon)
    if weights is None:
        mean_vec = xyz.mean(axis=0)
    else:
        w = np.asarray(weights, dtype=np.float64)
        w = w / np.clip(w.sum(), 1e-12, None)
        mean_vec = (xyz * w[:, None]).sum(axis=0)
    c_lat, c_lon = xyz_to_latlon(mean_vec[None, :])
    return float(c_lat[0]), float(c_lon[0])


def compute_metrics(
    true_lat: np.ndarray, true_lon: np.ndarray, pred_lat: np.ndarray, pred_lon: np.ndarray
) -> Dict[str, float]:
    """Standard visual geolocalization evaluation metrics."""
    dists = haversine_km(true_lat, true_lon, pred_lat, pred_lon)
    metrics = {
        "median_km": float(np.median(dists)),
        "mean_km": float(np.mean(dists)),
    }
    for thr in THRESHOLDS_KM:
        metrics[f"acc_{thr}km"] = float(np.mean(dists <= thr) * 100.0)
    return metrics


# ---------------------------------------------------------------------------
# 2. Adaptive Density-Balanced Quadtree (Core DSA Component)
# ---------------------------------------------------------------------------

@dataclass
class QuadNode:
    node_id: int
    depth: int
    lat_min: float
    lat_max: float
    lon_min: float
    lon_max: float
    count: int
    centroid_lat: float
    centroid_lon: float
    parent_id: Optional[int] = None
    children: List["QuadNode"] = field(default_factory=list)
    leaf_class_id: Optional[int] = None
    descendant_leaf_ids: List[int] = field(default_factory=list)

    @property
    def is_leaf(self) -> bool:
        return len(self.children) == 0


class AdaptiveQuadtree:
    """
    Density-balanced spatial Quadtree over (lat, lon) coordinates.
    Splits a cell into 4 quadrants iff count > max_leaf_capacity and depth < max_depth.
    Guarantees O(depth) spatial lookup and bounded sparse-cell starvation.
    """

    def __init__(self, max_leaf_capacity: int = 100, min_leaf_samples: int = 5, max_depth: int = 8):
        self.max_leaf_capacity = max_leaf_capacity
        self.min_leaf_samples = min_leaf_samples
        self.max_depth = max_depth
        self.root: Optional[QuadNode] = None
        self.nodes: Dict[int, QuadNode] = {}
        self.leaves: List[QuadNode] = []
        self._next_id = 0

    def _alloc_id(self) -> int:
        nid = self._next_id
        self._next_id += 1
        return nid

    def build(self, lats: np.ndarray, lons: np.ndarray) -> np.ndarray:
        """Build Quadtree from training coordinates and return leaf_class_id per point."""
        indices = np.arange(len(lats))
        self.root = self._build_recursive(
            indices, lats, lons, -90.0, 90.0, -180.0, 180.0, depth=0, parent_id=None
        )
        for cid, leaf in enumerate(self.leaves):
            leaf.leaf_class_id = cid
        self._populate_descendants(self.root)

        labels = np.empty(len(lats), dtype=np.int64)
        for i in range(len(lats)):
            labels[i] = self.query_leaf(lats[i], lons[i]).leaf_class_id
        return labels

    def _build_recursive(
        self,
        indices: np.ndarray,
        lats: np.ndarray,
        lons: np.ndarray,
        lat_min: float,
        lat_max: float,
        lon_min: float,
        lon_max: float,
        depth: int,
        parent_id: Optional[int],
    ) -> QuadNode:
        c_lat, c_lon = spherical_centroid(lats[indices], lons[indices])
        node = QuadNode(
            node_id=self._alloc_id(),
            depth=depth,
            lat_min=lat_min,
            lat_max=lat_max,
            lon_min=lon_min,
            lon_max=lon_max,
            count=len(indices),
            centroid_lat=c_lat,
            centroid_lon=c_lon,
            parent_id=parent_id,
        )
        self.nodes[node.node_id] = node

        can_split = (len(indices) > self.max_leaf_capacity) and (depth < self.max_depth)
        if can_split:
            lat_mid = 0.5 * (lat_min + lat_max)
            lon_mid = 0.5 * (lon_min + lon_max)
            sub_boxes = [
                (lat_min, lat_mid, lon_min, lon_mid),
                (lat_min, lat_mid, lon_mid, lon_max),
                (lat_mid, lat_max, lon_min, lon_mid),
                (lat_mid, lat_max, lon_mid, lon_max),
            ]
            sub_indices = []
            for la0, la1, lo0, lo1 in sub_boxes:
                mask = (
                    (lats[indices] >= la0)
                    & (lats[indices] <= la1 if la1 == lat_max else lats[indices] < la1)
                    & (lons[indices] >= lo0)
                    & (lons[indices] <= lo1 if lo1 == lon_max else lons[indices] < lo1)
                )
                pts = indices[mask]
                if len(pts) >= self.min_leaf_samples:
                    sub_indices.append((pts, la0, la1, lo0, lo1))

            if len(sub_indices) >= 2:
                for pts, la0, la1, lo0, lo1 in sub_indices:
                    child = self._build_recursive(
                        pts, lats, lons, la0, la1, lo0, lo1, depth + 1, node.node_id
                    )
                    node.children.append(child)
                return node

        self.leaves.append(node)
        return node

    def _populate_descendants(self, node: QuadNode) -> List[int]:
        if node.is_leaf:
            node.descendant_leaf_ids = [node.leaf_class_id]
            return node.descendant_leaf_ids
        desc: List[int] = []
        for ch in node.children:
            desc.extend(self._populate_descendants(ch))
        node.descendant_leaf_ids = desc
        return desc

    def query_leaf(self, lat: float, lon: float) -> QuadNode:
        """O(depth) lookup returning the leaf containing (or nearest to) (lat, lon)."""
        node = self.root
        while not node.is_leaf:
            matched = None
            for ch in node.children:
                if (ch.lat_min <= lat <= ch.lat_max) and (ch.lon_min <= lon <= ch.lon_max):
                    matched = ch
                    break
            if matched is None:
                dists = [
                    haversine_km(
                        np.array([lat]), np.array([lon]),
                        np.array([ch.centroid_lat]), np.array([ch.centroid_lon])
                    )[0]
                    for ch in node.children
                ]
                matched = node.children[int(np.argmin(dists))]
            node = matched
        return node

    def get_stats(self) -> Dict[str, float]:
        leaf_counts = np.array([lf.count for lf in self.leaves], dtype=np.float64)
        leaf_depths = np.array([lf.depth for lf in self.leaves], dtype=np.float64)
        return {
            "num_leaves": int(len(self.leaves)),
            "max_depth": int(leaf_depths.max()),
            "mean_depth": float(leaf_depths.mean()),
            "min_leaf_count": int(leaf_counts.min()),
            "median_leaf_count": float(np.median(leaf_counts)),
            "max_leaf_count": int(leaf_counts.max()),
            "leaf_count_cv": float(leaf_counts.std() / np.clip(leaf_counts.mean(), 1e-9, None)),
        }

    def hierarchical_subtree_decode(
        self,
        leaf_probs: np.ndarray,
        entropy_threshold: float = 0.85,
        min_depth: int = 3,
        local_refinement: bool = True,
    ) -> Tuple[np.ndarray, np.ndarray]:
        """
        QuadGeo Core Inference Algorithm (Hierarchical Subtree-Mass + Entropy-Gated Decoding):
        1. Aggregates leaf probabilities bottom-up: P(v|x) = sum_{u in leaves(v)} P(u|x).
           This prevents a dense region split across many leaves from losing to a lone outlier leaf.
        2. Traverses top-down from root by selecting the highest-mass child at each split.
        3. Once depth >= min_depth, checks normalized Shannon entropy H_norm(children | v, x).
           If H_norm >= entropy_threshold, halts descent to avoid overconfident fine-grained errors
           and outputs the probability-weighted centroid strictly within the winning local subtree
           (never averaging across continents).
        """
        n_samples = leaf_probs.shape[0]
        pred_lat = np.empty(n_samples, dtype=np.float64)
        pred_lon = np.empty(n_samples, dtype=np.float64)

        leaf_lats = np.array([lf.centroid_lat for lf in self.leaves], dtype=np.float64)
        leaf_lons = np.array([lf.centroid_lon for lf in self.leaves], dtype=np.float64)

        node_probs = {
            nid: leaf_probs[:, node.descendant_leaf_ids].sum(axis=1)
            for nid, node in self.nodes.items()
        }

        for i in range(n_samples):
            node = self.root
            while not node.is_leaf:
                child_probs = np.array([node_probs[ch.node_id][i] for ch in node.children], dtype=np.float64)
                total = child_probs.sum()
                if total <= 1e-12:
                    break
                cond = child_probs / total

                if node.depth >= min_depth and len(node.children) > 1:
                    ent = -np.sum(cond * np.log(np.clip(cond, 1e-12, 1.0))) / math.log(len(node.children))
                    if ent >= entropy_threshold:
                        break

                node = node.children[int(np.argmax(child_probs))]

            if local_refinement and not node.is_leaf:
                desc = node.descendant_leaf_ids
                w = leaf_probs[i, desc]
                if w.sum() > 1e-12:
                    pred_lat[i], pred_lon[i] = spherical_centroid(leaf_lats[desc], leaf_lons[desc], weights=w)
                else:
                    pred_lat[i], pred_lon[i] = node.centroid_lat, node.centroid_lon
            else:
                pred_lat[i], pred_lon[i] = node.centroid_lat, node.centroid_lon

        return pred_lat, pred_lon


# ---------------------------------------------------------------------------
# 3. Baselines: 3D-Sphere Regression & Fixed Uniform Grid
# ---------------------------------------------------------------------------

def run_sphere_regression(
    X_train: np.ndarray, lat_train: np.ndarray, lon_train: np.ndarray, X_test: np.ndarray
) -> Tuple[np.ndarray, np.ndarray]:
    y_xyz = latlon_to_xyz(lat_train, lon_train)
    reg = Ridge(alpha=10.0)
    reg.fit(X_train, y_xyz)
    pred_xyz = reg.predict(X_test)
    return xyz_to_latlon(pred_xyz)


def run_fixed_grid(
    X_train: np.ndarray,
    lat_train: np.ndarray,
    lon_train: np.ndarray,
    X_test: np.ndarray,
    target_cells: int,
    reg_C: float = 5.0,
    seed: int = 42,
) -> Tuple[np.ndarray, np.ndarray]:
    """Fixed uniform lat/lon grid with ~target_cells cells."""
    n_lat = max(2, int(round(math.sqrt(target_cells / 2.0))))
    n_lon = max(2, int(round(target_cells / n_lat)))

    lat_bins = np.linspace(-90.0, 90.0, n_lat + 1)
    lon_bins = np.linspace(-180.0, 180.0, n_lon + 1)

    li = np.clip(np.digitize(lat_train, lat_bins) - 1, 0, n_lat - 1)
    lo = np.clip(np.digitize(lon_train, lon_bins) - 1, 0, n_lon - 1)
    raw_cell = li * n_lon + lo

    unique_cells, counts = np.unique(raw_cell, return_counts=True)
    valid_cells = unique_cells[counts >= 2]
    cell_to_cid = {c: i for i, c in enumerate(valid_cells)}

    mask = np.isin(raw_cell, valid_cells)
    y_train = np.array([cell_to_cid[c] for c in raw_cell[mask]], dtype=np.int64)

    centroids_lat = np.empty(len(valid_cells), dtype=np.float64)
    centroids_lon = np.empty(len(valid_cells), dtype=np.float64)
    for c, cid in cell_to_cid.items():
        cm = raw_cell == c
        centroids_lat[cid], centroids_lon[cid] = spherical_centroid(lat_train[cm], lon_train[cm])

    clf = LogisticRegression(C=reg_C, max_iter=500, random_state=seed)
    clf.fit(X_train[mask], y_train)
    pred_cid = clf.predict(X_test)
    return centroids_lat[pred_cid], centroids_lon[pred_cid]


# ---------------------------------------------------------------------------
# 4. Experiment Runner & Ablation Suite
# ---------------------------------------------------------------------------

def compute_local_density_mask(
    lat_train: np.ndarray, lon_train: np.ndarray, lat_test: np.ndarray, lon_test: np.ndarray, k: int = 10
) -> Tuple[np.ndarray, np.ndarray]:
    """Classify test points into top-25% dense vs. bottom-25% sparse regions via k-NN distance."""
    train_rad = np.radians(np.stack([lat_train, lon_train], axis=-1))
    test_rad = np.radians(np.stack([lat_test, lon_test], axis=-1))
    nn = NearestNeighbors(n_neighbors=min(k, len(lat_train)), metric="haversine")
    nn.fit(train_rad)
    dists, _ = nn.kneighbors(test_rad)
    kth_dist_km = dists[:, -1] * EARTH_RADIUS_KM
    q25, q75 = np.percentile(kth_dist_km, [25, 75])
    return kth_dist_km <= q25, kth_dist_km >= q75


def evaluate_backbone(
    backbone_name: str,
    X: np.ndarray,
    df: pd.DataFrame,
    leaf_capacity: int = 100,
    entropy_threshold: float = 0.85,
    min_depth: int = 3,
    reg_C: float = 5.0,
    seed: int = 42,
) -> Tuple[List[Dict], List[Dict], AdaptiveQuadtree, LogisticRegression]:
    train_m = (df["split"] == "train").values
    test_m = (df["split"] == "test").values

    X_tr, X_te = X[train_m], X[test_m]
    lat_tr, lon_tr = df.loc[train_m, "lat"].values, df.loc[train_m, "lon"].values
    lat_te, lon_te = df.loc[test_m, "lat"].values, df.loc[test_m, "lon"].values

    qt = AdaptiveQuadtree(max_leaf_capacity=leaf_capacity, min_leaf_samples=5, max_depth=8)
    y_qt_tr = qt.build(lat_tr, lon_tr)
    stats = qt.get_stats()

    clf_qt = LogisticRegression(C=reg_C, max_iter=500, random_state=seed)
    clf_qt.fit(X_tr, y_qt_tr)
    leaf_probs_te = clf_qt.predict_proba(X_te)

    full_probs = np.zeros((len(X_te), len(qt.leaves)), dtype=np.float64)
    full_probs[:, clf_qt.classes_] = leaf_probs_te

    preds = {}
    preds["SphereRegression"] = run_sphere_regression(X_tr, lat_tr, lon_tr, X_te)
    preds["FixedGrid"] = run_fixed_grid(
        X_tr, lat_tr, lon_tr, X_te, target_cells=stats["num_leaves"], reg_C=reg_C, seed=seed
    )

    flat_idx = np.argmax(full_probs, axis=1)
    preds["FlatQuadtree"] = (
        np.array([qt.leaves[i].centroid_lat for i in flat_idx]),
        np.array([qt.leaves[i].centroid_lon for i in flat_idx]),
    )
    preds["QuadGeo_Ours"] = qt.hierarchical_subtree_decode(
        full_probs, entropy_threshold=entropy_threshold, min_depth=min_depth, local_refinement=True
    )

    dense_m, sparse_m = compute_local_density_mask(lat_tr, lon_tr, lat_te, lon_te)

    main_rows = []
    density_rows = []
    for method, (p_lat, p_lon) in preds.items():
        m_all = compute_metrics(lat_te, lon_te, p_lat, p_lon)
        main_rows.append({"backbone": backbone_name, "method": method, "num_leaves": stats["num_leaves"], **m_all})

        for regime, rmask in [("dense_top25", dense_m), ("sparse_bot25", sparse_m)]:
            m_reg = compute_metrics(lat_te[rmask], lon_te[rmask], p_lat[rmask], p_lon[rmask])
            density_rows.append({"backbone": backbone_name, "method": method, "regime": regime, **m_reg})

    return main_rows, density_rows, qt, clf_qt


def run_ablations(
    backbone_name: str, X: np.ndarray, df: pd.DataFrame, reg_C: float = 5.0, seed: int = 42
) -> List[Dict]:
    train_m = (df["split"] == "train").values
    val_m = (df["split"] == "val").values

    X_tr, X_val = X[train_m], X[val_m]
    lat_tr, lon_tr = df.loc[train_m, "lat"].values, df.loc[train_m, "lon"].values
    lat_val, lon_val = df.loc[val_m, "lat"].values, df.loc[val_m, "lon"].values

    rows = []
    for M in [25, 50, 100, 200]:
        qt = AdaptiveQuadtree(max_leaf_capacity=M, min_leaf_samples=5, max_depth=8)
        y_tr = qt.build(lat_tr, lon_tr)
        stats = qt.get_stats()

        clf = LogisticRegression(C=reg_C, max_iter=500, random_state=seed)
        clf.fit(X_tr, y_tr)
        full_probs = np.zeros((len(X_val), len(qt.leaves)), dtype=np.float64)
        full_probs[:, clf.classes_] = clf.predict_proba(X_val)

        for min_d in [2, 3, 4]:
            for tau in [0.6, 0.75, 0.85, 1.0]:
                p_lat, p_lon = qt.hierarchical_subtree_decode(
                    full_probs, entropy_threshold=tau, min_depth=min_d, local_refinement=True
                )
                m = compute_metrics(lat_val, lon_val, p_lat, p_lon)
                rows.append(
                    {
                        "backbone": backbone_name,
                        "leaf_capacity_M": M,
                        "num_leaves": stats["num_leaves"],
                        "max_depth": stats["max_depth"],
                        "beam_width_k": min_d,  # min_depth sweep (compatible with Phase 3 plot)
                        "entropy_tau": tau,
                        **m,
                    }
                )
    return rows


def run_smoke_test() -> None:
    rng = np.random.default_rng(42)
    n_clusters = 12
    centers_lat = rng.uniform(-45, 60, size=n_clusters)
    centers_lon = rng.uniform(-120, 140, size=n_clusters)
    cluster_sizes = [180, 160, 150, 120, 90, 80, 60, 50, 40, 30, 20, 20]
    cluster_protos = rng.normal(size=(n_clusters, 64))
    cluster_protos /= np.linalg.norm(cluster_protos, axis=1, keepdims=True)

    lats, lons, feats = [], [], []
    for c, sz in enumerate(cluster_sizes):
        lats.append(np.clip(centers_lat[c] + rng.normal(0, 3.0, size=sz), -89, 89))
        lons.append(np.clip(centers_lon[c] + rng.normal(0, 4.0, size=sz), -179, 179))
        f = cluster_protos[c] + rng.normal(0, 0.55, size=(sz, 64))
        f /= np.linalg.norm(f, axis=1, keepdims=True)
        feats.append(f)

    lat_all = np.concatenate(lats)
    lon_all = np.concatenate(lons)
    X_all = np.concatenate(feats, axis=0).astype(np.float32)

    perm = rng.permutation(len(lat_all))
    lat_all, lon_all, X_all = lat_all[perm], lon_all[perm], X_all[perm]
    splits = np.array(["train"] * 800 + ["val"] * 100 + ["test"] * 100)
    df = pd.DataFrame({"lat": lat_all, "lon": lon_all, "split": splits})

    main_rows, density_rows, qt, _ = evaluate_backbone("synthetic_cnn", X_all, df, leaf_capacity=50)
    abl_rows = run_ablations("synthetic_cnn", X_all, df)

    print("=== Smoke Test Passed ===")
    print("Quadtree stats:", qt.get_stats())
    print("\nMain Results:")
    print(pd.DataFrame(main_rows)[["method", "median_km", "acc_200km", "acc_750km", "acc_2500km"]].to_string(index=False))
    print(f"\nAblation rows generated: {len(abl_rows)} | Dense/Sparse rows: {len(density_rows)}")


def main() -> None:
    parser = argparse.ArgumentParser(description="Run QuadGeo experiments and ablations.")
    parser.add_argument("--cache_dir", type=str, default="./quadgeo_cache")
    parser.add_argument("--out_dir", type=str, default="./quadgeo_results")
    parser.add_argument("--backbones", nargs="+", default=["resnet50", "convnext_tiny", "efficientnet_b0", "clip_vit_b32"])
    parser.add_argument("--leaf_capacity", type=int, default=100)
    parser.add_argument("--entropy_threshold", type=float, default=0.85)
    parser.add_argument("--min_depth", type=int, default=3)
    parser.add_argument("--reg_C", type=float, default=5.0)
    parser.add_argument("--smoke_test", action="store_true")
    args = parser.parse_args()

    if args.smoke_test:
        run_smoke_test()
        return

    cache_dir = Path(args.cache_dir)
    out_dir = Path(args.out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)

    df = pd.read_csv(cache_dir / "metadata.csv")
    all_main, all_density, all_abl = [], [], []

    for b in args.backbones:
        emb_path = cache_dir / f"emb_{b}.npy"
        if not emb_path.exists():
            print(f"[Skip] Missing {emb_path}")
            continue
        print(f"\n[Running] Backbone: {b}")
        X = np.load(emb_path)
        m_rows, d_rows, qt, _ = evaluate_backbone(
            b, X, df,
            leaf_capacity=args.leaf_capacity,
            entropy_threshold=args.entropy_threshold,
            min_depth=args.min_depth,
            reg_C=args.reg_C,
        )
        all_main.extend(m_rows)
        all_density.extend(d_rows)
        print("  Quadtree stats:", qt.get_stats())

        if b in ("convnext_tiny", "clip_vit_b32"):
            print(f"  Running ablation sweep for {b}...")
            all_abl.extend(run_ablations(b, X, df, reg_C=args.reg_C))

    main_df = pd.DataFrame(all_main)
    density_df = pd.DataFrame(all_density)
    abl_df = pd.DataFrame(all_abl)

    main_df.to_csv(out_dir / "main_results.csv", index=False)
    density_df.to_csv(out_dir / "dense_vs_sparse.csv", index=False)
    abl_df.to_csv(out_dir / "ablations.csv", index=False)

    print("\n=== MAIN RESULTS SUMMARY ===")
    print(main_df.to_string(index=False))
    print(f"\n[Saved] Results written to {out_dir}")


if __name__ == "__main__":
    main()