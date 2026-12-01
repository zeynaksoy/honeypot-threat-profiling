"""2D PCA/t-SNE projection and cluster visualization utilities."""

from __future__ import annotations

from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from sklearn.decomposition import PCA
from sklearn.manifold import TSNE


def compute_2d_embeddings(
    X_scaled: np.ndarray,
    random_state: int = 42,
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Compute 2D PCA and 2D t-SNE embeddings on standardized features."""
    n_samples = X_scaled.shape[0]
    pca = PCA(n_components=2, random_state=random_state)
    pca_coords = pca.fit_transform(X_scaled)

    perplexity = min(20, max(2, (n_samples - 1) // 3))
    if perplexity >= n_samples:
        perplexity = max(1, n_samples - 1)
    tsne = TSNE(
        n_components=2,
        perplexity=perplexity,
        init="pca" if n_samples >= 4 else "random",
        learning_rate="auto",
        random_state=random_state,
    )
    tsne_coords = tsne.fit_transform(X_scaled)
    return pca_coords, pca.explained_variance_ratio_, tsne_coords


def plot_kmeans_evaluation(eval_df: pd.DataFrame, best_k: int, out_path: Path | str) -> None:
    """Save side-by-side Elbow (Inertia) and Silhouette score plots."""
    fig, axes = plt.subplots(1, 2, figsize=(12, 4.8), dpi=150)

    axes[0].plot(eval_df["k"], eval_df["inertia"], marker="o", linewidth=2, color="#1f77b4")
    axes[0].axvline(best_k, color="#d62728", linestyle="--", alpha=0.8, label=f"Selected k={best_k}")
    axes[0].set_title("K-Means Elbow Analysis (Inertia)")
    axes[0].set_xlabel("Number of Clusters (k)")
    axes[0].set_ylabel("Inertia (WCSS)")
    axes[0].grid(True, linestyle=":", alpha=0.6)
    axes[0].legend()

    axes[1].plot(eval_df["k"], eval_df["silhouette_score"], marker="s", linewidth=2, color="#2ca02c")
    axes[1].axvline(best_k, color="#d62728", linestyle="--", alpha=0.8, label=f"Best k={best_k}")
    axes[1].set_title("K-Means Silhouette Analysis")
    axes[1].set_xlabel("Number of Clusters (k)")
    axes[1].set_ylabel("Silhouette Score")
    axes[1].grid(True, linestyle=":", alpha=0.6)
    axes[1].legend()

    fig.tight_layout()
    fig.savefig(out_path, bbox_inches="tight")
    plt.close(fig)


def plot_2d_clusters(
    coords: np.ndarray,
    kmeans_labels: np.ndarray,
    dbscan_labels: np.ndarray,
    profile_map: dict[int, str],
    axis_labels: tuple[str, str],
    title_prefix: str,
    out_path: Path | str,
) -> None:
    """Plot K-Means and DBSCAN cluster assignments side-by-side in 2D space."""
    fig, axes = plt.subplots(1, 2, figsize=(14, 5.8), dpi=150)
    cmap = plt.get_cmap("tab10")

    # Left: K-Means
    for idx, cid in enumerate(sorted(set(kmeans_labels))):
        mask = kmeans_labels == cid
        label = f"C{cid}: {profile_map.get(int(cid), f'Cluster {cid}')} (n={int(mask.sum())})"
        axes[0].scatter(
            coords[mask, 0],
            coords[mask, 1],
            s=65,
            alpha=0.85,
            color=cmap(idx % 10),
            edgecolors="black",
            linewidths=0.4,
            label=label,
        )
    axes[0].set_title(f"{title_prefix} — K-Means Profiles")
    axes[0].set_xlabel(axis_labels[0])
    axes[0].set_ylabel(axis_labels[1])
    axes[0].grid(True, linestyle=":", alpha=0.5)
    axes[0].legend(fontsize=8, loc="best", frameon=True)

    # Right: DBSCAN (explicitly distinguish -1 noise/outliers)
    dbscan_unique = sorted(set(dbscan_labels))
    color_idx = 0
    for cid in dbscan_unique:
        mask = dbscan_labels == cid
        if cid == -1:
            axes[1].scatter(
                coords[mask, 0],
                coords[mask, 1],
                s=80,
                marker="X",
                color="#d62728",
                edgecolors="black",
                linewidths=0.5,
                label=f"Noise / Outlier (n={int(mask.sum())})",
            )
        else:
            axes[1].scatter(
                coords[mask, 0],
                coords[mask, 1],
                s=65,
                alpha=0.85,
                color=cmap(color_idx % 10),
                edgecolors="black",
                linewidths=0.4,
                label=f"Cluster {cid} (n={int(mask.sum())})",
            )
            color_idx += 1

    axes[1].set_title(f"{title_prefix} — DBSCAN Density Clusters")
    axes[1].set_xlabel(axis_labels[0])
    axes[1].set_ylabel(axis_labels[1])
    axes[1].grid(True, linestyle=":", alpha=0.5)
    axes[1].legend(fontsize=8, loc="best", frameon=True)

    fig.tight_layout()
    fig.savefig(out_path, bbox_inches="tight")
    plt.close(fig)
