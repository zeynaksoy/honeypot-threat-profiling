"""Main CLI pipeline for Cowrie honeypot threat actor profiling."""

from __future__ import annotations

import argparse
import sys
from pathlib import Path

import numpy as np

if __package__ in (None, ""):
    sys.path.insert(0, str(Path(__file__).resolve().parent))
    from clustering import build_cluster_summary, evaluate_kmeans, fit_dbscan, label_threat_profiles
    from features import FEATURE_COLUMNS, extract_actor_features, load_cowrie_events, scale_features
    from visualization import compute_2d_embeddings, plot_2d_clusters, plot_kmeans_evaluation
else:
    from .clustering import build_cluster_summary, evaluate_kmeans, fit_dbscan, label_threat_profiles
    from .features import FEATURE_COLUMNS, extract_actor_features, load_cowrie_events, scale_features
    from .visualization import compute_2d_embeddings, plot_2d_clusters, plot_kmeans_evaluation

PROJECT_ROOT = Path(__file__).resolve().parent.parent


def _write_markdown_report(
    out_path: Path,
    n_events: int,
    n_actors: int,
    eval_df,
    best_k: int,
    dbscan_stats: dict,
    summary_df,
    pca_var,
) -> None:
    """Write a human-readable Markdown summary of clustering metrics and actor profiles."""
    lines = [
        "# Honeypot Threat Actor Profiling Summary",
        "",
        f"- **Total log events processed:** {n_events}",
        f"- **Unique threat actors (`src_ip`):** {n_actors}",
        f"- **PCA 2D explained variance:** PC1 = {pca_var[0] * 100:.2f}%, PC2 = {pca_var[1] * 100:.2f}% "
        f"(total = {(pca_var[0] + pca_var[1]) * 100:.2f}%)",
        "",
        "## K-Means Elbow & Silhouette Evaluation",
        "",
        f"Selected optimal cluster count: **`k = {best_k}`**",
        "",
        "| k | Inertia (WCSS) | Silhouette Score |",
        "|---:|---:|---:|",
    ]
    for _, row in eval_df.iterrows():
        marker = " **(selected)**" if int(row["k"]) == best_k else ""
        lines.append(f"| {int(row['k'])}{marker} | {row['inertia']:.4f} | {row['silhouette_score']:.4f} |")

    lines.extend(
        [
            "",
            "## DBSCAN Density Clustering",
            "",
            f"- **eps:** `{dbscan_stats['eps']}`",
            f"- **min_samples:** `{dbscan_stats['min_samples']}`",
            f"- **Clusters discovered (excluding noise):** `{dbscan_stats['n_clusters']}`",
            f"- **Noise / Outlier actors (`-1`):** `{dbscan_stats['n_noise']}`",
            f"- **Silhouette score (non-noise points):** `{dbscan_stats['silhouette_non_noise']}`",
            "",
            "## K-Means Threat Actor Cluster Profiles",
            "",
            "| Cluster | Profile | Actors | Share (%) | Avg Logins | Avg Cmds | Avg Downloads | Avg Duration (s) | Sample IPs |",
            "|---:|---|---:|---:|---:|---:|---:|---:|---|",
        ]
    )

    for _, row in summary_df.iterrows():
        lines.append(
            f"| {int(row['cluster_id'])} | {row['profile_name']} | {int(row['actor_count'])} | "
            f"{row['actor_pct']:.2f}% | {row['mean_login_attempts']:.2f} | {row['mean_command_count']:.2f} | "
            f"{row['mean_download_count']:.2f} | {row['mean_avg_session_duration']:.2f} | `{row['sample_ips']}` |"
        )

    out_path.write_text("\n".join(lines) + "\n", encoding="utf-8")


def run_pipeline(
    input_path: Path,
    processed_dir: Path,
    outputs_dir: Path,
    k_min: int = 2,
    k_max: int = 10,
    eps: float | None = None,
    min_samples: int = 4,
) -> dict[str, object]:
    """Execute feature extraction, K-Means, DBSCAN, PCA/t-SNE, and artifact export."""
    processed_dir.mkdir(parents=True, exist_ok=True)
    outputs_dir.mkdir(parents=True, exist_ok=True)

    events = load_cowrie_events(input_path)
    features_df = extract_actor_features(events)
    features_df.to_csv(processed_dir / "actor_features.csv", index=False)

    X_scaled, _ = scale_features(features_df, FEATURE_COLUMNS)

    eval_df, _, kmeans_labels, best_k = evaluate_kmeans(X_scaled, k_min=k_min, k_max=k_max)
    eval_df.to_csv(outputs_dir / "kmeans_evaluation.csv", index=False)
    plot_kmeans_evaluation(eval_df, best_k, outputs_dir / "kmeans_elbow_silhouette.png")

    dbscan_labels, dbscan_stats = fit_dbscan(X_scaled, eps=eps, min_samples=min_samples)

    pca_coords, pca_var, tsne_coords = compute_2d_embeddings(X_scaled)

    profiled_df = features_df.copy()
    profiled_df["kmeans_cluster"] = kmeans_labels
    profile_map = label_threat_profiles(profiled_df, cluster_col="kmeans_cluster")
    profiled_df["kmeans_profile"] = profiled_df["kmeans_cluster"].map(profile_map)
    profiled_df["dbscan_cluster"] = dbscan_labels
    profiled_df["pca_1"] = np.round(pca_coords[:, 0], 4)
    profiled_df["pca_2"] = np.round(pca_coords[:, 1], 4)
    profiled_df["tsne_1"] = np.round(tsne_coords[:, 0], 4)
    profiled_df["tsne_2"] = np.round(tsne_coords[:, 1], 4)
    profiled_df.to_csv(outputs_dir / "actor_profiles.csv", index=False)

    summary_df = build_cluster_summary(profiled_df, FEATURE_COLUMNS)
    summary_df.to_csv(outputs_dir / "cluster_summary.csv", index=False)

    plot_2d_clusters(
        pca_coords,
        kmeans_labels,
        dbscan_labels,
        profile_map,
        axis_labels=(f"PC1 ({pca_var[0] * 100:.1f}% var)", f"PC2 ({pca_var[1] * 100:.1f}% var)"),
        title_prefix="2D PCA Projection",
        out_path=outputs_dir / "pca_clusters.png",
    )
    plot_2d_clusters(
        tsne_coords,
        kmeans_labels,
        dbscan_labels,
        profile_map,
        axis_labels=("t-SNE 1", "t-SNE 2"),
        title_prefix="2D t-SNE Projection",
        out_path=outputs_dir / "tsne_clusters.png",
    )

    _write_markdown_report(
        outputs_dir / "cluster_summary.md",
        n_events=len(events),
        n_actors=len(profiled_df),
        eval_df=eval_df,
        best_k=best_k,
        dbscan_stats=dbscan_stats,
        summary_df=summary_df,
        pca_var=pca_var,
    )

    return {
        "n_events": len(events),
        "n_actors": len(profiled_df),
        "best_k": best_k,
        "dbscan_stats": dbscan_stats,
        "summary_df": summary_df,
    }


def parse_args(argv: list[str] | None = None) -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Profile Cowrie honeypot threat actors.")
    parser.add_argument(
        "--input",
        type=Path,
        default=PROJECT_ROOT / "data" / "cowrie_sample.json",
        help="Path to Cowrie JSON/JSONL log file.",
    )
    parser.add_argument(
        "--processed-dir",
        type=Path,
        default=PROJECT_ROOT / "data" / "processed",
        help="Directory for extracted feature CSV.",
    )
    parser.add_argument(
        "--outputs-dir",
        type=Path,
        default=PROJECT_ROOT / "outputs",
        help="Directory for plots and cluster summary files.",
    )
    parser.add_argument("--k-min", type=int, default=2, help="Minimum k for K-Means evaluation.")
    parser.add_argument("--k-max", type=int, default=10, help="Maximum k for K-Means evaluation.")
    parser.add_argument("--eps", type=float, default=None, help="Optional explicit DBSCAN eps.")
    parser.add_argument("--min-samples", type=int, default=4, help="DBSCAN min_samples parameter.")
    return parser.parse_args(argv)


def main(argv: list[str] | None = None) -> int:
    args = parse_args(argv)
    result = run_pipeline(
        input_path=args.input,
        processed_dir=args.processed_dir,
        outputs_dir=args.outputs_dir,
        k_min=args.k_min,
        k_max=args.k_max,
        eps=args.eps,
        min_samples=args.min_samples,
    )
    print(
        f"Processed {result['n_events']} events across {result['n_actors']} actors | "
        f"K-Means best k={result['best_k']} | "
        f"DBSCAN clusters={result['dbscan_stats']['n_clusters']} "
        f"(noise={result['dbscan_stats']['n_noise']}, eps={result['dbscan_stats']['eps']})"
    )
    print(f"Outputs written to: {args.outputs_dir}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
