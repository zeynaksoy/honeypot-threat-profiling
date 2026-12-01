"""K-Means (Elbow + Silhouette) and DBSCAN clustering for threat actor profiling."""

from __future__ import annotations

from typing import Sequence

import numpy as np
import pandas as pd
from sklearn.cluster import DBSCAN, KMeans
from sklearn.metrics import silhouette_score
from sklearn.neighbors import NearestNeighbors


def evaluate_kmeans(
    X_scaled: np.ndarray,
    k_min: int = 2,
    k_max: int = 10,
    random_state: int = 42,
) -> tuple[pd.DataFrame, KMeans, np.ndarray, int]:
    """Run K-Means across a range of k values and select optimal k via Silhouette score."""
    n_samples = X_scaled.shape[0]
    if n_samples < 3:
        raise ValueError("At least 3 actors are required for K-Means Elbow/Silhouette evaluation")

    upper_k = min(k_max, n_samples - 1)
    lower_k = min(k_min, upper_k)

    records: list[dict[str, float | int]] = []
    models: dict[int, tuple[KMeans, np.ndarray]] = {}

    for k in range(lower_k, upper_k + 1):
        model = KMeans(n_clusters=k, random_state=random_state, n_init="auto")
        labels = model.fit_predict(X_scaled)
        sil = float(silhouette_score(X_scaled, labels)) if len(set(labels)) > 1 else -1.0
        records.append(
            {
                "k": k,
                "inertia": round(float(model.inertia_), 4),
                "silhouette_score": round(sil, 4),
            }
        )
        models[k] = (model, labels)

    eval_df = pd.DataFrame(records)
    best_row = eval_df.loc[eval_df["silhouette_score"].idxmax()]
    best_k = int(best_row["k"])
    best_model, best_labels = models[best_k]
    return eval_df, best_model, best_labels, best_k


def fit_dbscan(
    X_scaled: np.ndarray,
    eps: float | None = None,
    min_samples: int = 4,
) -> tuple[np.ndarray, dict[str, float | int | None]]:
    """Fit DBSCAN, automatically tuning eps via k-distance quantiles when eps is omitted."""
    n_samples = X_scaled.shape[0]
    eff_min_samples = min(min_samples, max(2, n_samples - 1))

    if eps is not None:
        labels = DBSCAN(eps=eps, min_samples=eff_min_samples).fit_predict(X_scaled)
        return labels, _dbscan_stats(X_scaled, labels, eps, eff_min_samples)

    nn = NearestNeighbors(n_neighbors=eff_min_samples).fit(X_scaled)
    distances, _ = nn.kneighbors(X_scaled)
    k_dists = np.sort(distances[:, -1])
    positive_dists = k_dists[k_dists > 0]
    if len(positive_dists) == 0:
        positive_dists = np.array([0.5, 1.0, 1.5, 2.0])

    candidates = np.unique(
        np.round(
            np.concatenate(
                [
                    np.quantile(positive_dists, np.linspace(0.35, 0.95, 13)),
                    np.linspace(max(0.5, float(positive_dists.min())), float(positive_dists.max()) * 1.1, 10),
                ]
            ),
            3,
        )
    )

    best_score = -2.0
    best_labels: np.ndarray | None = None
    best_eps = float(np.median(positive_dists))

    for cand_eps in candidates:
        if cand_eps <= 0:
            continue
        labels = DBSCAN(eps=float(cand_eps), min_samples=eff_min_samples).fit_predict(X_scaled)
        stats = _dbscan_stats(X_scaled, labels, float(cand_eps), eff_min_samples)
        n_clusters = int(stats["n_clusters"])
        noise_ratio = float(stats["n_noise"]) / n_samples
        sil = stats["silhouette_non_noise"]

        if n_clusters >= 2 and noise_ratio <= 0.45 and sil is not None:
            # Favor strong separation with controlled noise fraction
            objective = float(sil) - 0.35 * noise_ratio
            if objective > best_score:
                best_score = objective
                best_labels = labels
                best_eps = float(cand_eps)

    if best_labels is None:
        best_labels = DBSCAN(eps=best_eps, min_samples=eff_min_samples).fit_predict(X_scaled)

    return best_labels, _dbscan_stats(X_scaled, best_labels, best_eps, eff_min_samples)


def _dbscan_stats(
    X_scaled: np.ndarray,
    labels: np.ndarray,
    eps: float,
    min_samples: int,
) -> dict[str, float | int | None]:
    unique_clusters = [c for c in set(labels) if c != -1]
    n_noise = int((labels == -1).sum())
    sil_non_noise: float | None = None

    non_noise_mask = labels != -1
    if len(unique_clusters) >= 2 and int(non_noise_mask.sum()) > len(unique_clusters):
        sil_non_noise = round(float(silhouette_score(X_scaled[non_noise_mask], labels[non_noise_mask])), 4)

    return {
        "eps": round(float(eps), 4),
        "min_samples": int(min_samples),
        "n_clusters": len(unique_clusters),
        "n_noise": n_noise,
        "silhouette_non_noise": sil_non_noise,
    }


def label_threat_profiles(
    df_clustered: pd.DataFrame,
    cluster_col: str = "kmeans_cluster",
) -> dict[int, str]:
    """Assign descriptive threat actor profile names to each cluster based on centroid stats."""
    means = df_clustered.groupby(cluster_col).mean(numeric_only=True)
    assigned: dict[int, str] = {}
    used_names: dict[str, int] = {}

    for cid, row in means.iterrows():
        if row.get("download_count", 0.0) >= 1.0 or row.get("malware_cmd_ratio", 0.0) >= 0.35:
            base_name = "Malware / Botnet Dropper"
        elif row.get("persistence_cmd_ratio", 0.0) >= 0.35 or row.get("avg_session_duration", 0.0) >= 90.0:
            base_name = "Interactive / Persistence Attacker"
        elif row.get("failed_logins", 0.0) >= 5.0 and row.get("command_count", 0.0) <= 1.0:
            base_name = "Brute-Force Credential Bot"
        elif row.get("recon_cmd_ratio", 0.0) >= 0.40 or row.get("command_count", 0.0) >= 2.0:
            base_name = "Automated Reconnaissance"
        else:
            base_name = "Opportunistic / Low-Activity Probe"

        count = used_names.get(base_name, 0) + 1
        used_names[base_name] = count
        assigned[int(cid)] = base_name if count == 1 else f"{base_name} ({count})"

    return assigned


def build_cluster_summary(
    df: pd.DataFrame,
    feature_cols: Sequence[str],
    cluster_col: str = "kmeans_cluster",
    profile_col: str = "kmeans_profile",
) -> pd.DataFrame:
    """Aggregate actor counts, feature means, and sample IPs for each cluster."""
    total_actors = max(1, len(df))
    rows: list[dict[str, object]] = []

    for cid, group in df.groupby(cluster_col, sort=True):
        entry: dict[str, object] = {
            "cluster_id": int(cid),
            "profile_name": str(group[profile_col].iloc[0]) if profile_col in group.columns else f"Cluster {cid}",
            "actor_count": int(len(group)),
            "actor_pct": round(100.0 * len(group) / total_actors, 2),
            "sample_ips": ", ".join(group["src_ip"].head(3).tolist()),
        }
        for col in feature_cols:
            entry[f"mean_{col}"] = round(float(group[col].mean()), 3)
        rows.append(entry)

    return pd.DataFrame(rows)
