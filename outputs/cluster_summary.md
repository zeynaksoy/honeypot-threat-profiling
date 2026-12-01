# Honeypot Threat Actor Profiling Summary

- **Total log events processed:** 2789
- **Unique threat actors (`src_ip`):** 66
- **PCA 2D explained variance:** PC1 = 58.78%, PC2 = 14.38% (total = 73.15%)

## K-Means Elbow & Silhouette Evaluation

Selected optimal cluster count: **`k = 5`**

| k | Inertia (WCSS) | Silhouette Score |
|---:|---:|---:|
| 2 | 461.8491 | 0.5683 |
| 3 | 319.2772 | 0.5368 |
| 4 | 208.4885 | 0.6347 |
| 5 **(selected)** | 128.5297 | 0.6597 |
| 6 | 100.4313 | 0.6588 |
| 7 | 78.4148 | 0.6596 |
| 8 | 67.0192 | 0.5463 |
| 9 | 51.5292 | 0.5808 |
| 10 | 43.5961 | 0.5591 |

## DBSCAN Density Clustering

- **eps:** `0.774`
- **min_samples:** `4`
- **Clusters discovered (excluding noise):** `7`
- **Noise / Outlier actors (`-1`):** `8`
- **Silhouette score (non-noise points):** `0.7831`

## K-Means Threat Actor Cluster Profiles

| Cluster | Profile | Actors | Share (%) | Avg Logins | Avg Cmds | Avg Downloads | Avg Duration (s) | Sample IPs |
|---:|---|---:|---:|---:|---:|---:|---:|---|
| 0 | Malware / Botnet Dropper | 16 | 24.24% | 5.12 | 18.12 | 6.31 | 43.30 | `172.16.99.252, 198.51.100.30, 198.51.100.31` |
| 1 | Interactive / Persistence Attacker | 13 | 19.70% | 2.69 | 23.46 | 0.31 | 216.14 | `103.27.14.251, 203.0.113.50, 203.0.113.51` |
| 2 | Brute-Force Credential Bot | 20 | 30.30% | 54.05 | 0.00 | 0.00 | 7.71 | `185.220.101.10, 185.220.101.11, 185.220.101.12` |
| 3 | Automated Reconnaissance | 16 | 24.24% | 3.06 | 17.56 | 0.00 | 20.50 | `45.155.205.20, 45.155.205.21, 45.155.205.22` |
| 4 | Malware / Botnet Dropper (2) | 1 | 1.52% | 40.00 | 24.00 | 5.00 | 600.00 | `91.240.118.250` |
