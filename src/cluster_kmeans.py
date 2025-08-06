import argparse
import pandas as pd
import numpy as np
from pathlib import Path
from sklearn.preprocessing import StandardScaler
from sklearn.cluster import KMeans
from sklearn.decomposition import PCA
from sklearn.metrics import silhouette_score

def main(features_path: str, out_dir: str, plots_dir: str):
    # Load the processed features
    df = pd.read_csv(features_path)

    # Select only numeric columns, drop non-feature columns
    feats = (
        df
        .select_dtypes(include=["number"])
        .drop(columns=["Age","G","GS","MP"], errors="ignore")
    )

    # Impute missing values with medians
    feats = feats.fillna(feats.median())

    # Winsorize outliers (1st/99th percentiles)
    lower = feats.quantile(0.01)
    upper = feats.quantile(0.99)
    Xw = feats.clip(lower=lower, upper=upper, axis=1)

    # Standardize
    scaler = StandardScaler()
    Xs = scaler.fit_transform(Xw)

    # Compute silhouette for K=3..9
    metrics = []
    for k in range(3, 10):
        km = KMeans(n_clusters=k, random_state=42, n_init="auto").fit(Xs)
        sil = silhouette_score(Xs, km.labels_)
        metrics.append({"K": k, "silhouette": sil})

    # Save metrics
    Path(plots_dir).mkdir(parents=True, exist_ok=True)
    metrics_df = pd.DataFrame(metrics).sort_values("K")
    metrics_df.to_csv(Path(plots_dir) / "metrics_k.csv", index=False)

    # Pick best K among K >= 5 by silhouette
    candidates = [entry for entry in metrics if entry["K"] >= 5]
    if not candidates:
        raise ValueError("No silhouette metrics for K >= 5")
    best_entry = max(candidates, key=lambda x: x["silhouette"])
    best_k = best_entry["K"]
    print(f"Selecting K={best_k} with silhouette={best_entry['silhouette']:.3f} among K>=5")

    # Refit k-means with chosen K
    km = KMeans(n_clusters=best_k, random_state=42, n_init="auto").fit(Xs)

    # Write cluster assignments
    df_out = df[["Player","Tm","MP"]].copy()
    df_out["cluster"] = km.labels_
    df_out.to_csv(Path(plots_dir) / "cluster_assignments.csv", index=False)

    # Compute and save 2D PCA for visualization
    pca = PCA(n_components=2, random_state=42).fit(Xs)
    pc = pca.transform(Xs)
    pca_df = df_out.copy()
    pca_df["pc1"], pca_df["pc2"] = pc[:,0], pc[:,1]
    pca_df.to_csv(Path(plots_dir) / "pca_2d.csv", index=False)

    print(f"Outputs written to {plots_dir}")

if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--features", required=True, help="path to features CSV")
    parser.add_argument("--out_dir", required=True, help="unused, for compatibility")
    parser.add_argument("--plots", required=True, help="output directory for CSVs")
    args = parser.parse_args()
    main(args.features, args.out_dir, args.plots)

