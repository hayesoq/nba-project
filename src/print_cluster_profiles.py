# src/print_cluster_profiles.py
import pandas as pd

# 1) Load processed features and assignments
feat   = pd.read_csv("data/processed/centers_2024_25_features.csv")
assign = pd.read_csv("data/processed/cluster_assignments.csv")

# 2) Merge on Player to get cluster labels alongside features
df = feat.merge(assign[["Player","cluster"]], on="Player")

# 3) Identify feature columns (drop non-numeric and label cols)
drop_cols = {"Player","Pos","Age","Tm","G","MP","cluster"}
feats = [c for c in df.columns if c not in drop_cols]

# 4) Coerce to numeric & impute any NaNs with the median
X = df[feats].apply(pd.to_numeric, errors="coerce")
X = X.fillna(X.median())

# 5) Z-score (standardize) each column
Xz = (X - X.mean()) / X.std(ddof=0)
Xz["cluster"] = df["cluster"]

# 6) Compute median z-scores per cluster
profiles = Xz.groupby("cluster").median()

# 7) Print top-3 drivers for each cluster
for cluster, row in profiles.iterrows():
    top3 = row.abs().sort_values(ascending=False).head(3).index.tolist()
    descriptors = []
    for feat_name in top3:
        val = row[feat_name]
        sign = "+" if val > 0 else "–"
        descriptors.append(f"{sign}{feat_name} ({val:.2f})")
    print(f"Cluster {cluster}: " + ", ".join(descriptors))

