
import argparse, pandas as pd
from pathlib import Path
from sklearn.preprocessing import StandardScaler
from sklearn.cluster import KMeans
from sklearn.decomposition import PCA
from sklearn.metrics import silhouette_score

def main(features, out_dir, plots):
    df = pd.read_csv(features)
    feats = df.select_dtypes(include=['float','int']).drop(columns=['Age','G','MP'], errors='ignore')
    X = (feats.clip(feats.quantile(0.01), feats.quantile(0.99), axis=1) - feats.mean())/feats.std(ddof=0)
    metrics = []
    for k in range(3,10):
        km=KMeans(n_clusters=k, random_state=42, n_init='auto').fit(X)
        metrics.append({'K': k, 'silhouette': silhouette_score(X,km.labels_)})
    pd.DataFrame(metrics).to_csv(Path(plots)/'metrics_k.csv', index=False)
    best_k = max(metrics, key=lambda r: r['silhouette'])['K']
    km = KMeans(n_clusters=best_k, random_state=42, n_init='auto').fit(X)
    df_out=df[['Player','Pos','Tm','MP']].copy()
    df_out['cluster']=km.labels_
    df_out.to_csv(Path(plots)/'cluster_assignments.csv', index=False)
    pca=PCA(n_components=2, random_state=42).fit(X)
    pc=pca.transform(X)
    pca_df=df_out.copy(); pca_df['pc1'], pca_df['pc2']=pc[:,0],pc[:,1]
    pca_df.to_csv(Path(plots)/'pca_2d.csv', index=False)

if __name__=='__main__':
    ap=argparse.ArgumentParser()
    ap.add_argument('--features', required=True)
    ap.add_argument('--out_dir', required=True)
    ap.add_argument('--plots', required=True)
    args=ap.parse_args()
    main(args.features, args.out_dir, args.plots)
