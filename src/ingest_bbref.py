
import argparse, pandas as pd
from pathlib import Path

def main(raw_dir, out):
    per100 = pd.read_csv(Path(raw_dir)/'per100.csv')
    adv    = pd.read_csv(Path(raw_dir)/'advanced.csv')
    shoot  = pd.read_csv(Path(raw_dir)/'shooting.csv')
    df = per100.merge(adv, on=['Player','Age']).merge(shoot, on=['Player','Age'])
    df = df[df['Pos'].str.contains('C', na=False) & (df['MP']>=1000)]
    Path(out).parent.mkdir(parents=True, exist_ok=True)
    df.to_csv(out, index=False)

if __name__=='__main__':
    ap=argparse.ArgumentParser()
    ap.add_argument('--raw_dir', required=True)
    ap.add_argument('--out', required=True)
    args=ap.parse_args()
    main(args.raw_dir, args.out)
