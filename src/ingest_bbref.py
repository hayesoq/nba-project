import argparse
import pandas as pd
from pathlib import Path

def pick_tot_or_max_mp(df: pd.DataFrame) -> pd.DataFrame:
    """
    For each player, keep ONLY:
      - the row where Tm == 'TOT', if present
      - otherwise, the row with the highest MP (ignoring NaNs)
      - if MP is all NaN, just take the first row
    """
    def choose(grp):
        if "Tm" not in grp.columns:
            raise KeyError("Expected 'Tm' column in DataFrame")
        # 1) TOT preferred
        tot = grp[grp["Tm"] == "TOT"]
        if not tot.empty:
            return tot.iloc[[0]]
        # 2) highest MP, skipping NaNs
        mp_series = pd.to_numeric(grp["MP"], errors="coerce")
        if mp_series.notna().any():
            best_idx = mp_series.idxmax()
            return grp.loc[[best_idx]]
        # 3) fallback: first row
        return grp.iloc[[0]]

    return df.groupby("Player", group_keys=False).apply(choose).reset_index(drop=True)


def load_and_clean(path: Path, skip_header: bool = False) -> pd.DataFrame:
    """
    Read a CSV, optionally skipping the first row (group header),
    then normalize 'Team' → 'Tm' if needed.
    """
    header_row = 1 if skip_header else 0
    df = pd.read_csv(path, header=header_row)
    if "Team" in df.columns and "Tm" not in df.columns:
        df = df.rename(columns={"Team": "Tm"})
    return df


def main(raw_dir: str, out: str):
    raw = Path(raw_dir)

    # 1) per-100 Possessions (no skiprows)
    per100 = load_and_clean(raw / "per100.csv", skip_header=False)
    per100 = pick_tot_or_max_mp(per100)

    # 2) Advanced stats
    adv = load_and_clean(raw / "advanced.csv", skip_header=False)
    adv = pick_tot_or_max_mp(adv)

    # 3) Shooting (skip the BBRef group header)
    shoot = load_and_clean(raw / "shooting.csv", skip_header=True)
    shoot = pick_tot_or_max_mp(shoot)

    # 4) Merge on Player + Age
    df = (
        per100
        .merge(adv,   on=["Player","Age"], suffixes=("","_adv"))
        .merge(shoot, on=["Player","Age"], suffixes=("","_sh"))
    )

    # 5) Final filter: Centers with ≥1,000 minutes
    df = df[df["Pos"].str.contains("C", na=False) & (pd.to_numeric(df["MP"], errors="coerce") >= 1000)]

    # 6) Keep only meaningful columns for player archetypes
    desired = [
            "Player", "Age", "Tm", "G", "GS", "MP", "FG",
            "FGA", "FG%", "3P", "3PA", "3P%",
            "2P", "2PA", "2P%", "eFG%", "FT", "FTA", "FT%",
            "ORB", "DRB", "TRB", "AST", "STL", "BLK",
            "TOV", "PF", "PTS", "ORtg", "DRtg", "PER",
            "TS%", "3PAr", "FTr", "ORB%", "DRB%", "TRB%",
            "AST%", "STL%", "BLK%", "TOV%", "USG%", "Dist."
    ]

    cols = [c for c in desired if c in df.columns]
    df = df[cols]

    # 7) Write out
    out_path = Path(out)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    df.to_csv(out_path, index=False)
    print(f"Wrote {out_path} with {len(df)} centers.")


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--raw_dir", required=True, help="folder with per100.csv, advanced.csv, shooting.csv")
    ap.add_argument("--out",     required=True, help="where to write processed features CSV")
    args = ap.parse_args()
    main(args.raw_dir, args.out)

