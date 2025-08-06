
# NBA Centers Archetypes (2024–25) — k-means MVP

**Goal:** Cluster NBA centers into data-driven archetypes using Basketball-Reference season data (regular season, ≥ 1,000 minutes).  
**Stack:** Python, pandas, scikit-learn, Streamlit.

## Quick start
```bash
python -m venv .venv && source .venv/bin/activate
pip install -r requirements.txt
make features
make cluster
make app
```

## Data schema
Export from Basketball-Reference for 2024–25:
- per100.csv: Player, Pos, Age, Tm, G, MP, PTS, AST, TOV, STL, BLK, PF
- advanced.csv: Player, Pos, Age, Tm, G, MP, USG%, AST%, TOV%, TS%, eFG%, ORB%, DRB%, DBPM
- shooting.csv: Player, Pos, Age, Tm, G, MP, 3PAr, FTr, At Rim %, Mid-Range %, Corner3 %

## Features & clustering
Winsorize 1–99%, z-score, k-means K=3..9, choose K by silhouette & stability (ARI).  
Outputs in data/processed/ and models/.

See src/ scripts and app/ streamlit_app.py.
