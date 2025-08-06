import streamlit as st
import pandas as pd
import plotly.express as px

# Single-column, centered layout
st.set_page_config(page_title="NBA Centers Archetypes — MVP", layout="centered")

# Cluster lookup tables
default_label = lambda k: f"Cluster {k}"
CLUSTER_NAMES = {
    0: "Efficient Interior Finisher",
    1: "Inefficient Role Player",
    2: "High-Volume Scorer",
    3: "Stretch 5",
    4: "Back-to-the-Basket Post",
    5: "Energy Board-Grabber",
    6: "Defensive Rebounder",
}
CLUSTER_DESCR = {
    0: ["+2P%","+eFG%","+FG%"],
    1: ["–eFG%","–TS%","–PER"],
    2: ["+PTS","+USG%","+FGA"],
    3: ["+3PAr","–TRB","+Dist."],
    4: ["–3P%","–FT%","–Dist."],
    5: ["+ORB","+ORB%","+PF"],
    6: ["+DRB","+2P","+DRB%"],
}

st.title("NBA Centers Archetypes — MVP")

# Load processed data
try:
    df_pca    = pd.read_csv("data/processed/pca_2d.csv")
    df_feat   = pd.read_csv("data/processed/centers_2024_25_features.csv")
    df_assign = pd.read_csv("data/processed/cluster_assignments.csv")
except FileNotFoundError:
    st.warning("Run make features && make cluster first.")
    st.stop()

# Merge for display and add human-readable names
df = df_pca.merge(df_assign, on=["Player","Tm","MP","cluster"], how="left")
df["cluster_name"] = df["cluster"].map(CLUSTER_NAMES)

# Cluster selection
selected = st.selectbox(
    "Choose archetype:",
    sorted(df["cluster"].unique()),
    format_func=lambda k: CLUSTER_NAMES.get(k, default_label(k))
)

# Display name and drivers
st.subheader(CLUSTER_NAMES[selected])
st.markdown("**Drivers:** " + ", ".join(CLUSTER_DESCR[selected]))

# 1) List all players sorted by minutes
st.subheader("Players in this Archetype (by Minutes)")
players = (
    df[df["cluster"] == selected]
    .sort_values("MP", ascending=False)[["Player","Tm","MP"]]
    .assign(MP=lambda d: d['MP'].astype(int))
)
st.dataframe(players, use_container_width=True)

# 2) PCA scatter (strictly square, legend below)
st.subheader("PCA Projection Colored by Archetype")
fig = px.scatter(
    df, x="pc1", y="pc2",
    color="cluster_name",
    hover_data=["Player","Tm","MP"],
)
fig.update_layout(
    width=800,
    height=800,
    margin=dict(l=20, r=20, t=30, b=0),  # extra bottom margin for legend
    legend=dict(
        orientation="v",
        y=-0.4,
        x=0,
        xanchor="left",
        font=dict(size=14)
    )
)
# enforce 1:1 aspect ratio
fig.update_xaxes(scaleanchor="y", scaleratio=1)
fig.update_yaxes(scaleanchor="x", scaleratio=1)
st.plotly_chart(fig, use_container_width=False)

# 3) Feature Profile (wider allowed)
st.subheader("Feature Profile (Z-Scores)")
skip = {"Player","Age","Tm","G","MP","cluster","cluster_name"}
feat_cols = [c for c in df_feat.columns if c not in skip]
z = ((df_feat[feat_cols] - df_feat[feat_cols].mean())
     / df_feat[feat_cols].std(ddof=0))
z["cluster"] = df_assign["cluster"]
profile = z.groupby("cluster").median().loc[selected]
st.bar_chart(profile, use_container_width=True)

