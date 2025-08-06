
import streamlit as st
import pandas as pd

st.title("NBA Centers Archetypes — MVP")
try:
    df = pd.read_csv("data/processed/pca_2d.csv")
    st.dataframe(df.head())
except FileNotFoundError:
    st.warning("Run make features && make cluster first.")
