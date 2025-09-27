import pandas as pd
import streamlit as st

@st.cache_data
def load_data():
    cols = ["title", "abstract", "publish_time", "journal"]
    df = pd.read_csv("metadata.csv", usecols=cols, nrows=100000, low_memory=False)
    return df

st.title("Research Paper Search")

df = load_data()
st.write(f"Data loaded: {df.shape}")
