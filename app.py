import streamlit as st
import pandas as pd
import matplotlib.pyplot as plt
import seaborn as sns
from wordcloud import WordCloud
import numpy as np

# Set page config first
st.set_page_config(page_title="CORD-19 Explorer", layout="wide")

@st.cache_data
def load_optimized_data():
    """Load data with memory optimization"""
    try:
        # Load only essential columns with limited rows
        useful_cols = ['title', 'abstract', 'journal', 'publish_time', 'authors']
        
        # First, check what columns actually exist
        with open("metadata.csv", 'r') as f:
            header = f.readline().strip().split(',')
        
        # Use only columns that exist in the file
        available_cols = [col for col in useful_cols if col in header]
        
        if not available_cols:
            available_cols = header[:5]  # Fallback to first 5 columns
        
        st.info(f"Loading columns: {available_cols}")
        
        # Load data with sampling for large files
        df = pd.read_csv(
            "metadata.csv", 
            usecols=available_cols,
            nrows=50000,  # Limit rows to prevent memory issues
            low_memory=False,
            encoding='utf-8'
        )
        
        # Process dates safely
        df['publish_time'] = pd.to_datetime(df['publish_time'], errors='coerce')
        df['year'] = df['publish_time'].dt.year
        
        # Drop rows where essential columns are missing
        df = df.dropna(subset=['title', 'publish_time'])
        
        return df
        
    except Exception as e:
        st.error(f"Error loading data: {e}")
        return pd.DataFrame()

# Load data
df = load_optimized_data()

if df.empty:
    st.error("❌ No data loaded. The file may be too large or corrupted.")
    st.stop()

st.title("📊 CORD-19 Data Explorer")
st.write(f"Exploring {len(df):,} COVID-19 research papers")

# Sidebar filters
st.sidebar.header("Filters")

# Year filter with available years only
available_years = sorted(df['year'].dropna().unique())
if available_years:
    min_year, max_year = int(min(available_years)), int(max(available_years))
    years = st.sidebar.slider(
        "Select year range", 
        min_year, 
        max_year, 
        (max(min_year, 2020), min(max_year, 2021))
    )
else:
    st.error("No valid years found in the data")
    st.stop()

# Filter data
filtered = df[(df['year'] >= years[0]) & (df['year'] <= years[1])]

if filtered.empty:
    st.warning("No data available for selected year range")
    st.stop()

# Main content in tabs
tab1, tab2, tab3, tab4 = st.tabs(["Overview", "Publications Timeline", "Journal Analysis", "Text Analysis"])

with tab1:
    st.header("Dataset Overview")
    
    col1, col2, col3, col4 = st.columns(4)
    
    with col1:
        st.metric("Total Papers", len(filtered))
    
    with col2:
        st.metric("Date Range", f"{years[0]} - {years[1]}")
    
    with col3:
        st.metric("Available Journals", filtered['journal'].nunique())
    
    with col4:
        st.metric("Memory Usage", f"{filtered.memory_usage(deep=True).sum() / 1024 / 1024:.1f} MB")
    
    st.subheader("Sample Data")
    st.dataframe(filtered[['title', 'journal', 'publish_time']].head(10))

with tab2:
    st.header("Publications Timeline")
    
    # Publications by year
    year_counts = filtered['year'].value_counts().sort_index()
    
    fig, ax = plt.subplots(figsize=(10, 6))
    ax.bar(year_counts.index, year_counts.values, color='skyblue', edgecolor='navy')
    ax.set_xlabel('Year')
    ax.set_ylabel('Number of Publications')
    ax.set_title('Publications by Year')
    ax.grid(axis='y', alpha=0.3)
    
    # Add value labels on bars
    for i, v in enumerate(year_counts.values):
        ax.text(year_counts.index[i], v + 0.01 * max(year_counts.values), 
                str(v), ha='center', va='bottom')
    
    st.pyplot(fig)

with tab3:
    st.header("Journal Analysis")
    
    # Top journals
    top_journals = filtered['journal'].value_counts().head(10)
    
    fig, ax = plt.subplots(figsize=(10, 8))
    sns.barplot(x=top_journals.values, y=top_journals.index, ax=ax, palette='viridis')
    ax.set_xlabel('Number of Publications')
    ax.set_ylabel('Journal')
    ax.set_title('Top 10 Journals by Publication Count')
    
    # Add value labels
    for i, v in enumerate(top_journals.values):
        ax.text(v + 0.01 * max(top_journals.values), i, str(v), va='center')
    
    st.pyplot(fig)

with tab4:
    st.header("Text Analysis")
    
    # Word cloud
    st.subheader("Word Cloud from Paper Titles")
    
    # Check if we have enough text data
    titles = filtered['title'].dropna()
    if len(titles) > 0:
        text = " ".join(titles.astype(str).tolist())
        
        # Generate word cloud
        wordcloud = WordCloud(
            width=800, 
            height=400, 
            background_color="white",
            colormap='plasma',
            max_words=100
        ).generate(text)
        
        fig, ax = plt.subplots(figsize=(12, 6))
        ax.imshow(wordcloud, interpolation="bilinear")
        ax.axis("off")
        ax.set_title('Most Frequent Words in Paper Titles', fontsize=16)
        st.pyplot(fig)
    else:
        st.warning("No title data available for word cloud")

# Additional statistics
st.sidebar.header("Quick Stats")
st.sidebar.write(f"**Papers in range:** {len(filtered):,}")
st.sidebar.write(f"**Total journals:** {filtered['journal'].nunique()}")
st.sidebar.write(f"**Date range:** {filtered['publish_time'].min().date()} to {filtered['publish_time'].max().date()}")

# Search functionality
st.sidebar.header("Search Papers")
search_term = st.sidebar.text_input("Search in titles:")

if search_term:
    search_results = filtered[filtered['title'].str.contains(search_term, case=False, na=False)]
    st.sidebar.write(f"Found {len(search_results)} papers")
    
    if len(search_results) > 0:
        st.sidebar.dataframe(search_results[['title', 'journal', 'publish_time']].head(5))