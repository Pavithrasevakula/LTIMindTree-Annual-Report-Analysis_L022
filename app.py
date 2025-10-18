import streamlit as st
import pandas as pd
import numpy as np
import pickle
from wordcloud import WordCloud
import matplotlib.pyplot as plt
import seaborn as sns
import PyPDF2
import re

# Set page config
st.set_page_config(layout="wide", page_title="LTIMindtree Annual Report Analysis")

# --- Load Data and Models ---
@st.cache_data
def load_data():
    """Loads all necessary data and models from pickle files."""
    try:
        with open('processed_data.pkl', 'rb') as f:
            processed_data = pickle.load(f)
        with open('tfidf_vectorizer.pkl', 'rb') as f:
            tfidf_vectorizer = pickle.load(f)
        with open('lda_model.pkl', 'rb') as f:
            lda_model = pickle.load(f)
        
        # Extract data from the processed_data dictionary
        df = processed_data['df']
        sentiment_df = processed_data['sentiment_df']
        word_frequency = processed_data['word_frequency']
        topics = processed_data['topics']
        feature_names = processed_data['feature_names']
        statistics = processed_data['statistics']

        return df, sentiment_df, word_frequency, topics, tfidf_vectorizer, lda_model, feature_names, statistics
    except FileNotFoundError:
        st.error("One or more required pickle files are not found. Please run the notebook to generate them.")
        return None, None, None, None, None, None, None, None

df, sentiment_df, word_frequency, topics, tfidf_vectorizer, lda_model, feature_names, statistics = load_data()


# --- App UI ---
if df is not None:
    st.title("LTIMindtree Company Annual Report 2024-2025 Analysis")

    # --- Sidebar ---
    st.sidebar.header("Navigation")
    page = st.sidebar.radio("Go to", ["Overview", "Sentiment Analysis", "Word Frequency", "Topic Modeling", "Document Explorer", "Keyword Search"])

    # --- Overview Page ---
    if page == "Overview":
        st.header("Report Overview")
        st.write("This section provides a general overview of the analyzed document.")
        
        col1, col2, col3 = st.columns(3)
        col1.metric("Total Pages", statistics['total_pages'])
        col2.metric("Total Words (Preprocessed)", f"{statistics['total_words']:,}")
        col3.metric("Unique Words", f"{statistics['unique_words']:,}")

        st.subheader("Document Statistics")
        st.image('document_statistics_visualization.png', use_column_width=True)


    # --- Sentiment Analysis Page ---
    elif page == "Sentiment Analysis":
        st.header("Sentiment Analysis")
        st.write("Analysis of the sentiment expressed in the annual report.")
        
        st.image('sentiment_analysis_visualization.png', use_column_width=True)

        st.subheader("Sentiment Data")
        st.dataframe(sentiment_df)


    # --- Word Frequency Page ---
    elif page == "Word Frequency":
        st.header("Word Frequency and Word Cloud")
        st.write("The most common words found in the report after preprocessing.")
        
        st.image('word_frequency_visualization.png', use_column_width=True)

        st.subheader("Top 200 Word Frequencies")
        freq_df = pd.DataFrame(word_frequency.items(), columns=['Word', 'Frequency'])
        st.dataframe(freq_df)


    # --- Topic Modeling Page ---
    elif page == "Topic Modeling":
        st.header("Topic Modeling (LDA)")
        st.write("Discovered topics and their keyword distributions.")

        st.image('topic_modeling_visualization.png', use_column_width=True)

        st.subheader("Topics and Top Keywords")
        topics_df = pd.DataFrame(topics)
        st.table(topics_df)


    # --- Document Explorer Page ---
    elif page == "Document Explorer":
        st.header("Document Explorer")
        page_num = st.slider("Select a page to view:", 1, len(df), 1)

        st.subheader(f"Page {page_num}")
        
        col1, col2 = st.columns(2)
        
        with col1:
            st.write("**Original Text**")
            st.text_area("", df.loc[df['Page_Number'] == page_num, 'Text'].iloc[0], height=400)
            
        with col2:
            st.write("**Preprocessed Text**")
            st.text_area("", df.loc[df['Page_Number'] == page_num, 'Preprocessed_Text'].iloc[0], height=400)

    # --- Keyword Search Page ---
    elif page == "Keyword Search":
        st.header("Keyword Search")
        keyword = st.text_input("Enter a keyword to search for in the document:")

        if keyword:
            keyword = keyword.lower()
            results = []
            for index, row in df.iterrows():
                if re.search(r'\b' + re.escape(keyword) + r'\b', row['Text'].lower()):
                    results.append({
                        'Page Number': row['Page_Number'],
                        'Text': row['Text']
                    })
            
            if results:
                st.write(f"Found '{keyword}' on {len(results)} pages.")
                for result in results:
                    st.write(f"**Page {result['Page Number']}**")
                    # Highlight the keyword
                    highlighted_text = re.sub(f'({re.escape(keyword)})', r'**\1**', result['Text'], flags=re.IGNORECASE)
                    st.markdown(highlighted_text)
            else:
                st.write(f"No results found for '{keyword}'.")
else:
    st.error("Could not load data. Please ensure the required files are present.")
