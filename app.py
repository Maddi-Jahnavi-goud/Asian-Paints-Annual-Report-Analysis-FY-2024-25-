import streamlit as st
import pandas as pd
import fitz  # PyMuPDF
import re
import nltk
from nltk.corpus import stopwords
from nltk.tokenize import word_tokenize
from textblob import TextBlob
from collections import Counter
from wordcloud import WordCloud
import matplotlib.pyplot as plt
import gensim
from gensim import corpora
import os # Import the os module to check for file existence

# --- CHANGE 1: Define the PDF file path directly ---
PDF_FILE_PATH = r"D:\Btech(CSE-DS)\sem7\nlp\notees&code\Asian Paints IR 2024-25 (1).pdf"

# --- NLTK Setup ---
try:
    stopwords.words('english')
except LookupError:
    nltk.download('stopwords')
try:
    nltk.data.find('tokenizers/punkt')
except LookupError:
    nltk.download('punkt')

# --- Caching for Performance ---
# --- CHANGE 2: Modify the function to accept a file path instead of an uploaded file ---
@st.cache_data
def extract_text_from_pdf(pdf_path):
    """Extracts text from a PDF file located at a specific path."""
    doc = fitz.open(pdf_path)
    text_data = [page.get_text() for page in doc]
    return text_data

@st.cache_data
def preprocess_text(text):
    """Cleans and preprocesses a single string of text."""
    text = text.lower()
    text = re.sub(r'[^a-zA-Z\s]', '', text)
    tokens = word_tokenize(text)
    stop_words = set(stopwords.words('english'))
    custom_stopwords = ['lakhs', 'crore', 'company', 'fy', 'rs', 'india', 'ltd', 'limited', 'paints', 'asian']
    stop_words.update(custom_stopwords)
    filtered_tokens = [word for word in tokens if word not in stop_words and len(word) > 2]
    return filtered_tokens

# --- Main App ---
st.set_page_config(layout="wide")
st.title("Asian Paints Annual Report Analyzer 📈")
st.write("This dashboard automatically analyzes the content of the Asian Paints annual report.")

# --- CHANGE 3: Remove the file uploader and process the hardcoded file directly ---
if os.path.exists(PDF_FILE_PATH):
    # Process Data
    with st.spinner('Reading and processing the Asian Paints report...'):
        raw_text_list = extract_text_from_pdf(PDF_FILE_PATH)
        df = pd.DataFrame({
            'page_num': range(1, len(raw_text_list) + 1),
            'raw_text': raw_text_list
        })
        df['tokenized_text'] = df['raw_text'].apply(preprocess_text)
        all_words = [word for tokens in df['tokenized_text'] for word in tokens]

    st.success(f"Successfully processed {len(df)} pages from the report!")

    # --- Display Results ---

    # Sentiment Analysis
    st.header("Sentiment Analysis per Page")
    page_to_analyze = st.slider("Select a page to view its sentiment", 1, len(df), 5)
    selected_page_text = df.loc[df['page_num'] == page_to_analyze, 'raw_text'].iloc[0]
    blob = TextBlob(selected_page_text)
    col1, col2 = st.columns(2)
    col1.metric("Polarity", f"{blob.sentiment.polarity:.2f}")
    col2.metric("Subjectivity", f"{blob.sentiment.subjectivity:.2f}")

    # Frequent Words and Word Cloud
    st.header("Frequent Words & Word Cloud")
    col1, col2 = st.columns([1, 2])
    with col1:
        st.subheader("Top 20 Most Frequent Words")
        word_freq = Counter(all_words)
        freq_df = pd.DataFrame(word_freq.most_common(20), columns=['Word', 'Frequency'])
        st.dataframe(freq_df)
    with col2:
        st.subheader("Word Cloud")
        wordcloud_text = " ".join(all_words)
        wordcloud = WordCloud(width=800, height=400, background_color='white', colormap='viridis').generate(wordcloud_text)
        fig, ax = plt.subplots(figsize=(10, 5))
        ax.imshow(wordcloud, interpolation='bilinear')
        ax.axis('off')
        st.pyplot(fig)

    # Topic Modeling (LDA)
    st.header("Topic Modeling with LDA")
    with st.spinner("Building topic model..."):
        dictionary = corpora.Dictionary(df['tokenized_text'])
        corpus = [dictionary.doc2bow(text) for text in df['tokenized_text']]
        lda_model = gensim.models.LdaModel(
            corpus=corpus, id2word=dictionary, num_topics=10, random_state=100, passes=10
        )
        topics = lda_model.print_topics(num_words=5)
        for i, topic in enumerate(topics):
            st.markdown(f"**Topic {i+1}:** {topic[1]}")

else:
    st.error(f"Error: The file '{PDF_FILE_PATH}' was not found in this directory.")
    st.info("Please make sure the report PDF is in the same folder as the app.py script.")