# Asian Paints Annual Report Analysis (FY 2024–25) 📊🎨

This project analyzes the **Annual Report of Asian Paints for the financial year 2024–25** using Python and Natural Language Processing (NLP) techniques. The goal is to extract insights from the report, visualize key information, and identify major topics discussed in the report.

---

## Project Overview
Each student works on the annual report of a unique company (excluding banks and financial services) to perform a comprehensive textual and sentiment analysis. This repository focuses on **Asian Paints**.

---

## Tasks Performed

1. **Import PDF and Read Pages**  
   The report is loaded using PyMuPDF (`fitz`) and all pages are extracted.  

2. **Save Data into a DataFrame**  
   Each page’s text is stored in a pandas DataFrame for further processing.  

3. **Preprocessing**  
   Text is cleaned by converting to lowercase, removing punctuation, digits, special characters, and stopwords.  

4. **Sentence Tokenization & Sentiment Analysis**  
   Sentences are tokenized and polarity/subjectivity is calculated using the **TextBlob** library.  

5. **Word Tokenization & Preprocessing**  
   Words are tokenized and cleaned for frequency analysis.  

6. **Frequent Words & Word Cloud**  
   Visualize the most common words using word frequency tables and a **WordCloud**.  

7. **Document-Term Matrix**  
   Convert the corpus into a Term-Frequency / Document-Term Matrix (TF/DTM) for topic modeling.  

8. **Topic Modeling**  
   Build **Latent Dirichlet Allocation (LDA)** model with Gibbs Sampling to identify 10 key topics discussed in the report.  

---

## Technologies & Libraries Used

- **Python** – Core programming language  
- **Streamlit** – Optional interactive dashboard  
- **Pandas** – Data handling and manipulation  
- **PyMuPDF (fitz)** – PDF extraction  
- **NLTK** – Tokenization and stopword removal  
- **TextBlob** – Sentiment analysis  
- **WordCloud & Matplotlib** – Data visualization  
- **Gensim** – Topic modeling with LDA  

---

## Project Outcome

- Page-wise and sentence-wise **sentiment analysis**  
- **Most frequent words** and **WordCloud visualizations**  
- **Topic modeling** with 10 main topics  
- Fully automated **text preprocessing pipeline** for PDFs  

---

## How to Run

1. Clone this repository:
   ```bash
   git clone <your-repo-url>
   cd <your-repo-folder>
