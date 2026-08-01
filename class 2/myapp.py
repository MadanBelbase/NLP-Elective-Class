import streamlit as st
import nltk
from nltk.tokenize import word_tokenize
from nltk.probability import FreqDist
from nltk.corpus import stopwords
from wordcloud import WordCloud
import matplotlib.pyplot as plt
from vaderSentiment.vaderSentiment import SentimentIntensityAnalyzer

#downloads
nltk.download('punkt')
nltk.download('punkt_tab')
nltk.download('stopwords')

#UI
st.title("Text Analysis App")
st.write("Enter text here")
st.write("• Show frequency distribution of cleaned words")
st.write("• Generate a word cloud")
st.write("• Perform sentiment analysis using VADER")

text = st.text_area("Enter your text here:", height=200)

if text.strip() == "":
    st.warning("Please enter some text to analyze")
else:
    # tokenization
    words = word_tokenize(text)

    # remove punctuation + lowercase
    words_nopunc = [w.lower() for w in words if w.isalpha()]

    # stopwords
    stop_words = set(stopwords.words('english'))
    words_cleaned = [w for w in words_nopunc if w not in stop_words]

    # frequency distribution
    freq_dist = FreqDist(words_cleaned)
    st.subheader("Frequency Distribution")

    top_words = freq_dist.most_common(10)
    words, freqs = zip(*top_words)

    fig, ax = plt.subplots()
    ax.bar(words, freqs)
    ax.set_xlabel('Words')
    ax.set_ylabel('Frequency')
    ax.set_title('Top 10 Words (No Punctuation, No Stopwords)')
    plt.xticks(rotation=45)
    st.pyplot(fig)

    # word cloud
    st.subheader("Word Cloud")
    cleaned_text = ' '.join(words_cleaned)
    wordcloud_clean = WordCloud(width=800, height=400, background_color='white').generate(cleaned_text)

    fig_wc, ax_wc = plt.subplots(figsize=(10, 5))
    ax_wc.imshow(wordcloud_clean, interpolation='bilinear')
    ax_wc.axis('off')
    st.pyplot(fig_wc)

    # sentiment analysis
    st.subheader("Sentiment Analysis (VADER)")
    analyzer = SentimentIntensityAnalyzer()
    sentiment_scores = analyzer.polarity_scores(text)

    st.write("VADER sentiment scores:", sentiment_scores)

    # interpret sentiment scores
    if sentiment_scores['compound'] >= 0.05:
        st.write("overall sentiment: positive")
    elif sentiment_scores['compound'] <= -0.05:
        st.write("overall sentiment: negative")
    else:
        st.write("overall sentiment: neutral")