import pandas as pd
import re
import nltk
from nltk.corpus import stopwords

# Download stopwords (only the first time)
nltk.download("stopwords")

# Load stopwords
stop_words = set(stopwords.words("english"))


def load_data(file_path):
    """
    Load the dataset and keep only the required columns.
    """
    df = pd.read_csv(file_path)

    # Keep required columns
    df = df[['tweet', 'class']]

    # Rename 'class' column to 'label'
    df.rename(columns={'class': 'label'}, inplace=True)

    return df


def clean_text(text):
    """
    Clean the tweet text.
    """
    text = str(text).lower()

    # Remove URLs
    text = re.sub(r'http\S+', '', text)

    # Remove mentions (@username)
    text = re.sub(r'@\w+', '', text)

    # Remove hashtags (#hashtag)
    text = re.sub(r'#\w+', '', text)

    # Remove punctuation, numbers, and special characters
    text = re.sub(r'[^a-z\s]', '', text)

    # Remove stopwords
    text = ' '.join(
        word for word in text.split()
        if word not in stop_words
    )

    return text


def preprocess_data(df):
    """
    Apply text cleaning to the dataset.
    """
    df["cleaned_tweet"] = df["tweet"].apply(clean_text)
    return df