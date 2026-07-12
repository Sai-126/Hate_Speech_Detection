from sklearn.feature_extraction.text import TfidfVectorizer
import joblib


def extract_features(df):
    """
    Convert cleaned text into TF-IDF features.
    """

    vectorizer = TfidfVectorizer(max_features=5000)

    X = vectorizer.fit_transform(df["cleaned_tweet"])

    y = df["label"]

    return X, y, vectorizer


def save_vectorizer(vectorizer, path="models/tfidf_vectorizer.pkl"):
    """
    Save the trained TF-IDF vectorizer.
    """

    joblib.dump(vectorizer, path)
    print(f"TF-IDF Vectorizer saved to {path}")