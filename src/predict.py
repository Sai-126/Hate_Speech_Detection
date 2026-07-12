import joblib

# Label mapping
LABEL_MAP = {
    0: "Hate Speech",
    1: "Offensive Language",
    2: "Neither"
}


def predict_text(text, model_path="models/model.pkl", vectorizer_path="models/tfidf_vectorizer.pkl"):
    """
    Predict the class of a new text.
    """

    # Load trained model
    model = joblib.load(model_path)

    # Load TF-IDF vectorizer
    vectorizer = joblib.load(vectorizer_path)

    # Convert text to TF-IDF features
    text_vector = vectorizer.transform([text])

    # Predict label
    prediction = model.predict(text_vector)[0]

    return LABEL_MAP[prediction]


if __name__ == "__main__":
    sample_text = input("Enter a sentence: ")

    result = predict_text(sample_text)

    print("\nPrediction:", result)