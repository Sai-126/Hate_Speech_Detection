from src.data_preprocessing import load_data, preprocess_data
from src.feature_engineering import extract_features, save_vectorizer
from src.train_model import train_model, save_model
from src.evaluate import evaluate_model


def main():
    print("=" * 50)
    print(" Hate Speech Detection Using Machine Learning ")
    print("=" * 50)

    # Step 1: Load Dataset
    print("\nLoading dataset...")
    df = load_data("dataset/labeled_data.csv")

    # Step 2: Preprocess Data
    print("Preprocessing text...")
    df = preprocess_data(df)

    # Step 3: Feature Engineering
    print("Extracting TF-IDF features...")
    X, y, vectorizer = extract_features(df)

    # Step 4: Train Model
    print("Training Logistic Regression model...")
    model, X_train, X_test, y_train, y_test = train_model(X, y)

    # Step 5: Save Model & Vectorizer
    print("Saving model and vectorizer...")
    save_model(model)
    save_vectorizer(vectorizer)

    # Step 6: Evaluate Model
    print("Evaluating model...")
    evaluate_model(model, X_test, y_test)

    print("\nProject completed successfully!")
    print("Model saved in: models/model.pkl")
    print("Vectorizer saved in: models/tfidf_vectorizer.pkl")


if __name__ == "__main__":
    main()