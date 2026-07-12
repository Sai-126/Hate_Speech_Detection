from sklearn.model_selection import train_test_split
from sklearn.linear_model import LogisticRegression
import joblib


def train_model(X, y):
    """
    Split the dataset and train the Logistic Regression model.
    """

    # Split dataset
    X_train, X_test, y_train, y_test = train_test_split(
        X,
        y,
        test_size=0.2,
        random_state=42,
        stratify=y
    )

    # Create model
    model = LogisticRegression(max_iter=1000)

    # Train model
    model.fit(X_train, y_train)

    return model, X_train, X_test, y_train, y_test


def save_model(model, path="models/model.pkl"):
    """
    Save the trained model.
    """

    joblib.dump(model, path)
    print(f"Model saved to {path}")