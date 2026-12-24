
import pandas as pd
import joblib

from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import LogisticRegression
from sklearn.model_selection import train_test_split
from sklearn.pipeline import Pipeline
from sklearn.metrics import accuracy_score

# Sample training dataset
data = {
    "text": [
        "Government announces new education policy",
        "Scientists discover new planet",
        "School introduces new examination rules",
        "Health department launches vaccination campaign",
        "Breaking shocking secret celebrity becomes alien",
        "Miracle medicine cures every disease instantly",
        "Secret organisation controls the entire world",
        "Unbelievable news everyone must share immediately",
        "Researchers publish a new climate study",
        "University announces scholarship programme",
        "Scientists confirm new research findings",
        "Government releases annual economic report",
        "Doctors recommend regular health checkups",
        "Earth will disappear tomorrow according to rumours",
        "Unknown source claims impossible scientific discovery",
        "Celebrity secretly reveals unbelievable conspiracy"
    ],
    "label": [
        1, 1, 1, 1,
        0, 0, 0, 0,
        1, 1, 1, 1,
        1, 0, 0, 0
    ]
}

df = pd.DataFrame(data)

# Split the dataset
X_train, X_test, y_train, y_test = train_test_split(
    df["text"],
    df["label"],
    test_size=0.25,
    random_state=42,
    stratify=df["label"]
)

# Create machine learning pipeline
model = Pipeline([
    ("tfidf", TfidfVectorizer()),
    ("classifier", LogisticRegression())
])

# Train model
model.fit(X_train, y_train)

# Test model
predictions = model.predict(X_test)
accuracy = accuracy_score(y_test, predictions)

print("Model trained successfully!")
print("Test accuracy:", accuracy)

# Save model
joblib.dump(model, "fake_news_model.pkl")

print("Model saved successfully!")
