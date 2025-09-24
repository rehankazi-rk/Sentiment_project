import pandas as pd
import joblib
from sklearn.metrics import accuracy_score, classification_report

# Load processed data
df = pd.read_csv("data/processed_reviews.csv")
X = df['Clean_Review']
y = df['Sentiment']

# Load model & vectorizer
model = joblib.load("sentiment_model.pkl")
vectorizer = joblib.load("tfidf_vectorizer.pkl")

# Split (optional)
from sklearn.model_selection import train_test_split
X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.2, random_state=42)

# Transform text
X_test_vec = vectorizer.transform(X_test)

# Predict & evaluate
y_pred = model.predict(X_test_vec)
print("Accuracy:", accuracy_score(y_test, y_pred))
print(classification_report(y_test, y_pred))
