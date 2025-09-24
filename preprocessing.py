import pandas as pd
import re
import nltk
from nltk.stem import WordNetLemmatizer
from sklearn.model_selection import train_test_split

nltk.download('punkt')
nltk.download('wordnet')

# Load dataset
df = pd.read_csv(r"C:\Users\Rehan\Desktop\Rehan\Sentiment_project\data\reviews_10k.csv")

# Check the column names
print(df.columns)

# Drop missing values
df = df.dropna(subset=['Text', 'Score'])

# Convert ratings to sentiment labels
def map_sentiment(star):
    if star >= 4:
        return 'positive'
    elif star <= 2:
        return 'negative'
    else:
        return 'neutral'

df['Sentiment'] = df['Score'].apply(map_sentiment)

# Clean text
def clean_text(text):
    text = text.lower()
    text = re.sub(r'http\S+', '', text)
    text = re.sub(r'[^a-z\s]', '', text)
    text = re.sub(r'\s+', ' ', text).strip()
    return text

df['Clean_Review'] = df['Text'].apply(clean_text)

# Lemmatize
lemmatizer = WordNetLemmatizer()
def lemmatize_text(text):
    return ' '.join([lemmatizer.lemmatize(word) for word in text.split()])

df['Clean_Review'] = df['Clean_Review'].apply(lemmatize_text)

# Split dataset (optional if you want to save separately)
X = df['Clean_Review']
y = df['Sentiment']
X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.2, random_state=42)

# Save processed dataset
df.to_csv("data/processed_reviews.csv", index=False)
print("Preprocessing done. Processed file saved!")
