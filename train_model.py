import re
import joblib
import pandas as pd
from datasets import load_dataset
from sklearn.model_selection import train_test_split
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import accuracy_score, classification_report, confusion_matrix

print("1. Downloading Twitter US Airline Sentiment Dataset...")
dataset = load_dataset("osanseviero/twitter-airline-sentiment", split="train")
df = pd.DataFrame(dataset)[["text", "airline_sentiment"]].dropna()

def clean_text(text):
    text = str(text).lower()
    text = re.sub(r"http\S+|www\S+|https\S+", "", text, flags=re.MULTILINE)
    text = re.sub(r"@\w+|#", "", text)
    text = re.sub(r"<.*?>", "", text)
    text = re.sub(r"[^a-z\s]", " ", text)
    text = re.sub(r"\s+", " ", text).strip()
    return text

print("2. Cleaning and preprocessing text...")
df["clean_text"] = df["text"].apply(clean_text)
df = df[df["clean_text"] != ""]

# Balanced dataset banana (Pandas 3.x compatible)
min_count = df["airline_sentiment"].value_counts().min()
df_balanced = pd.concat([
    df[df["airline_sentiment"] == label].sample(min_count, random_state=42)
    for label in df["airline_sentiment"].unique()
]).reset_index(drop=True)

print("Balanced class counts:\n", df_balanced["airline_sentiment"].value_counts(), "\n")

X_train, X_test, y_train, y_test = train_test_split(
    df_balanced["clean_text"],
    df_balanced["airline_sentiment"],
    test_size=0.2,
    random_state=42,
    stratify=df_balanced["airline_sentiment"],
)

print("3. Extracting TF-IDF (Unigram & Bigram) features...")
vectorizer = TfidfVectorizer(ngram_range=(1, 2), max_features=5000, stop_words="english")
X_train_tfidf = vectorizer.fit_transform(X_train)
X_test_tfidf = vectorizer.transform(X_test)

print("4. Training Logistic Regression model...")
model = LogisticRegression(max_iter=1000, random_state=42)
model.fit(X_train_tfidf, y_train)

y_pred = model.predict(X_test_tfidf)
acc = accuracy_score(y_test, y_pred)
print(f"\nModel Accuracy: {acc * 100:.2f}%")
print("\nClassification Report:\n", classification_report(y_test, y_pred))
print("Confusion Matrix:\n", confusion_matrix(y_test, y_pred))

joblib.dump(model, "sentiment_model.joblib")
joblib.dump(vectorizer, "tfidf_vectorizer.joblib")
print("\nSUCCESS: 'sentiment_model.joblib' and 'tfidf_vectorizer.joblib' saved!")