"""Step 2: train a simple spam model and measure precision and recall."""
import csv

import pandas as pd
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.metrics import classification_report, confusion_matrix
from sklearn.model_selection import train_test_split
from sklearn.naive_bayes import MultinomialNB
from sklearn.pipeline import make_pipeline

df = pd.read_csv(
    "data/SMSSpamCollection",
    sep="\t",
    header=None,
    names=["label", "text"],
    quoting=csv.QUOTE_NONE,
)

# Hold back 20% of messages the model never sees during training.
# stratify keeps the same spam/ham ratio in both parts.
X_train, X_test, y_train, y_test = train_test_split(
    df["text"], df["label"], test_size=0.2, random_state=42, stratify=df["label"]
)

# 1) TfidfVectorizer turns each message into numbers: one per word,
#    higher when the word is frequent in this message but rare overall.
# 2) MultinomialNB (Naive Bayes) learns how likely each word is in spam vs ham.
model = make_pipeline(TfidfVectorizer(), MultinomialNB())
model.fit(X_train, y_train)

predictions = model.predict(X_test)

print(f"Trained on {len(X_train)} messages, tested on {len(X_test)}.\n")
print(classification_report(y_test, predictions, digits=3))

cm = confusion_matrix(y_test, predictions, labels=["ham", "spam"])
print("Confusion matrix (rows = truth, columns = prediction):")
print(f"               pred ham  pred spam")
print(f"  real ham     {cm[0][0]:8d}  {cm[0][1]:9d}")
print(f"  real spam    {cm[1][0]:8d}  {cm[1][1]:9d}")

# Save the trained model (vectorizer + Naive Bayes together) to one file,
# so we can load it later without retraining.
import joblib

joblib.dump(model, "model.joblib")
print("\nSaved model to model.joblib")
