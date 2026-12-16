"""Step 1: load the SMS Spam Collection and look at it."""
import csv

import pandas as pd

df = pd.read_csv(
    "data/SMSSpamCollection",
    sep="\t",
    header=None,
    names=["label", "text"],
    quoting=csv.QUOTE_NONE,  # messages contain quote characters; read them as plain text
)

print("Shape (rows, columns):", df.shape)
print("\nFirst 5 rows:")
print(df.head())
print("\nHow many of each label:")
print(df["label"].value_counts())
print("\nAs percentages:")
print((df["label"].value_counts(normalize=True) * 100).round(1))
print("\nAverage message length (characters):")
print(df.assign(length=df["text"].str.len()).groupby("label")["length"].mean().round(0))
print("\nThree random spam examples:")
for t in df[df["label"] == "spam"].sample(3, random_state=1)["text"]:
    print(" -", t)
