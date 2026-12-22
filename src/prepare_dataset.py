
import pandas as pd
from pathlib import Path

BASE_DIR = Path(__file__).resolve().parent.parent

# Load original dataset
df = pd.read_csv(
    BASE_DIR / "data/raw/Tweets.csv"
)

# Select required columns
df = df[["text", "airline_sentiment"]].copy()

# Rename target column
df = df.rename(
    columns={"airline_sentiment": "sentiment"}
)

# Remove missing values
df = df.dropna(subset=["text", "sentiment"])

# Standardize sentiment labels
df["sentiment"] = (
    df["sentiment"]
    .str.lower()
    .str.strip()
)

# Keep valid sentiment classes
df = df[df["sentiment"].isin(
    ["positive", "negative", "neutral"]
)]

# Remove empty reviews
df["text"] = df["text"].str.strip()
df = df[df["text"] != ""]

# Remove conflicting labels for identical text
label_counts = df.groupby("text")["sentiment"].transform("nunique")
df = df[label_counts == 1]

# Remove duplicate reviews
df = df.drop_duplicates(subset=["text"])

# Reset index
df = df.reset_index(drop=True)

# Save prepared dataset
output_path = BASE_DIR / "data/processed/sentiment.csv"

output_path.parent.mkdir(
    parents=True,
    exist_ok=True
)

df.to_csv(
    output_path,
    index=False,
    encoding="utf-8"
)

print("\nDataset prepared successfully!")

print("Total records:", len(df))

print("\nSentiment distribution:")
print(df["sentiment"].value_counts())

print("\nDataset saved at:")
print(output_path)

print("\nFirst five records:")
print(df.head())

