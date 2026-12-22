
import pandas as pd
from pathlib import Path
from preprocessing import clean_text


# ==========================================
# FILE PATHS
# ==========================================

BASE_DIR = Path(__file__).resolve().parent.parent

INPUT_PATH = BASE_DIR / "data/processed/sentiment.csv"

OUTPUT_PATH = BASE_DIR / "data/processed/cleaned_sentiment.csv"


# ==========================================
# LOAD DATASET
# ==========================================

print("\nLoading prepared dataset...")

df = pd.read_csv(INPUT_PATH)

df = df.dropna(subset=["text", "sentiment"])

original_count = len(df)

print("Total records before cleaning:", original_count)


# ==========================================
# APPLY NLP PREPROCESSING
# ==========================================

print("\nCleaning all reviews...")

df["cleaned_text"] = df["text"].apply(clean_text)


# ==========================================
# REMOVE EMPTY REVIEWS
# ==========================================

df = df[df["cleaned_text"].str.strip() != ""]


# ==========================================
# REMOVE CONFLICTING LABELS
# ==========================================

label_counts = df.groupby(
    "cleaned_text"
)["sentiment"].transform("nunique")

df = df[label_counts == 1]


# ==========================================
# REMOVE DUPLICATES
# ==========================================

df = df.drop_duplicates(
    subset=["cleaned_text"]
)

df = df.reset_index(drop=True)


# ==========================================
# SAVE CLEANED DATASET
# ==========================================

df.to_csv(
    OUTPUT_PATH,
    index=False,
    encoding="utf-8"
)


# ==========================================
# DISPLAY RESULTS
# ==========================================

print("\n===== CLEANING RESULTS =====")

print("Original records:", original_count)

print("Cleaned records:", len(df))

print("Removed records:", original_count - len(df))

print("\nSentiment distribution:")

print(df["sentiment"].value_counts())

print("\nSample processed reviews:")

print(
    df[["text", "cleaned_text", "sentiment"]]
    .head(5)
    .to_string(index=False)
)

print("\nCleaned dataset saved at:")

print(OUTPUT_PATH)

print("\nDataset cleaning completed successfully!")
