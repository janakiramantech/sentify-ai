
import pandas as pd
import matplotlib.pyplot as plt
import seaborn as sns
from pathlib import Path

# ==========================================
# FILE PATHS
# ==========================================

BASE_DIR = Path(__file__).resolve().parent.parent

DATA_PATH = BASE_DIR / "data" / "raw" / "Tweets.csv"
REPORT_DIR = BASE_DIR / "reports"

REPORT_DIR.mkdir(exist_ok=True)

# ==========================================
# LOAD DATASET
# ==========================================

print("\nLoading dataset...")

df = pd.read_csv(DATA_PATH)

print("\nDataset loaded successfully!")

# ==========================================
# DATASET INFORMATION
# ==========================================

print("\n========== DATASET INFORMATION ==========")

print("Total rows:", df.shape[0])
print("Total columns:", df.shape[1])

print("\nColumn names:")
print(df.columns.tolist())

print("\nFirst 5 records:")
print(df[["text", "airline_sentiment"]].head())

print("\nMissing values:")
print(df[["text", "airline_sentiment"]].isnull().sum())

print("\nDuplicate reviews:")
print(df["text"].duplicated().sum())

# ==========================================
# SENTIMENT DISTRIBUTION
# ==========================================

sentiment_counts = df["airline_sentiment"].value_counts()

print("\n========== SENTIMENT DISTRIBUTION ==========")
print(sentiment_counts)

print("\nSentiment percentages:")
print(
    df["airline_sentiment"]
    .value_counts(normalize=True)
    .mul(100)
    .round(2)
)

# ==========================================
# REVIEW LENGTH ANALYSIS
# ==========================================

df["word_count"] = (
    df["text"]
    .fillna("")
    .str.split()
    .str.len()
)

print("\nAverage review length:")
print(round(df["word_count"].mean(), 2), "words")

# ==========================================
# CHART CONFIGURATION
# ==========================================

sns.set_theme(style="darkgrid")

colors = {
    "positive": "#22C55E",
    "negative": "#EF4444",
    "neutral": "#94A3B8"
}

# ==========================================
# CHART 1: SENTIMENT DISTRIBUTION
# ==========================================

plt.figure(figsize=(9, 6))

ax = sns.countplot(
    data=df,
    x="airline_sentiment",
    hue="airline_sentiment",
    order=["positive", "neutral", "negative"],
    palette=colors,
    legend=False
)

plt.title("Sentiment Distribution")
plt.xlabel("Sentiment")
plt.ylabel("Number of Tweets")

for container in ax.containers:
    ax.bar_label(container)

plt.tight_layout()

plt.savefig(
    REPORT_DIR / "sentiment_distribution.png",
    dpi=200
)

plt.close()

# ==========================================
# CHART 2: SENTIMENT PIE CHART
# ==========================================

plt.figure(figsize=(8, 8))

plt.pie(
    sentiment_counts.values,
    labels=sentiment_counts.index,
    autopct="%1.1f%%",
    colors=[
        colors[label]
        for label in sentiment_counts.index
    ],
    startangle=90
)

plt.title("Sentiment Percentage Distribution")

plt.tight_layout()

plt.savefig(
    REPORT_DIR / "sentiment_pie_chart.png",
    dpi=200
)

plt.close()

# ==========================================
# CHART 3: REVIEW LENGTH DISTRIBUTION
# ==========================================

plt.figure(figsize=(10, 6))

sns.histplot(
    data=df,
    x="word_count",
    hue="airline_sentiment",
    palette=colors,
    bins=30
)

plt.title("Review Length Distribution")
plt.xlabel("Number of Words")
plt.ylabel("Frequency")

plt.tight_layout()

plt.savefig(
    REPORT_DIR / "review_length_distribution.png",
    dpi=200
)

plt.close()

print("\n========== ANALYSIS COMPLETED ==========")
print("All charts saved in the reports folder.")
