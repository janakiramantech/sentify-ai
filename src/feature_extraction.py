
import pandas as pd
from sklearn.feature_extraction.text import TfidfVectorizer
from preprocessing import clean_text


# ==========================================
# SAMPLE REVIEWS
# ==========================================

reviews = [
    "I love this product",
    "This product is amazing",
    "This product is not good",
    "Worst product ever",
    "The product arrived today"
]

cleaned_reviews = [
    clean_text(review)
    for review in reviews
]


# ==========================================
# TF-IDF VECTORIZER
# ==========================================

vectorizer = TfidfVectorizer(
    max_features=20000,
    ngram_range=(1, 2),
    sublinear_tf=True
)


# ==========================================
# TRANSFORM TEXT INTO NUMBERS
# ==========================================

features = vectorizer.fit_transform(
    cleaned_reviews
)


# ==========================================
# DISPLAY RESULTS
# ==========================================

feature_names = vectorizer.get_feature_names_out()

feature_df = pd.DataFrame(
    features.toarray(),
    columns=feature_names
)

print("\n===== TF-IDF FEATURE EXTRACTION =====")

print("\nOriginal reviews:")

for review in reviews:
    print(review)

print("\nExtracted features:")

print(feature_names)

print("\nNumerical feature matrix:")

print(feature_df.round(3).to_string(index=False))

print("\nFeature matrix shape:")

print(features.shape)

print("\nTF-IDF demonstration completed successfully!")

