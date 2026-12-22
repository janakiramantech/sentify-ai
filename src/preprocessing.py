
import re
import html
import emoji
import unicodedata


# ==========================================
# TEXT PREPROCESSING FUNCTION
# ==========================================

def clean_text(text):

    if text is None:
        return ""

    text = str(text)

    # Decode HTML entities
    text = html.unescape(text)

    # Normalize Unicode characters
    text = unicodedata.normalize("NFKC", text)

    # Convert to lowercase
    text = text.lower()

    # Normalize apostrophes
    text = text.replace("’", "'")

    # Remove URLs
    text = re.sub(
        r"https?://\S+|www\.\S+",
        " ",
        text
    )

    # Remove Twitter usernames
    text = re.sub(r"@\w+", " ", text)

    # Convert emojis into meaningful words
    text = emoji.demojize(
        text,
        delimiters=(" ", " ")
    )

    # Handle common negative contractions
    contractions = {
        "can't": "can not",
        "won't": "will not",
        "don't": "do not",
        "doesn't": "does not",
        "didn't": "did not",
        "isn't": "is not",
        "aren't": "are not",
        "wasn't": "was not",
        "weren't": "were not",
        "couldn't": "could not",
        "wouldn't": "would not",
        "shouldn't": "should not",
        "haven't": "have not",
        "hasn't": "has not"
    }

    for word, replacement in contractions.items():
        text = re.sub(
            r"\b" + re.escape(word) + r"\b",
            replacement,
            text
        )

    # Remove hashtag symbol but retain the word
    text = text.replace("#", "")

    # Remove unnecessary punctuation
    text = re.sub(r"[^\w\s']", " ", text)

    # Remove extra whitespace
    text = re.sub(r"\s+", " ", text)

    return text.strip()


# ==========================================
# TEST PREPROCESSING
# ==========================================

if __name__ == "__main__":

    examples = [
        "I LOVE this product!!! 😍 #Amazing",
        "@Airline Worst service ever! 😡",
        "I don't like this product.",
        "The flight arrived at 10 AM.",
        "This is NOT good at all!",
        "Visit https://example.com for details.",
        "The camera is amazing but battery is terrible."
    ]

    print("\n===== NLP PREPROCESSING TEST =====")

    for review in examples:

        print("\nOriginal :", review)
        print("Processed:", clean_text(review))
        print("-" * 50)

    print("\nPreprocessing completed successfully!")
